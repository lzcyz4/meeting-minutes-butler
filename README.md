# 会议纪要管家

面向企业高管会议场景的**实时流数据与决策追踪系统**：接入会议实时语音流，经说话人归属标注与流式识别产出带时间戳的转写文本，再抽取「任务—负责人—截止时间」三要素，沉淀为可查询、可追踪、可溯源的决策知识库，形成「**转写 — 抽取 — 确认 — 追踪 — 回顾**」的业务闭环。

> 毕业设计题目：面向企业高管的会议纪要管家实时流数据与决策追踪系统

**v2.0 重构说明**：本项目已按开题报告的四层架构完成系统性重构，业务代码从单体模块拆分为 `meeting_butler` 分层包（接入层 / 流式处理层 / 抽取与知识层 / 应用层），并在数据模型上补齐了说话人归属、抽取来源可信度、结论溯源与跨会议追踪能力。详见 [架构说明](#项目结构)。

---

## 一、系统架构

按开题报告「总体架构」实现四层分层，层间通过数据契约（`SegmentPayload` / `DecisionPayload`）与仓储接口解耦。**推理层采用端（本地）+ 云混合架构**，由独立的模型网关统一调度：

```
┌─────────────────────────── 应用层（Application）───────────────────────────┐
│  desktop_app.py  PySide6 桌面界面（引擎切换 / 状态提示 / 决策看板）          │
│  export.py    Word 纪要与决策跟踪表导出（摘要/决策/待办/上次回顾/全文）      │
│  auth.py      双角色权限：秘书起草（can_edit）· 高管拍板（can_confirm）     │
│  compliance.py 敏感度分级（L1–L4）· 可逆脱敏 · 审计留痕                     │
│  seed.py      演示数据，离线可跑通全链路                                    │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │
┌─────────────────────────── 模型网关层（Gateway）──────────────────────────┐
│  gateway.py  端云调度（敏感度 × 复杂度）· 熔断 · 多级降级 · 来源标注        │
│              降级链：云端 → 本地 → 规则 → 人工补录，任一步失败不断链路      │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │
┌─────────────────────────── 抽取与知识层（Extraction & Knowledge）─────────┐
│  annotation/             BIO 序列标注模型（BiLSTM-CRF，三要素抽取主链路）   │
│  services/extraction.py  抽取引擎与来源标注（BIO → 端云网关 → 规则兜底）    │
│  services/json_parser.py 三级降级 JSON 解析（json → 正则修复 → AST 兜底）  │
│  services/rule_extractor.py 决策要素三要素规则抽取（TASK/PERSON/TIME）      │
│  tracking.py             决策知识库：检索 / 溯源 / 跨会议回顾 / 相似匹配     │
│  repository.py           数据访问与审计日志（全部读写统一口径）              │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │
┌─────────────────────────── 流式处理层（Streaming）─────────────────────────┐
│  pipeline.py  实时管线：partial/final 双态 → 增量抽取节流 → 增量落库        │
│  batch.py     批量管线：一次性转写 + 抽取（云端长语音 或 本地 Whisper）      │
│  services/llm.py      星火 4.0Ultra 结构化抽取（滑窗 + 严格 JSON 约束）      │
│  services/local.py    本地推理：Ollama LLM · faster-whisper ASR · VAD 分段  │
│  services/asr.py      讯飞 RTASR（WS 流式）+ 长语音（HTTP 批量）            │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │
┌─────────────────────────── 接入层（Ingestion）─────────────────────────────┐
│  audio.py   多源采集：上传音频 / 麦克风 / 系统内录 → 16kHz·16bit·单声道 PCM │
│  config.py  配置与凭据（.env / 环境变量）、端云调度模式、路径常量、状态枚举  │
└────────────────────────────────────────────────────────────────────────────┘
                          ▲
                   domain.py 四层数据模型（贯穿所有层）
        Meeting → TranscriptSegment → Decision → ActionItem
```

### 数据模型（可溯源设计）

| 模型 | 职责 | 关键字段 |
|------|------|---------|
| `Meeting` | 一次会议会话 | `title` `processing_status` `source_type` `sensitivity_level` `summary` |
| `TranscriptSegment` | 转写片段（最小抽取单元） | `speaker` `start_time` `end_time` `is_partial` |
| `Decision` | 结构化决议 | `source_segment_id`（溯源） `extractor` `generator_source` `confidence` `confirmed` |
| `ActionItem` | 待办（三要素载体） | `owner` `deadline` `status` `progress` `priority` `risk_level` |
| `DecisionLog` / `ActionLog` | 全链路审计 | `operation` `detail` `created_at` |

> `ActionItem → Decision → TranscriptSegment → Meeting` 的逐级外键关联，
> 使**任一待办都能回溯到来源会议、原始转写片段与说话人**，满足审计要求。
> 新增的 `sensitivity_level`（会议敏感度）与 `generator_source`（决策产出来源：
> `local` / `cloud` / `rule`）为混合架构提供可审计的依据。

---

## 二、功能特性

- **实时流式语音转写**（核心）：WebSocket 接入讯飞 RTASR，音频以 1280 字节 / 40ms 帧率流式推送；`partial`（识别中）与 `final`（已锁定）双态协议，**仅 final 触发抽取**，避免对半成品文本做无效分析。
- **端云混合推理（离线可运行）**：识别与抽取均支持**本地部署**——本地大模型走 Ollama/vLLM OpenAI 兼容端点，本地识别走 faster-whisper；把 `LLM_PROVIDER_MODE` 与 `ASR_PROVIDER` 设为 `local` 即可在**完全断网**环境下跑通全链路。界面可即时切换引擎并查看可用性提示。
- **统一模型网关（端云调度）**：按「数据敏感度 × 任务复杂度」双维度路由；L4 机密内容**强制本地、禁止出网**；任一侧失败沿「云端 → 本地 → 规则 → 人工补录」逐级降级，并以 `generator_source` 标注来源，保证链路永不中断且产出可辨识。
- **数据安全与合规**：会议敏感度自动分级（L1 公开 / L2 内部 / L3 敏感 / L4 机密，**只升不降**）；出网前按级别**可逆脱敏**（手机号/身份证/金额/企业名替换为占位符，返回后原位还原）；人名默认保留以维持决策归属能力（可用 `MASK_NAMES=1` 强制脱敏）；全流程审计留痕。
- **多源音频接入**：上传音频 / 麦克风 / 系统内部音频（回环/虚拟声卡）三类来源统一归一化为 16kHz·16bit·单声道 PCM，无需本地 ffmpeg。
- **增量决策要素抽取**：结构化 Prompt 约束大模型输出 JSON，抽取「任务—负责人—截止时间」；对不规范输出采用**三级降级解析**（`json.loads` → 正则修复 → `ast.literal_eval`），并保留**规则抽取作为兜底**，保证链路不中断。
- **决策知识库与跨会议追踪**：按责任人 / 关键词 / 时间检索历史决议；自动生成「上次会议进度回顾」；以**向量检索**（TF-IDF 向量空间 + 余弦，默认口径）与词袋 Jaccard 双口径提示跨会议重复或延续议题，并预留语义嵌入后端（对照实验见 `evaluation/similarity_comparison.py`）。
- **可溯源审计**：决策关联来源片段与说话人，待办/决策的全量操作历史留痕。
- **双角色协作**：秘书起草（可编辑会议与任务），高管终审（决策确认/否决）。
- **Word 纪要导出**：一键导出结构化「摘要 / 决策结论与原文依据 / 待办跟踪 / 上次回顾 / 转写全文」。

### 界面预览

<p align="center">
  <img src="docs/ui-preview/04-dashboard.png" width="48%" alt="决策追踪看板">
  <img src="docs/ui-preview/01-realtime.png" width="48%" alt="实时流式处理">
</p>
<p align="center">
  <img src="docs/ui-preview/03-detail.png" width="48%" alt="会议详情">
  <img src="docs/ui-preview/05-login.png" width="30%" alt="登录">
</p>

> 桌面端（PySide6，1180×780）实际运行截图；设计令牌与图标资源见 `desktop_app.py` 顶部 `COLOR` / `STYLESHEET` 与 `assets/`。

---

## 三、技术栈

| 分层 | 采用技术 |
|------|---------|
| 接入层 | `sounddevice` + `mutagen` / `miniaudio` / `numpy`（多源采集与音频归一化） |
| 流式处理层 | `websocket-client` + 讯飞实时语音转写（RTASR）；**`faster-whisper`（本地离线识别）**；讯飞星火 4.0Ultra（OpenAI 兼容接口）；**Ollama / vLLM / LM Studio（本地开源大模型）**；多线程 + `queue` / `Event` |
| 抽取与知识层 | 结构化 Prompt + 三级降级解析器；SQLAlchemy 2.0 ORM + SQLite |
| 模型网关层 | 敏感度分级路由 + 可逆脱敏 + 熔断器 + 多级降级链（纯标准库实现，无额外依赖） |
| 应用层 | PySide6（Qt 6）；`python-docx`；`python-dotenv` |

---

## 四、环境要求

- **Python 3.10+**（建议 3.11+；开发验证环境为 3.13）
- 操作系统：Windows / macOS / Linux
- 麦克风（仅「麦克风录音」功能需要）
- 无需本地 ffmpeg

---

## 五、快速开始

### 1. 安装依赖

```powershell
git clone https://github.com/lzcyz4/meeting-minutes-butler.git
cd meeting-minutes-butler
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

### 2. 配置讯飞凭据

**方式 A：`.env` 文件（推荐）**

```powershell
copy .env.example .env
# 编辑 .env 填入真实值
```

```ini
IFLYTEK_APP_ID=你的APPID
IFLYTEK_ASR_SECRET_KEY=你的ASR密钥
IFLYTEK_API_PASSWORD=你的星火APIPassword
```

**方式 B：系统环境变量**

```powershell
$env:IFLYTEK_APP_ID="你的APPID"
$env:IFLYTEK_ASR_SECRET_KEY="你的ASR密钥"
$env:IFLYTEK_API_PASSWORD="你的星火APIPassword"
```

> 未配置任何凭据时，系统进入**演示模式**（使用内置会议样例），界面与全链路仍可离线体验。

### 3. 启动

**推荐：双击项目根目录的 `run.bat`**（会自动切到项目目录、使用项目自带的 `.venv`，无需手敲命令）：

| 命令 | 作用 |
|---|---|
| `run.bat` | 正常启动，不保留黑色控制台窗口；日志追加到 `data\logs\app.log`，超过 5MB 自动轮转（`app.log.1/.2/.3`，最多约 20MB） |
| `run.bat debug` | 带控制台启动，能看到报错信息，程序退出后窗口暂停 |
| `run.bat check` | 只做环境自检（解释器 / PySide6 / 配置文件 / 日志目录 / 当前日志大小），不启动 |

也可以在终端里直接运行：

```powershell
.\.venv\Scripts\python.exe desktop_app.py
```

> `run.bat` 有意只用 ASCII 字符：cmd.exe 解析 `.bat` 时按系统代码页读文件，文件里写中文会把行结构打断（出现 `'xx' is not recognized` 之类报错）。

### 4. 本地（离线）部署 —— 混合架构

系统支持**端（本地）+ 云（讯飞）混合架构**：推理可完全在本地完成，无需外网即可运行完整链路。这对应开题报告的「本地部署模型实现离线状态也能正常运行」要求。

#### 4.1 架构：四层 + 模型网关

```
应用层      PySide6 界面 / Word 导出 / 双角色权限
                    │
模型网关层   gateway.py  端云调度 · 分级脱敏 · 熔断降级 · 来源标注
                    │
        ┌───────────┴───────────┐
   本地推理层                云端推理层
   Ollama(LLM)              星火大模型
   faster-whisper(ASR)      讯飞 RTASR / 长语音
        └───────────┬───────────┘
                    │
数据层       SQLite（会议/片段/决策/待办/审计）
```

> **数据层索引**：SQLite 不会为外键自动建索引，且 `create_all()` 只补缺失的**表**、不补索引。
> 因此升级路径统一走 `migrate_schema()`（补列 + `CREATE INDEX IF NOT EXISTS` 补索引，幂等），
> 外键列 `transcript_segments.meeting_id` / `decisions.meeting_id` / `action_items.decision_id` /
> `action_logs.action_id` / `decision_logs.decision_id` 与热点排序列均有索引。
> 6 万片段 / 4 万决策的合成库基准（`evaluation/db_index_benchmark.py`）：热查询从全表扫描降到走索引，快 10～33 倍。

**端云调度依据双维度**：

| 数据敏感度 | 任务复杂度 | 路由决策 |
|-----------|-----------|---------|
| L1 公开 | 任意 | 云端（原样出网） |
| L2 内部 | 任意 | 云端（脱敏手机号/身份证后出网） |
| L3 敏感 | 任意 | 云端（额外脱敏金额/企业名，**人名默认保留**） |
| L4 机密 | 任意 | **强制本地**（禁止出网，硬约束） |

**降级链**：`云端 → 本地 → 规则 → 人工补录`，每一步都以 `Decision.generator_source` 标注来源，界面与审计日志可追溯。

#### 4.2 安装本地推理依赖

```powershell
# 本地语音识别（faster-whisper / CTranslate2）
pip install -r requirements-local.txt

# 本地大模型（Ollama）
# 下载：https://ollama.com/download
ollama pull qwen2.5:3b-instruct
```

> **硬件建议**（实测基线：RTX 3050 Laptop 4GB / Ryzen 5000 系 16 线程 / 16GB 内存）
> - 本地大模型：`qwen2.5:3b-instruct`（Q4 量化，显存 ≈ 2.5GB，流畅运行）；7B 在 4GB 显存下会溢出到共享内存，速度显著下降。
> - 本地识别：`faster-whisper small` + `int8`（显存 ≈ 1GB，实时因子约 0.3–0.5）；纯 CPU 环境建议用 `base`。

#### 4.3 配置调度模式

在 `.env` 中设置（或通过界面「设置 → 端云调度模式」修改，保存即生效）：

```ini
# cloud | local | auto | hybrid
LLM_PROVIDER_MODE=local        # 本地优先，离线可运行
ASR_PROVIDER=local             # 本地 Whisper 识别

LOCAL_LLM_BASE_URL=http://127.0.0.1:11434
LOCAL_LLM_MODEL=qwen2.5:3b-instruct
LOCAL_ASR_MODEL=small
LOCAL_ASR_DEVICE=auto          # auto | cpu | cuda
LOCAL_ASR_COMPUTE=int8

# 本地实时识别引擎：whisper（默认，VAD 分段伪流式）| funasr（真流式 Paraformer）
LOCAL_ASR_ENGINE=whisper
# funasr 引擎的模型目录（默认 data/models/paraformer-zh-streaming，未放模型时自动回退 whisper）
# LOCAL_ASR_MODEL_DIR=data/models/paraformer-zh-streaming
```

模式语义：

| 取值 | 行为 |
|------|------|
| `cloud` | 强制云端（默认）；云端不可用时自动降级 |
| `local` | 本地优先；本地不可用时回落云端再落规则 |
| `auto` | 自动：本地服务在线且模型就绪则用本地，否则用云端 |
| `hybrid` | 端云协同：按会议敏感度分级路由（L4 强制本地） |

> **纯离线运行**：把 `LLM_PROVIDER_MODE` 与 `ASR_PROVIDER` 同时设为 `local`，并清空讯飞凭据，即可在**完全断网**的环境下跑通「转写 → 抽取 → 落库 → 导出」全链路。

#### 4.4 界面切换与状态提示

实时流式处理页新增「**识别引擎**」与「**抽取引擎**」两个下拉框，可临时覆盖 `.env` 配置（仅影响本次会话），并在下方实时显示可用性提示（例如「本地大模型未就绪，请启动 Ollama 并拉取模型」），避免配错后才发现。

#### 4.5 本地方案的能力边界

| 能力 | 云端（讯飞） | 本地（Ollama + faster-whisper） |
|------|-------------|-------------------------------|
| 实时识别 | 真流式（逐字 partial） | VAD 分段 + 逐段识别，无真正中间结果（用 `收音中…▍` 占位） |
| 端到端延迟 | ≈ 0.5–1.5s | ≈ chunk_sec + 单次推理（GPU 2.5–3.5s / CPU 4–8s） |
| 说话人分离 | 支持 | 基于自我介绍文本传播（无音频级分离） |
| 抽取质量 | 高（星火 4.0Ultra） | 中（3B 模型，配合三级降级 JSON 解析保证结构可用） |
| 隐私 | 需出网（分级脱敏） | **零外泄** |
| 成本 | 按量计费 | 一次性硬件投入 |

设计上，本地实时识别以「**尽可能接近**双态体验」为目标：未成段音频以 `收音中…▍` 占位（`▍` 是上层判定 `partial` 的依据），成段后才产出 `final` 并触发抽取 —— 这样上层管线与界面**零改动**即可同时支持两种部署形态。

---

## 六、使用说明

| 页面 | 作用 |
|------|------|
| 实时流式处理 | 主功能：上传音频 / 麦克风 / 系统内录，转写文字与抽取决策逐句实时出现 |
| 会议管理 | 创建会议、上传音频、查看历史（秘书可删除） |
| 会议处理 | 批量转写模式（长语音 API），适合离线处理长音频 |
| 会议详情 | 查看摘要/决策/待办与审计日志；高管确认决策；秘书维护待办；导出 Word 纪要 |
| 决策追踪看板 | 任务四列看板 + 高管专属「待我确认决策」区 + 落地趋势图 + 逾期/临期预警 |

### 实时流式处理流程

```
音频文件 / 麦克风 / 系统内录
    ↓ 归一化为 16kHz / 16bit / 单声道 PCM
    ↓ 每 40ms 发送 1280 字节帧
识别引擎（二选一，界面可切换）
  ├─ 云端：WebSocket → wss://rtasr.xfyun.cn/v1/ws（真流式，逐字 partial）
  └─ 本地：VAD 分段 + faster-whisper（成段出 final，未成段以「收音中…▍」占位）
    ↓ 双态回传：partial（仅界面预览）/ final（锁定，触发抽取）
    ↓ 内存共享缓冲区快照 → 界面定时刷新（不阻塞识别线程）
    ↓ 敏感度判定（关键词 + 实体识别，只升不降）→ L1–L4
模型网关（端云调度）
  ├─ L1–L3：脱敏后调用云端大模型（占位符替换，返回后还原）
  ├─ L4：强制本地大模型（不出网）
  └─ 失败降级：云端 → 本地 → 规则 → 人工补录（来源写入 generator_source）
星火 / 本地大模型 → 摘要 + 决策 + 待办 JSON（三级降级解析容错）
    ↓ 落库：Decision / ActionItem + 来源片段关联 + 审计日志
可前往「会议详情」查看 / 追溯 / 导出
```

---

## 七、项目结构

```
codex-list/
├── meeting_butler/                # ★ v2.0 分层业务包
│   ├── __init__.py                #   统一公开 API（import meeting_butler as mb）
│   ├── config.py                  #   接入层：配置、凭据、端云调度模式、路径、状态枚举
│   ├── audio.py                   #   接入层：多源采集与音频归一化
│   ├── domain.py                  #   四层数据模型 + 跨层数据契约
│   ├── db.py                      #   存储层：引擎、会话、增量迁移
│   ├── repository.py              #   存储层：数据访问与审计日志
│   ├── tracking.py                #   抽取与知识层：检索 / 溯源 / 跨会议回顾
│   ├── gateway.py                 #   ★ 模型网关层：端云调度 / 熔断 / 降级 / 来源标注
│   ├── compliance.py              #   ★ 应用层：敏感度分级 / 可逆脱敏 / 审计留痕
│   ├── pipeline.py                #   流式处理层：实时管线与缓冲区
│   ├── batch.py                   #   流式处理层：批量处理管线
│   ├── export.py                  #   应用层：Word 导出
│   ├── auth.py                    #   应用层：双角色权限
│   ├── seed.py                    #   应用层：演示数据
│   └── services/                  #   流式处理层：识别与抽取服务
│       ├── asr.py                 #     讯飞 RTASR / 长语音 + 契约
│       ├── llm.py                 #     星火大模型结构化抽取
│       ├── local.py               #   ★ 本地推理：Ollama LLM / faster-whisper ASR
│       ├── demo.py                #     演示替身与 provider 工厂（端云切换入口）
│       ├── extraction.py          #     抽取引擎与来源标注（BIO 优先）
│       ├── rule_extractor.py      #     三要素规则抽取（兜底路径）
│       └── json_parser.py         #     三级降级 JSON 解析器
├── meeting_butler/annotation/     # ★ BIO 标注规范 + 语料 + BiLSTM-CRF 模型与训练脚本
├── meeting_butler/diarization/    # ★ 说话人分离（VAD + 声学嵌入 + 在线聚类 + DER 评测）
├── desktop_app.py                 # PySide6 桌面 GUI（窗口、页面、交互）
├── assets/                        # 应用图标（app_icon.svg/png/ico）与 6 个导航矢量图标
├── docs/ui-preview/               # 界面截图（README 预览图，离屏渲染生成）
├── scripts/build_app_icon.py      # 由 SVG 生成多尺寸 PNG/ICO（改图标只需改 SVG 后重跑）
├── meeting_core.py                # 兼容门面：重导出 meeting_butler（旧调用方无需改动）
├── app.py                         # 兼容 shim：重导出 meeting_core（测试沿用）
├── evaluation/metrics.py          # 评估：WER / P-R-F1 / 时延
├── evaluation/benchmark.py        # ★ 评估：端云质量/时延对比实验
├── evaluation/extraction_comparison.py  # ★ 评估：规则 vs BIO 抽取质量对比（2×2）
├── evaluation/db_index_benchmark.py     # ★ 评估：数据层索引有效性（无索引 vs 有索引）
├── tests/test_core.py             # 单元测试（37 项：四层核心逻辑）
├── tests/test_hybrid.py           # ★ 混合架构测试（62 项：合规/网关/本地/工厂/配置持久化）
├── tests/test_tracking.py         # ★ 跨会议追踪与决策知识库测试（49 项）
├── tests/test_annotation.py       # ★ BIO 标注与抽取模型测试（34 项）
├── tests/test_diarization.py      # ★ 说话人分离测试（43 项）
├── tests/test_extraction_comparison.py  # ★ 抽取对比实验测试（33 项）
├── tests/test_desktop_similarity.py  # ★ 桌面端相似决议交互测试（10 项，无显示环境自动跳过）
├── tests/test_ui_smoke.py         # ★ 桌面端冒烟测试（9 项：页面构建/表格列/刷新节流/设置文案/图标）
├── tests/test_db_indexes.py       # ★ 数据层索引测试（8 项：索引存在/老库补齐/查询走上索引）
├── requirements.txt               # 运行依赖（云端）
├── requirements-local.txt         # ★ 本地推理依赖（离线）
├── .env.example                   # 环境变量模板（含端云调度配置）
└── data/                          # 运行时数据库与上传文件（已 gitignore）
```

> **关于 `meeting_core.py` / `app.py`**：二者为**兼容门面**，把 `meeting_butler` 的符号
> 重导出到顶层命名空间，使 `desktop_app.py`、`tests/`、`evaluation/` 无需改动即可运行。
> 新代码请直接 `import meeting_butler as mb`。

> **界面外观**：配色与控件样式集中在 `desktop_app.py` 顶部的 `COLOR` / `STYLESHEET`
> （设计令牌，一处改全局生效）；应用图标与 6 个导航图标放在 `assets/`，矢量源是唯一真相——
> 改图标只改 `assets/app_icon.svg`，再运行 `scripts/build_app_icon.py` 重新生成
> `app_icon.png`（界面用）与 `app_icon.ico`（多尺寸，任务栏/后续打包用）。
> Windows 下启动时设置 AppUserModelID，否则任务栏会显示 `python.exe` 的图标并把窗口并进 Python 组。

> **仓库不包含**：`.env`（真实密钥）、`data/`（SQLite 库 / 上传音频 / 模型权重，其中 Paraformer 约 848 MB、
> CAM++ 约 27 MB）、个人材料与评测产物。首次启动会自动建库并写入演示会议；本地识别模型可按 §4.2 自行下载放置
> （未放模型时自动回退 faster-whisper 或云端链路）。
> 提交前自检：`git status` 中不应出现 `.env`、`data/`、`*.docx`、`thesis/`。

---

## 八、角色与登录

系统内置简单登录（演示账号，生产环境请替换为真实鉴权），权限遵循「**秘书起草、高管拍板**」：

| 用户名 | 密码 | 角色 | 核心权限 |
|--------|------|------|---------|
| `exec` | `exec123` | 高管 | **决策终审权**：查看管理层概览/预警/趋势，对决策**确认 / 否决** |
| `sec`  | `sec123`  | 秘书 | **录入维护**：创建/编辑/删除会议与任务，决策需提交高管终审 |

权限谓词：`can_edit()`（秘书）· `can_confirm()`（高管，决策终审专属）。

---

## 九、测试与评估

```powershell
# 单元测试（335 项：四层核心逻辑 / 混合架构 / BIO 抽取 / 说话人分离 / 跨会议追踪 / 相似匹配 / 对比实验 / 公开语料与时延 / 桌面端冒烟与索引）
.venv/Scripts/python.exe -m pytest

# 公开语料说话人分离 DER（先取数：python evaluation/fetch_public_corpus.py --count 3，约 1.5 GB）
.venv/Scripts/python.exe evaluation/diarization_public_eval.py --limit 3

# 同上，但用 CAM++ 预训练嵌入 + 离线凝聚聚类（可选增强；模型：python -m meeting_butler.diarization.pretrained --download）
.venv/Scripts/python.exe evaluation/diarization_public_eval.py --limit 3 --max-seconds 600 --backend pretrained --cluster agglomerative --cluster-threshold 0.55

# 端到端流式转写时延（真实 RTASR 链路，非"不含网络 ASR"的基线）
.venv/Scripts/python.exe evaluation/latency_measurement.py

# 决议相似匹配对照（150 对落盘金标：整句/任务核心 × 词袋/向量）
.venv/Scripts/python.exe evaluation/similarity_comparison.py

# 评估指标（WER / 抽取 P-R-F1 / 时延）
.venv/Scripts/python.exe evaluation/metrics.py

# 端云对比实验（规则基线；加 --with-local / --with-cloud 做三路对比）
.venv/Scripts/python.exe evaluation/benchmark.py --with-local --with-cloud
```

覆盖范围：

- **四层核心逻辑**：时间戳格式化、文本有效性、RTASR partial/final 帧解析、三级降级 JSON 解析、三要素（负责人/截止时间）抽取、状态派生、相似度、演示服务与双角色权限；
- **混合架构**（`tests/test_hybrid.py`）：
  - 数据合规：敏感度四级判定与「只升不降」、可逆脱敏与还原、**人名默认保留的回归测试**、占位符复用、审计留痕；
  - 模型网关：端云双维度路由、**L4 强制本地（验证零出网）**、云端→本地→规则三级降级链、来源标注、无云端凭据时不崩溃；
  - 本地推理：**无 `code` 字段的正确解析（关键回归）**、非 0 code 判错、连接失败的可操作提示、依赖缺失提示、实时 `▍` 双态约定；
  - provider 工厂：`cloud`/`local`/`auto`/`hybrid` 三态解析、旧变量向后兼容、非法值回落。

`evaluation/benchmark.py` 的输出包含：各 provider 的成功率 / P50 时延 / 三要素填出率，以及**敏感性路由验证表**（逐级别展示实际路由与是否出网），可直接用于论文「实验与评估」章节。

---

## 十、常见问题

| 现象 | 原因与处理 |
|------|-----------|
| 提示"缺少讯飞配置" | 未设置 `IFLYTEK_APP_ID` / `IFLYTEK_ASR_SECRET_KEY`。填入 `.env`，或把「识别引擎」切为**本地**以离线运行。 |
| 报错 `10800 超过最大连接限制` | 同一 APPID 同时只能 1 个实时连接。等待 1–2 分钟，并确保只开一个应用实例。 |
| 结束时 `opcode=8` / 正常关闭 | 讯飞处理完音频的正常关闭帧，**转写实际已成功**。 |
| 摘要为空 | 录音太短或偏介绍性。系统会提示并展示原文；建议录制含明确决策的会议对话。 |
| 决策负责人为"未指定" | 原文未明确点名责任人——系统按要求**不猜测**负责人（抑制幻觉）。 |
| 本地模型"未就绪" | ① Ollama 未启动：执行 `ollama serve` 并确认 `ollama list` 有模型；② `faster-whisper` 未安装：`pip install -r requirements-local.txt`；③ 在「设置 → 检测本地模型」查看具体原因。 |
| 本地识别很慢 | 首句有 3–8s 延迟属正常（需等 VAD 切出完整语音段再推理）。可将 `LOCAL_ASR_COMPUTE` 设为 `int8`、`LOCAL_ASR_MODEL` 降为 `base`，或确认 CUDA 可用（`LOCAL_ASR_DEVICE=cuda`）。<br>**更彻底的做法**：`LOCAL_ASR_ENGINE=funasr` 换真流式 Paraformer（实测 RTF 2.06→0.35、首条 final 11.2s→1.0s，模型 848 MB 放 `data/models/paraformer-zh-streaming/`；对比脚本 `evaluation/asr_engine_compare.py`）。<br>**批量转写（会议处理页）** 默认贪心解码 `LOCAL_ASR_BEAM_SIZE=1`（实测 RTF≈0.2；精度优先可设 5），音频解码走 miniaudio，不依赖 ffmpeg/av。 |
| 3B 模型抽取质量一般 | 属预期：本地小模型的取舍是「隐私 + 离线」换取部分质量。可将 `LOCAL_LLM_MODEL` 换为更大的量化模型，或改用 `LLM_PROVIDER_MODE=hybrid` 让非敏感内容走云端。 |
| 云端调用总失败 | 查看审计日志（`compliance.audit_log()`）中的「云端失败」记录；连续 3 次失败会触发 60s 熔断并自动降级到本地/规则。 |
| 下载 Word 报错 | 目标路径被占用，请关闭已打开的 Word 文件后重试。 |

---

## 十一、许可证

本项目采用 [MIT License](./LICENSE)。
