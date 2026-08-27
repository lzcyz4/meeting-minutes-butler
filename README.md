# 会议纪要管家

面向企业高管会议场景的**实时流数据与决策追踪系统**：通过 WebSocket 实时流式语音转写 + 星火大模型自动生成会议纪要，并将决策转为可确认、可跟踪的任务。

> 毕业设计题目：面向企业高管的会议纪要管家实时流数据与决策追踪系统

## 功能特性

- **实时流式语音转写**（核心）：基于讯飞实时语音转写 WebSocket API，音频以 1280 字节 / 40ms 帧率流式推送，转写文字随音频实时返回。
- **星火纪要生成**：转写完成后自动调用大模型生成摘要、决策与待办，存入数据库。
- **高管决策追踪看板**：每项待办维护责任部门、决策类型、优先级、风险等级、进度、影响金额与下次汇报日期；看板汇总已确认决策、高优任务、高风险事项与关联金额。
- **可追溯审计**：记录 AI 抽取、人工确认/取消、人工新增、任务修改等全量操作历史。
- **Word 纪要导出**：一键下载结构化会议纪要与决策清单。

## 技术架构

| 组件 | 技术 |
|------|------|
| 桌面 UI | PySide6（Qt 6 Python 绑定） |
| 实时 ASR | 讯飞实时语音转写 WebSocket API（`rtasr.xfyun.cn/v1/ws`） |
| 批量 ASR | 讯飞长语音转写 HTTP API（`raasr.xfyun.cn/api`） |
| 大模型 | 讯飞星火 4.0Ultra（OpenAI 兼容接口） |
| 音频处理 | `sounddevice`（麦克风/系统音频采集）+ mutagen + miniaudio + numpy |
| 数据库 | SQLAlchemy 2.0 + SQLite |
| 文档导出 | python-docx |
| WebSocket 客户端 | websocket-client |
| 配置管理 | python-dotenv（自动加载 `.env`） |

## 环境要求

- **Python 3.10+**（建议 3.11+；开发验证环境为 3.13）
- 操作系统：Windows / macOS / Linux 均可
- 麦克风（仅在使用「麦克风录音」功能时需要）
- 无需本地 ffmpeg：音频转码由 `miniaudio + numpy` 纯 Python 实现

## 快速开始

### 1. 克隆并创建虚拟环境

```powershell
git clone <你的仓库地址>
cd codex-list
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

### 2. 配置讯飞凭据

任选其一：

**方式 A：`.env` 文件（推荐）**

复制模板并填入你的密钥：

```powershell
copy .env.example .env
# 然后编辑 .env，填入真实值
```

`.env` 内容示例：

```ini
IFLYTEK_APP_ID=你的APPID
IFLYTEK_ASR_SECRET_KEY=你的ASR密钥
IFLYTEK_API_PASSWORD=你的星火APIPassword
```

> 程序启动时自动加载项目根目录的 `.env`，无需每次设置系统变量。`.env` 已被 `.gitignore` 忽略，不会提交到仓库。

**方式 B：系统环境变量（PowerShell 临时）**

```powershell
$env:IFLYTEK_APP_ID="你的APPID"
$env:IFLYTEK_ASR_SECRET_KEY="你的ASR密钥"
$env:IFLYTEK_API_PASSWORD="你的星火APIPassword"
```

### 3. 启动

```powershell
python desktop_app.py
```

启动后会弹出登录对话框，登录后自动创建 `data/meeting_butler.db`。**默认不再自动写入示例会议**，登录即进入清爽的空工作台（如需演示数据可在讯飞配置或管理功能中手动生成）。无需联网即可浏览界面。

## 接入讯飞开放平台

### 准备凭据

在[讯飞开放平台控制台](https://console.xfyun.cn/)完成以下步骤：

1. 创建应用，获取 **APPID**。
2. 在应用中添加「**实时语音转写**」服务（用于实时流式处理）和「语音转写」服务（用于批量处理），获取 **ASR 密钥**。
3. 在应用中添加「星火大模型」服务，获取 **APIPassword**。

### 环境变量说明

| 环境变量 | 说明 |
|---------|------|
| `IFLYTEK_APP_ID` | 讯飞应用 ID |
| `IFLYTEK_ASR_SECRET_KEY` | 语音转写 / 实时语音转写服务密钥 |
| `IFLYTEK_API_PASSWORD` | 星火大模型 HTTP 调用密钥 |
| `LLM_PROVIDER` | 星火模型版本（可选，默认 `4.0Ultra`） |
| `ASR_LANGUAGE` | 转写语言（可选，默认 `zh`） |

> **实时流式处理**要求控制台开通「实时语音转写」服务，否则会报鉴权/服务未开通错误。

## 使用说明

| 页面 | 作用 |
|------|------|
| 会议管理 | 创建会议、上传音频、查看历史（支持删除会议） |
| 实时流式处理 | 主功能：上传音频或麦克风录音，实时显示转写文字并生成纪要 |
| 会议处理 | 批量转写模式（长语音转写 API），适合离线处理长音频 |
| 会议详情 | （高管）确认/否决决策、（秘书）维护待办、更新状态、下载 Word 纪要 |
| 决策追踪看板 | 任务四列看板（待确认 / 进行中 / 已完成 / 已逾期），并含高管专属「待我确认决策」区（支持删除任务） |

## 实时流式处理流程

```
音频文件 / 麦克风
    ↓ 转码为 16kHz / 16bit / 单声道 PCM
    ↓ 每 40ms 发送 1280 字节帧
WebSocket → wss://rtasr.xfyun.cn/v1/ws
    ↓ 实时返回 JSON 转写结果（partial + final）
    ↓ 内存实时缓冲区 `_RT_LIVE` 更新，GUI 定时刷新显示
    ↓ 全部转写完成
星火大模型 → 生成摘要 + 决策 + 待办 JSON
    ↓ 存入数据库
可前往「会议详情」查看 / 导出
```

## 常见问题

| 现象 | 原因与处理 |
|------|-----------|
| 实时页面提示"缺少讯飞配置" | 未设置 `IFLYTEK_APP_ID` / `IFLYTEK_ASR_SECRET_KEY`，或 `.env` 未填写。检查 `.env` 或系统变量。 |
| 报错 `10800 超过最大连接限制` | 同一 APPID 同时只能有 1 个实时连接。等待 1–2 分钟让服务端释放，并确保只开一个应用实例。 |
| 结束时显示 `opcode=8` / 正常关闭 | 这是讯飞处理完音频后的正常关闭帧，**转写实际已成功**，并非错误。 |
| 转写能识别但摘要为空 | 录音太短或内容偏介绍性。系统会提示"转写内容较短"并展示原文；尽量录制含明确决策/安排的会议对话。 |
| 转写内容正确但字数偏少 | 检查是否为 MP4 改后缀等非常规格式，建议用标准 MP3/WAV/M4A。 |

## 项目结构

```
codex-list/
├── desktop_app.py         # PySide6 桌面 GUI 主程序（窗口、菜单、页面导航）
├── meeting_core.py        # 业务核心：DB 模型、讯飞 ASR/LLM 服务、实时处理、导出
├── app.py                 # 兼容 shim：重导出 meeting_core，保证测试可继续 import
├── requirements.txt       # 依赖清单
├── .env.example           # 环境变量模板（复制为 .env 后填写）
├── data/                  # 运行时生成的数据库与上传文件（已被 .gitignore 忽略）
├── bin/                   # 第三方工具（已被忽略）
└── README.md
```

> **关于 `app.py`**：原先是 Streamlit 主入口。迁移到 PySide6 后，所有业务逻辑已抽到 `meeting_core.py`，`app.py` 仅保留为兼容层，让旧测试（`tests/test_core.py`）继续通过 `from app import ...` 调用，**不要再运行 `streamlit run app.py`**。

## 角色与登录

系统内置简单登录（演示账号，生产环境请替换为真实鉴权），区分两类角色，**权限遵循「秘书起草、高管拍板」的企业决策场景**：

| 用户名 | 密码 | 角色 | 核心权限 |
|--------|------|------|---------|
| `exec` | `exec123` | 高管 | **决策终审权**：查看管理层概览/预警/趋势，并对秘书录入或 AI 抽取的决策进行**确认 / 否决**（秘书无此权限） |
| `sec`  | `sec123`  | 秘书 | **录入维护**：创建 / 编辑 / 删除会议、决策与任务，但决策需提交高管终审 |

权限边界：

- **秘书**（`can_edit()`）：会议与任务（决策/待办）的增删改。
- **高管**（`can_confirm()`）：决策的最终确认 / 否决，是高管**专属**权限，高于秘书的录入权限。

> 退出时：「退出登录」会返回登录界面以便切换账号重新登录；「退出」则直接关闭整个应用。
> 登录界面出于安全考虑**不展示明文密码**，本表为开发/评审用途列出演示密码。
> 演示用硬编码账号，生产环境请替换为真实鉴权（如企业 SSO / 数据库用户表）。

## 测试

核心纯逻辑（时间格式、文本判空、逾期计算、RTASR 帧解析）已覆盖单元测试：

```bash
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -m pytest
```

## Docker 部署

> 当前版本已迁移为桌面 GUI，不再提供 Web 服务。Dockerfile 如仍使用 `streamlit run app.py` 则为过期配置，需更新为安装 PySide6 并在带显示环境（如 X11 转发）的容器中运行 `python desktop_app.py`。后续会补充新的桌面容器化方案。

## 评估（论文「实验与评估」章节用）

`evaluation/` 提供量化工具：

- `metrics.py`：`compute_wer()` 计算词错误率（转写准确率），`measure_pipeline_latency()` 测量纪要生成基线时延
- 运行：`.venv/Scripts/python.exe evaluation/metrics.py`
- 详见 [evaluation/README.md](./evaluation/README.md)

## 许可证

本项目采用 [MIT License](./LICENSE)。
