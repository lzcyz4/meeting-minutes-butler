# 会议纪要管家

面向企业高管会议场景的实时流数据与决策追踪系统：通过 WebSocket 实时流式语音转写 + 星火大模型自动生成会议纪要，并将决策转为可确认、可跟踪的任务。

## 启动

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

首次运行会自动创建 `data/meeting_butler.db`，并写入一场示例会议。

## 核心功能

### 高管决策追踪

每项待办除负责人、截止日期和状态外，还可维护责任部门、决策类型、优先级、风险等级、完成进度、影响金额及下次汇报日期。看板优先汇总已确认决策、未完成高优任务、未关闭高风险事项和关联金额，方便管理层快速聚焦。

系统同时记录 AI 抽取、人工确认/取消确认、人工新增及任务修改等操作历史，形成从会议原文依据到决策、任务和状态流转的可追溯闭环。

### 实时流式处理（主功能）

通过讯飞实时语音转写 WebSocket API（`rtasr.xfyun.cn`），音频以 1280 字节/40ms 的帧率流式推送，转写文字实时返回并显示在屏幕上。支持两种音频来源：

1. **上传音频文件**：选择 MP3/WAV/M4A 文件，系统自动转码为 16kHz PCM 后流式推送。
2. **麦克风录音**：使用浏览器 `st.audio_input()` 组件直接录制会议音频。

转写完成后自动调用星火大模型生成摘要、决策和待办，结果存入数据库。

### 其他页面

- **会议管理**：创建会议、上传音频、查看历史。
- **会议处理**：批量转写模式（长语音转写 API），适合离线处理长音频。
- **会议详情**：确认决策、维护待办、更新状态、下载 Word 纪要。
- **决策追踪看板**：四列看板展示待确认/进行中/已完成/已逾期任务。

## 接入讯飞开放平台

### 准备凭据

在[讯飞开放平台控制台](https://console.xfyun.cn/)完成以下步骤：

1. 创建应用，获取 **APPID**。
2. 在应用中添加「**实时语音转写**」服务（用于实时流式处理）和「语音转写」服务（用于批量处理），获取 **ASR 密钥**。
3. 在应用中添加「星火大模型」服务，获取 **APIPassword**。

### 配置环境变量

```powershell
pip install -r requirements.txt
$env:IFLYTEK_APP_ID="你的APPID"
$env:IFLYTEK_ASR_SECRET_KEY="你的ASR密钥"
$env:IFLYTEK_API_PASSWORD="你的星火APIPassword"
streamlit run app.py
```

| 环境变量 | 说明 |
|---------|------|
| `IFLYTEK_APP_ID` | 讯飞应用 ID |
| `IFLYTEK_ASR_SECRET_KEY` | 语音转写/实时语音转写服务密钥 |
| `IFLYTEK_API_PASSWORD` | 星火大模型 HTTP 调用密钥 |
| `LLM_PROVIDER` | 星火模型版本（可选，默认 `4.0Ultra`） |
| `ASR_LANGUAGE` | 转写语言（可选，默认 `zh`） |

> **实时流式处理**要求控制台开通「实时语音转写」服务。未开通时会报鉴权错误。

## 技术架构

| 组件 | 技术 |
|------|------|
| 前端 UI | Streamlit（含 `st.audio_input` 浏览器录音） |
| 实时 ASR | 讯飞实时语音转写 WebSocket API（`rtasr.xfyun.cn/v1/ws`） |
| 批量 ASR | 讯飞长语音转写 HTTP API（`raasr.xfyun.cn/api`） |
| 大模型 | 讯飞星火 4.0Ultra（OpenAI 兼容接口） |
| 音频处理 | mutagen（元数据）+ miniaudio + numpy（PCM 转码） |
| 数据库 | SQLAlchemy 2.0 + SQLite |
| 文档导出 | python-docx |
| WebSocket 客户端 | websocket-client |

## 实时流式处理流程

```
音频文件/麦克风
    ↓ 转码为 16kHz/16bit/单声道 PCM
    ↓ 每 40ms 发送 1280 字节帧
WebSocket → wss://rtasr.xfyun.cn/v1/ws
    ↓ 实时返回 JSON 转写结果（partial + final）
    ↓ st.empty() 实时更新屏幕显示
    ↓ 全部转写完成
星火大模型 → 生成摘要 + 决策 + 待办 JSON
    ↓ 存入数据库
可前往「会议详情」查看/导出
```
