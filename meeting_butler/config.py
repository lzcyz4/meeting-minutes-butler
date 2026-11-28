"""接入层 — 全局配置与环境凭据。

统一维护路径常量、音频格式白名单、状态枚举与讯飞开放平台凭据读写。
对应开题报告「总体架构」中的基础配置支撑：所有层通过本模块获取运行期常量，
避免散落的硬编码路径与密钥读取。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（meeting_butler 的上一级），保证 data/ 与 .env 位置稳定
BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "meeting_butler.db"

load_dotenv(BASE_DIR / ".env")

# 采集层支持的音频格式
ALLOWED_SUFFIXES = {".mp3", ".wav", ".m4a"}

# 任务状态机（已逾期由系统按截止日期派生，不作为人工可选状态）
STATUSES = ["待确认", "进行中", "已完成", "已逾期"]
EDITABLE_STATUSES = ["待确认", "进行中", "已完成"]

# 决策要素三分类（开题报告 BIO 标注体系：任务 / 负责人 / 截止时间）
ELEMENT_LABELS = ("TASK", "PERSON", "TIME")

# 默认说话人归属（说话人分离接入前的占位）
DEFAULT_SPEAKER = "SPK-0"


def load_config() -> dict[str, str]:
    """读取当前生效的讯飞开放平台配置（缺省为空字符串）。"""
    return {
        "app_id": os.getenv("IFLYTEK_APP_ID", "").strip(),
        "asr_key": os.getenv("IFLYTEK_ASR_SECRET_KEY", "").strip(),
        "llm_key": os.getenv("IFLYTEK_API_PASSWORD", "").strip(),
    }


def ollama_models_dir() -> str:
    """Ollama 模型目录：进程环境变量优先，其次项目 .env 的 ``OLLAMA_MODELS``。

    Ollama 桌面应用把「模型位置」存在它自己的配置里（例如 ``D:\\ollama``），
    不会写成环境变量；用 ``ollama serve`` 启动时必须显式传 ``OLLAMA_MODELS`` 才能找到模型。
    """
    value = os.getenv("OLLAMA_MODELS", "").strip()
    if value:
        return value
    for line in _read_env_lines(BASE_DIR / ".env"):
        stripped = line.strip()
        if stripped.startswith("OLLAMA_MODELS="):
            return stripped.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


# ---------------------------------------------------------------------------
# 混合架构：端（本地）/ 云 provider 选择
# ---------------------------------------------------------------------------
# 取值语义：
#   cloud   — 强制云端（默认；无凭据时内部自动降级）
#   local   — 优先本地，不可用时按降级链回落云端再落规则
#   auto    — 自动：本地服务在线且模型就绪则用本地，否则用云端
#   hybrid  — 端云协同：按会议敏感度分级路由（L4 强制本地，其余走云端）

PROVIDER_CLOUD = "cloud"
PROVIDER_LOCAL = "local"
PROVIDER_AUTO = "auto"
PROVIDER_HYBRID = "hybrid"
PROVIDER_MODES = [PROVIDER_CLOUD, PROVIDER_LOCAL, PROVIDER_AUTO, PROVIDER_HYBRID]


def llm_provider_mode() -> str:
    """返回大模型 provider 模式（``cloud``/``local``/``auto``/``hybrid``）。"""
    mode = os.getenv("LLM_PROVIDER_MODE", "").strip().lower()
    if mode in PROVIDER_MODES:
        return mode
    # 兼容旧变量：LLM_PROVIDER=local 表示本地优先
    if os.getenv("LLM_PROVIDER", "").strip().lower() == "local":
        return PROVIDER_LOCAL
    return PROVIDER_CLOUD


def asr_provider_mode() -> str:
    """返回语音识别 provider 模式（``cloud``/``local``/``auto``）。"""
    mode = os.getenv("ASR_PROVIDER", "").strip().lower()
    if mode in (PROVIDER_CLOUD, PROVIDER_LOCAL, PROVIDER_AUTO):
        return mode
    return PROVIDER_CLOUD


#: 离线重聚类的嵌入后端取值
OFFLINE_DIARIZATION_MODES = ("off", "statistical", "pretrained")


def offline_diarization_backend() -> str:
    """批量后处理里**离线重聚类**用的嵌入后端：``off`` / ``statistical`` / ``pretrained``。

    由 ``DIARIZATION_OFFLINE`` 控制，默认 ``auto``：预训练模型与依赖齐备就用 CAM++
    （公开语料实测加权 DER 31.49%），否则回退内置统计池化（同一协议 53.33%）。

    为什么默认开启：实时链路只能「边收边判」（在线贪心聚类），会议结束后才具备做全局
    重聚类的条件；批量处理天然满足该条件，且实测把 DER 降低约 20 个点。任何环节失败都
    会自动原样返回，不会拖垮批量流程（见 ``batch._refine_speakers``）。
    """
    raw = os.getenv("DIARIZATION_OFFLINE", "auto").strip().lower()
    if raw in ("0", "false", "no", "off", "none", ""):
        return "off"
    if raw in ("statistical", "pretrained"):
        return raw
    try:  # auto：有预训练模型与依赖才用预训练，否则统计池化
        from .diarization.pretrained import available

        return "pretrained" if available() else "statistical"
    except Exception:  # pragma: no cover - 依赖异常时保守回退
        return "statistical"


def local_llm_config() -> dict[str, str]:
    """本地大模型端点配置（默认 Ollama 的 OpenAI 兼容端点）。"""
    return {
        "base_url": os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434").strip(),
        "model": os.getenv("LOCAL_LLM_MODEL", "qwen2.5:3b-instruct").strip(),
    }


def local_asr_config() -> dict[str, str]:
    """本地识别模型配置（faster-whisper）。"""
    return {
        "model": os.getenv("LOCAL_ASR_MODEL", "small").strip(),
        "device": os.getenv("LOCAL_ASR_DEVICE", "auto").strip(),
        "compute": os.getenv("LOCAL_ASR_COMPUTE", "int8").strip(),
    }


#: 本地实时识别引擎取值
LOCAL_ASR_ENGINES = ("whisper", "funasr")


def local_asr_engine() -> str:
    """本地实时识别引擎：``whisper``（默认，VAD 分段伪流式）或 ``funasr``（真流式）。

    由 ``LOCAL_ASR_ENGINE`` 控制。默认仍是 ``whisper`` 以便一键回滚；设为
    ``funasr`` 后用 FunASR ``paraformer-zh-streaming``（实测：首字 427 ms、
    RTF 0.37、输出简体无幻觉串；原 whisper 链路 RTF 2.06 且混入繁体字）。
    模型目录见 ``services/funasr_asr.default_model_dir``。
    """
    raw = os.getenv("LOCAL_ASR_ENGINE", "whisper").strip().lower()
    return raw if raw in LOCAL_ASR_ENGINES else "whisper"


def _read_env_lines(env_path: Path) -> list[str]:
    """读取 .env 全部行；文件不存在或不可读时返回空列表。"""
    if not env_path.exists():
        return []
    try:
        return env_path.read_text(encoding="utf-8").splitlines()
    except Exception:  # pragma: no cover - 读失败按空文件处理，避免阻塞保存
        return []


def _write_env_lines(env_path: Path, lines: list[str]) -> None:
    """写回 .env（结尾保证单个换行）。"""
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _upsert_env_keys(lines: list[str], values: dict[str, str]) -> list[str]:
    """就地更新 ``values`` 中的键值对，**保留其余行（含注释与空行）不动**。

    ``save_config`` 与 ``save_model_config`` 会先后调用本函数：任一方保存时
    都不得覆盖另一方的键，否则「设置」页点一次「确定」就会把模型调度配置
    整段抹掉。键不存在时统一追加到文件末尾。

    取值为空的键视为「本次不改动」：既不写 ``KEY=`` 空行，也不删除既有配置，
    避免把「没填」误判成「要清空」。
    """
    targets = {k for k, v in values.items() if v}
    out: list[str] = []
    seen: set[str] = set()
    for ln in lines:
        stripped = ln.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            out.append(ln)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in targets:
            out.append(f"{key}={values[key]}")
            seen.add(key)
        else:
            out.append(ln)

    missing = [k for k in targets if k not in seen]
    if missing:
        if out and out[-1].strip():
            out.append("")
        out.extend(f"{k}={values[k]}" for k in missing)
    return out


def save_config(app_id: str, asr_key: str, llm_key: str) -> None:
    """将讯飞配置写入 .env 并同步到当前进程环境变量。

    只更新讯飞三项，**不触碰**模型调度相关键（由 ``save_model_config`` 负责），
    否则两个保存入口会互相覆盖。
    """
    env_path = BASE_DIR / ".env"
    values = {
        "IFLYTEK_APP_ID": app_id.strip(),
        "IFLYTEK_ASR_SECRET_KEY": asr_key.strip(),
        "IFLYTEK_API_PASSWORD": llm_key.strip(),
    }
    _write_env_lines(env_path, _upsert_env_keys(_read_env_lines(env_path), values))
    os.environ.update(values)


def save_model_config(
    *,
    llm_mode: str = "",
    asr_mode: str = "",
    local_base_url: str = "",
    local_model: str = "",
    asr_model: str = "",
) -> None:
    """把端云调度配置写入 .env 并同步到当前进程环境变量（即时生效）。

    与 ``save_config`` 共享 ``_upsert_env_keys``：只改写传入的键，讯飞凭据等
    其余内容原样保留。空字符串表示「本次不改动该键」，故界面每次保存都会
    显式传全量取值。
    """
    env_path = BASE_DIR / ".env"
    values = {
        "LLM_PROVIDER_MODE": (llm_mode or "").strip(),
        "ASR_PROVIDER": (asr_mode or "").strip(),
        "LOCAL_LLM_BASE_URL": (local_base_url or "").strip(),
        "LOCAL_LLM_MODEL": (local_model or "").strip(),
        "LOCAL_ASR_MODEL": (asr_model or "").strip(),
    }
    _write_env_lines(env_path, _upsert_env_keys(_read_env_lines(env_path), values))

    for key, value in values.items():
        if value:
            os.environ[key] = value

    # 端点/模式变化后，网关缓存必须失效，否则仍走旧 provider
    try:
        from .gateway import reset_gateway

        reset_gateway()
    except Exception:  # pragma: no cover
        pass


def config_summary() -> str:
    """返回当前配置状态的人类可读描述（供界面提示）。"""
    cfg = load_config()
    app_id, asr_key, llm_key = cfg["app_id"], cfg["asr_key"], cfg["llm_key"]
    has_chinese = bool(app_id) and any("\u4e00" <= ch <= "\u9fff" for ch in app_id + asr_key + llm_key)
    if has_chinese:
        return "讯飞配置格式无效：请填写真实的 APPID、ASR 密钥和星火 APIPassword，不要填中文占位文字。"

    # 本地/混合模式优先展示决策链
    from .services.local import local_availability

    llm_mode, asr_mode = llm_provider_mode(), asr_provider_mode()
    cloud_ready = bool(app_id and asr_key and llm_key)
    if llm_mode != PROVIDER_CLOUD or asr_mode != PROVIDER_CLOUD:
        try:
            local = local_availability()
            local_llm_ok, local_llm_msg = local.get("llm", (False, "未检测"))
            local_asr_ok, local_asr_msg = local.get("asr", (False, "未检测"))
        except Exception as error:  # pragma: no cover - 探测失败不影响启动
            local_llm_ok, local_llm_msg = False, str(error)
            local_asr_ok, local_asr_msg = False, str(error)
        mode_label = {
            PROVIDER_LOCAL: "本地优先",
            PROVIDER_AUTO: "自动选择",
            PROVIDER_HYBRID: "端云协同",
        }.get(llm_mode, llm_mode)
        return (
            f"模型调度：{mode_label}（LLM={llm_mode} / ASR={asr_mode}）。"
            f"本地大模型：{'就绪' if local_llm_ok else '不可用'}（{local_llm_msg}）；"
            f"本地识别：{'就绪' if local_asr_ok else '不可用'}（{local_asr_msg}）；"
            f"云端凭据：{'已配置' if cloud_ready else '未配置'}。"
            "高敏（L4）内容将强制本地推理，任何一侧不可用都会沿降级链回落。"
        )

    if cloud_ready:
        return "已检测到讯飞开放平台配置：将调用讯飞语音转写与星火大模型生成真实会议纪要。"
    return "未检测到讯飞配置：当前为演示模式，系统会使用内置会议样例，而不会识别上传音频。"


def local_model_summary() -> dict:
    """汇总本地模型可用性（供界面「设置」面板展示）。"""
    from .services.local import local_availability

    result: dict = {
        "llm_mode": llm_provider_mode(),
        "asr_mode": asr_provider_mode(),
        "llm": local_llm_config(),
        "asr": local_asr_config(),
        "available": {},
    }
    try:
        result["available"] = {k: {"ok": v[0], "message": v[1]} for k, v in local_availability().items()}
    except Exception as error:  # pragma: no cover
        result["available"] = {"error": {"ok": False, "message": str(error)}}
    return result
