"""流式处理层 — 演示替身与离线降级服务。

在未配置讯飞凭据时，系统不应崩溃，而应以**演示模式**运行：
``DemoSpeechService`` 返回内置会议样例，``DemoIntelligenceService`` 返回
预置摘要与决策，使整套界面、存储与追踪链路可离线端到端演示。
"""
from __future__ import annotations

from datetime import date, timedelta

from ..config import (
    PROVIDER_AUTO,
    PROVIDER_CLOUD,
    PROVIDER_LOCAL,
    asr_provider_mode,
    llm_provider_mode,
    load_config,
    local_asr_engine,
)
from ..domain import DecisionPayload, SegmentPayload
from .asr import SpeechService, XunfeiRealtimeSpeechService, XunfeiSpeechService
from .llm import XunfeiIntelligenceService
from .local import (
    LocalIntelligenceService,
    LocalModelUnavailable,
    LocalRealtimeSpeechService,
    LocalWhisperSpeechService,
)
from .rule_extractor import extract_decisions


def build_local_realtime_service(*, diarization=None) -> object:
    """按 ``LOCAL_ASR_ENGINE`` 选本地实时识别引擎（默认 whisper，可切 funasr）。

    两条路径的契约一致（``transcribe_stream`` / ``transcribe_stream_from_queue``），
    上层无需感知差异；``funasr`` 不可用时自动回退 ``whisper``，避免因模型缺失而
    让「本地模式」整条不可用。
    """
    if local_asr_engine() == "funasr":
        try:
            from .funasr_asr import FunAsrStreamingSpeechService

            service = FunAsrStreamingSpeechService(diarization=diarization)
            available, _reason = service.is_available()
            if available:
                return service
        except Exception:  # noqa: BLE001 - 回退到 whisper
            pass
    return LocalRealtimeSpeechService(diarization=diarization)


# 内置演示会议（含说话人标签，展示「说话人—时间—文本」三元组）
DEMO_SEGMENTS = [
    SegmentPayload("00:00", "00:42",
                   "王总：今天聚焦新一代供应链协同平台的上线进度、预算和关键风险，请各负责人只汇报需要管理层决策的事项。",
                   "明确会议范围：上线进度、预算与关键风险。", "王总"),
    SegmentPayload("00:43", "01:35",
                   "张敏：核心订单模块已完成联调，原计划八月十五日上线。当前风险是供应商主数据还缺少华东区域两家合作方的确认。",
                   "核心模块可按计划上线，但供应商主数据存在缺口。", "张敏"),
    SegmentPayload("01:36", "02:25",
                   "李浩：为避免影响上线，建议本周启动专项清洗，并由采购部在周五前确认两家合作方的主数据。",
                   "建议启动数据清洗，采购部周五前完成供应商确认。", "李浩"),
    SegmentPayload("02:26", "03:15",
                   "王总：同意这个方案。采购部负责人陈琳牵头，周五下班前给我书面确认；信息部同步准备灰度发布预案。",
                   "形成决策：陈琳负责供应商确认；信息部准备灰度发布预案。", "王总"),
    SegmentPayload("03:16", "04:05",
                   "赵强：预算方面，专项清洗预计增加十二万元。若按灰度发布，可以控制在年度 IT 预备费以内。",
                   "专项费用预计十二万元，可由年度 IT 预备费覆盖。", "赵强"),
    SegmentPayload("04:06", "04:55",
                   "王总：批准使用预备费，但费用使用要按周汇报。项目上线日期仍定在八月十五日，不再调整。",
                   "批准预算并确认八月十五日上线，要求每周汇报费用。", "王总"),
]


class DemoIntelligenceService:
    """演示用抽取服务：返回预置摘要与决策（不发起任何网络请求）。"""

    def analyze(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload]]:
        summary = (
            "管理层确认供应链协同平台于8月15日上线，批准12万元数据清洗专项预算。"
            "采购部负责供应商主数据确认，信息部准备灰度发布预案，并按周汇报费用。"
        )
        today = date.today()
        decisions = [
            DecisionPayload(
                "启动供应商主数据专项清洗，确保不影响8月15日上线。",
                "王总：同意这个方案。采购部负责人陈琳牵头，周五下班前给我书面确认；信息部同步准备灰度发布预案。",
                "确认华东区域两家合作方的供应商主数据并提交书面确认。", "陈琳",
                today + timedelta(days=4), extractor="demo", confidence=0.9, speaker="王总",
                source_start_time="02:26",
                elements={"TASK": "确认华东区域两家合作方的供应商主数据并提交书面确认", "PERSON": "陈琳", "TIME": (today + timedelta(days=4)).isoformat()},
            ),
            DecisionPayload(
                "信息部采用灰度发布方式，为8月15日上线做好预案。",
                "信息部同步准备灰度发布预案。",
                "编制并评审供应链平台灰度发布预案。", "赵强",
                today + timedelta(days=7), extractor="demo", confidence=0.85, speaker="王总",
                source_start_time="02:26",
                elements={"TASK": "编制并评审供应链平台灰度发布预案", "PERSON": "赵强", "TIME": (today + timedelta(days=7)).isoformat()},
            ),
            DecisionPayload(
                "批准12万元专项清洗预算，从年度IT预备费列支。",
                "王总：批准使用预备费，但费用使用要按周汇报。",
                "建立专项费用周报并在每周例会上汇报。", "张敏",
                today + timedelta(days=7), extractor="demo", confidence=0.85, speaker="王总",
                source_start_time="04:06",
                elements={"TASK": "建立专项费用周报并在每周例会上汇报", "PERSON": "张敏", "TIME": (today + timedelta(days=7)).isoformat()},
            ),
        ]
        return summary, decisions


class DemoSpeechService:
    """演示用识别服务：直接返回内置样例片段。"""

    def transcribe(self, audio_path: str | None) -> list[SegmentPayload]:
        return list(DEMO_SEGMENTS)


class LLMNotConfiguredError(RuntimeError):
    """未配置大模型密钥时抛出，提示调用方切换到规则兜底路径。"""


# ---------------------------------------------------------------------------
# 可用性探测（带短时缓存，避免界面轮询时反复请求本地服务）
# ---------------------------------------------------------------------------

_PROBE_LOCK = __import__("threading").Lock()
_PROBE_CACHE: dict[str, tuple[float, bool, str]] = {}
_PROBE_TTL = 15.0


def _cached_probe(key: str, probe) -> tuple[bool, str]:
    """短时缓存探测结果：本地服务状态不会秒级剧变，避免频繁请求阻塞界面。"""
    import time as _time

    now = _time.time()
    with _PROBE_LOCK:
        cached = _PROBE_CACHE.get(key)
        if cached and now - cached[0] < _PROBE_TTL:
            return cached[1], cached[2]
    try:
        ok, message = probe()
    except Exception as error:  # pragma: no cover - 探测失败按不可用处理
        ok, message = False, str(error)
    with _PROBE_LOCK:
        _PROBE_CACHE[key] = (now, ok, message)
    return ok, message


def local_llm_ready() -> tuple[bool, str]:
    """本地大模型是否就绪（带 15s 缓存）。"""
    return _cached_probe("llm", LocalIntelligenceService().is_available)


def local_asr_ready() -> tuple[bool, str]:
    """本地识别模型是否就绪（带 15s 缓存）。"""
    return _cached_probe("asr", LocalWhisperSpeechService().is_available)


def refresh_local_probe() -> None:
    """清空探测缓存（用户点「重新检测」时调用）。"""
    with _PROBE_LOCK:
        _PROBE_CACHE.clear()
    try:
        from .local import refresh_local_availability

        refresh_local_availability()
    except Exception:  # pragma: no cover - 清理失败不影响主流程
        pass


# ---------------------------------------------------------------------------
# provider 工厂：云端 / 本地 / 自动 三态解析
# ---------------------------------------------------------------------------

def resolve_speech_service(mode: str | None = None) -> tuple[object, str]:
    """解析出批量识别服务，返回 ``(服务实例, 实际 provider)``。

    解析规则（与网关的降级思想一致，但识别侧不静默降级到演示，
    而是明确抛出可操作的错误，避免把「没配好」伪装成「识别成功」）：

    * ``local``：必须安装 faster-whisper，否则提示安装命令；
    * ``auto``：本地就绪 → 本地；本地不可用且云端凭据齐备 → 云端；否则演示；
    * ``cloud``：云端凭据齐备 → 云端；否则演示模式。
    """
    cfg = load_config()
    mode = (mode or asr_provider_mode()).lower()
    cloud_ready = bool(cfg["app_id"] and cfg["asr_key"]) and not _has_chinese(cfg)

    if mode == PROVIDER_LOCAL:
        return LocalWhisperSpeechService(), "local"

    if mode == PROVIDER_AUTO:
        local_ok, _ = local_asr_ready()
        if local_ok:
            return LocalWhisperSpeechService(), "local"
        if cloud_ready:
            return XunfeiSpeechService(cfg["app_id"], cfg["asr_key"]), "cloud"
        return DemoSpeechService(), "demo"

    if cloud_ready:
        return XunfeiSpeechService(cfg["app_id"], cfg["asr_key"]), "cloud"
    return DemoSpeechService(), "demo"


def resolve_intelligence_service(mode: str | None = None) -> tuple[object, str]:
    """解析出批量抽取服务，返回 ``(服务实例, 实际 provider)``。

    注意：这里返回的是**未经网关**的裸 provider，仅用于 ``build_services()``
    的轻量场景；实时/批量主链路请走 ``gateway.build_gateway()``，
    由网关统一负责脱敏、熔断与多级降级。
    """
    cfg = load_config()
    mode = (mode or llm_provider_mode()).lower()
    cloud_ready = bool(cfg["llm_key"]) and not _has_chinese(cfg)

    if mode in (PROVIDER_LOCAL,):
        return LocalIntelligenceService(), "local"

    if mode == PROVIDER_AUTO:
        local_ok, _ = local_llm_ready()
        if local_ok:
            return LocalIntelligenceService(), "local"
        if cloud_ready:
            return XunfeiIntelligenceService(cfg["llm_key"]), "cloud"
        return DemoIntelligenceService(), "demo"

    if cloud_ready:
        return XunfeiIntelligenceService(cfg["llm_key"]), "cloud"
    return DemoIntelligenceService(), "demo"


def _has_chinese(cfg: dict[str, str]) -> bool:
    """判断配置是否仍为中文占位文字（常见误填）。"""
    return any(
        "\u4e00" <= ch <= "\u9fff"
        for ch in cfg.get("app_id", "") + cfg.get("asr_key", "") + cfg.get("llm_key", "")
    )


def build_services() -> tuple[SpeechService, object]:
    """按当前配置构造 ``(批量识别服务, 抽取服务)``。

    这是开题报告所说的 "provider 分支点"，也是混合架构（本地/云端）切换的
    统一入口：上层管线只依赖 ``SpeechService`` / ``IntelligenceService`` 契约，
    因此切换部署形态无需改动任何业务代码。
    """
    cfg = load_config()
    if _has_chinese(cfg):
        raise RuntimeError(
            "讯飞配置格式无效：请在讯飞开放平台控制台获取真实的 APPID、ASR 密钥和星火 APIPassword，"
            "不要保留中文占位文字。"
        )
    speech, _ = resolve_speech_service()
    intelligence, _ = resolve_intelligence_service()
    return speech, intelligence


def build_realtime_service(mode: str | None = None, *, diarization=None) -> object:
    """构造实时流式识别服务（RTASR 云端 或 本地 VAD 分段）。

    实时侧按 ``ASR_PROVIDER`` 解析：``local`` 走本地方案（VAD 分段 + Whisper），
    ``auto`` 在本地就绪时优先本地，否则回落云端 RTASR。
    ``mode`` 可覆盖配置（供界面按本次会话临时切换）。

    ``diarization`` 为可选的 ``StreamDiarization``（说话人分离器）。两种识别
    引擎**都**支持挂载：说话人分离依赖的是「音频 + 时间戳」，与识别引擎无关，
    因此云端、本地、离线三条路径的分离能力完全一致。
    """
    cfg = load_config()
    mode = (mode or asr_provider_mode()).lower()
    cloud_ready = bool(cfg["app_id"] and cfg["asr_key"]) and not _has_chinese(cfg)

    if mode == PROVIDER_LOCAL:
        return build_local_realtime_service(diarization=diarization)
    if mode == PROVIDER_AUTO:
        local_ok, _ = local_asr_ready()
        if local_ok:
            return build_local_realtime_service(diarization=diarization)
    if not cloud_ready:
        raise RuntimeError(
            "实时流式处理需要讯飞配置（IFLYTEK_APP_ID + IFLYTEK_ASR_SECRET_KEY）"
            "或本地识别模型（识别引擎选「本地」并安装 faster-whisper）。请通过「设置」菜单配置。"
        )
    return XunfeiRealtimeSpeechService(cfg["app_id"], cfg["asr_key"], diarization=diarization)


def build_realtime_spoken_service(*, diarization=None) -> object | None:
    """仅当本地识别就绪时返回本地实时服务（供「离线优先」场景显式调用）。"""
    local_ok, _ = local_asr_ready()
    if not local_ok:
        return None
    return build_local_realtime_service(diarization=diarization)


def rule_decisions(segments: list[SegmentPayload]) -> list[DecisionPayload]:
    """规则兜底抽取的便捷入口（供管线在没有 llm_key 时直接调用）。"""
    return [DecisionPayload(**item) for item in extract_decisions(segments)]
