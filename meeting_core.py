"""会议纪要管家 — 核心业务逻辑（兼容门面）。

> **架构说明（v2.0 重构）**
>
> 原先的"单体业务模块"已按开题报告的四层架构拆分为 ``meeting_butler`` 包：
>
> | 分层 | 模块 |
> |------|------|
> | 接入层 | ``meeting_butler.config`` / ``meeting_butler.audio`` |
> | 流式处理层 | ``meeting_butler.services`` / ``meeting_butler.pipeline`` / ``meeting_butler.batch`` |
> | 抽取与知识层 | ``meeting_butler.services.extraction`` / ``meeting_butler.tracking`` / ``meeting_butler.repository`` |
> | 应用层 | ``meeting_butler.export`` / ``meeting_butler.auth`` / ``meeting_butler.seed`` |
>
> 本文件仅作为**兼容门面**保留：把包内符号重导出到顶层命名空间，
> 保证既有调用方（``desktop_app.py``、``tests/``、``evaluation/``、
> 以及所有 ``import meeting_core as core`` 的代码）无需改动即可继续工作。
>
> 新代码请直接 ``import meeting_butler as mb``。
"""
from __future__ import annotations

from meeting_butler import *  # noqa: F401,F403
from meeting_butler import __all__ as _PKG_ALL
import meeting_butler as _pkg

# ---------------------------------------------------------------------------
# 兼容层：把包内所有公开符号注入本模块命名空间
# ---------------------------------------------------------------------------

_globals = globals()
for _name in dir(_pkg):
    if not _name.startswith("__"):
        _globals.setdefault(_name, getattr(_pkg, _name))

# ---------------------------------------------------------------------------
# 旧版私有名 → 新版模块名的兼容别名
# ---------------------------------------------------------------------------

# 全局实时会话状态：旧代码按 ``RT_STATE.get("meeting_id")`` / 下标赋值使用
RT_STATE = _pkg.SESSION.as_dict()


def _sync_rt_state() -> None:
    """把会话对象的状态同步进 RT_STATE 字典（保持旧访问方式可用）。"""
    RT_STATE.update(_pkg.SESSION.as_dict())


class _SyncedRTState(dict):
    """RT_STATE 的字典视图：写回时同步到 ``SESSION``。"""

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if hasattr(_pkg.SESSION, key):
            setattr(_pkg.SESSION, key, value)

    def update(self, *args, **kwargs):  # type: ignore[override]
        super().update(*args, **kwargs)
        for key, value in dict(*args, **kwargs).items():
            if hasattr(_pkg.SESSION, key):
                setattr(_pkg.SESSION, key, value)


RT_STATE = _SyncedRTState(_pkg.SESSION.as_dict())

# 实时共享缓冲区（旧名 _RT_LIVE）
_RT_LIVE = _pkg.LIVE_BUFFER

# 采集队列 / 统计 / 停止事件（旧私有名）
_MIC_AUDIO_QUEUE = _pkg.audio.MIC_AUDIO_QUEUE
_MIC_STOP_EVENT = _pkg.audio.MIC_STOP_EVENT
_MIC_AUDIO_STATS = _pkg.audio.MIC_AUDIO_STATS
_MIC_AUDIO_STATS_LOCK = _pkg.audio.MIC_AUDIO_STATS_LOCK
_INTERNAL_AUDIO_QUEUE = _pkg.audio.INTERNAL_AUDIO_QUEUE
_INTERNAL_AUDIO_STOP_EVENT = _pkg.audio.INTERNAL_AUDIO_STOP_EVENT
_INTERNAL_AUDIO_STATS = _pkg.audio.INTERNAL_AUDIO_STATS
_INTERNAL_AUDIO_STATS_LOCK = _pkg.audio.INTERNAL_AUDIO_STATS_LOCK

# ---------------------------------------------------------------------------
# 旧函数名 → 新实现（保持签名兼容）
# ---------------------------------------------------------------------------

generate_xunfei_signa = _pkg.generate_xunfei_signa
format_timestamp_ms = _pkg.format_timestamp_ms
_has_meaningful_text = _pkg.has_meaningful_text
get_audio_duration_ms = _pkg.get_audio_duration_ms
_estimate_duration_ms = _pkg.audio.estimate_duration_ms
_transcode_to_wav_16k_mono = _pkg.transcode_to_wav_16k_mono
_list_input_audio_devices = _pkg.list_input_audio_devices
_pcm_rms = _pkg.audio.pcm_rms
_start_mic_debug_wav = _pkg.start_mic_debug_wav
_write_mic_debug_pcm = _pkg.write_mic_debug_pcm
_close_mic_debug_wav = _pkg.close_mic_debug_wav
_mic_audio_callback = _pkg.audio.mic_audio_callback
_internal_audio_callback = _pkg.audio.internal_audio_callback

# 服务层
XunfeiSpeechService = _pkg.XunfeiSpeechService
XunfeiRealtimeSpeechService = _pkg.XunfeiRealtimeSpeechService
XunfeiIntelligenceService = _pkg.XunfeiIntelligenceService
XunfeiSliceIdGenerator = _pkg.SliceIdGenerator
DemoSpeechService = _pkg.DemoSpeechService
DemoIntelligenceService = _pkg.DemoIntelligenceService
DEMO_SEGMENTS = _pkg.DEMO_SEGMENTS
SpeechService = _pkg.SpeechService
IntelligenceService = _pkg.IntelligenceService


def get_services():
    """按配置构造 ``(批量识别服务, 抽取服务)``（兼容旧签名）。"""
    return _pkg.build_services()


# 数据模型
Base = _pkg.Base
Meeting = _pkg.Meeting
TranscriptSegment = _pkg.TranscriptSegment
Decision = _pkg.Decision
ActionItem = _pkg.ActionItem
ActionLog = _pkg.ActionLog
DecisionLog = _pkg.DecisionLog
SegmentPayload = _pkg.SegmentPayload
DecisionPayload = _pkg.DecisionPayload
engine = _pkg.engine
SessionLocal = _pkg.SessionLocal
select = _pkg.select


def split_transcript(transcript: str):
    """把整段转写文本按行拆为片段（兼容旧 helper）。"""
    payloads = []
    for line in (transcript or "").splitlines():
        line = line.strip()
        if line:
            payloads.append(SegmentPayload("00:00", "", line, "会议转写片段。"))
    return payloads


# 数据库
init_db = _pkg.init_db
migrate_action_item_schema = _pkg.migrate_schema
migrate_transcript_segments_schema = _pkg.migrate_schema
migrate_meetings_schema = _pkg.migrate_schema
get_meeting = _pkg.get_meeting
is_overdue = _pkg.is_overdue
effective_status = _pkg.effective_status
format_amount = _pkg.format_amount
seed_demo_meeting = _pkg.seed_demo_meeting


def create_meeting(title: str, file_path: str):
    """兼容旧签名：创建会议并保存音频路径（返回 ``(ok, message, id)``）。"""
    from pathlib import Path
    title = (title or "").strip()
    if not title:
        return False, "请输入会议标题。", None
    if not file_path or not Path(file_path).exists():
        return False, "请选择 MP3、WAV 或 M4A 音频文件。", None
    if Path(file_path).suffix.lower() not in _pkg.ALLOWED_SUFFIXES:
        return False, "仅支持 MP3、WAV、M4A 格式。", None
    with SessionLocal() as db:
        meeting = _pkg.create_meeting(db, title, file_path, source_type="file", status="待处理")
        return True, "会议已创建，可开始准实时处理。", meeting.id


def delete_meeting(meeting_id: int):
    """兼容旧签名：删除会议及其级联数据。"""
    try:
        if _pkg.SESSION.meeting_id == meeting_id:
            reset_rt_state()
        with SessionLocal() as db:
            ok = _pkg.delete_meeting(db, meeting_id)
        return (True, "会议已删除。") if ok else (False, "会议不存在。")
    except Exception as exc:
        return False, f"删除失败：{exc}"


# 抽取相关（兼容旧私有名）
_extract_rule_owner = _pkg.extract_owner
_extract_rule_deadline = _pkg.extract_deadline
_has_action_signal = _pkg.has_action_signal


def _rule_extract_decisions(segments):
    from meeting_butler.services.extraction import RuleElementExtractor
    return RuleElementExtractor().extract(list(segments))


def _upsert_decisions(db, meeting, decisions, operation="实时流式抽取"):
    return _pkg.upsert_decisions(db, meeting, decisions, operation=operation)


def _persist_realtime_segments(db, meeting, segments):
    return _pkg.repository.persist_realtime_segments(db, meeting, list(segments))


def log_change(db, action, operation: str, detail: str):
    """向待办写入一条审计日志。"""
    db.add(ActionLog(action_id=action.id, operation=operation, detail=detail))


def log_decision_change(db, decision, operation: str, detail: str):
    """向决策写入一条审计日志。"""
    db.add(DecisionLog(decision_id=decision.id, operation=operation, detail=detail))


def export_docx(meeting, decisions, actions) -> bytes:
    """导出会议纪要 DOCX 字节流（兼容旧签名）。"""
    return _pkg.save_docx(meeting, list(decisions), list(actions))


# 实时管线（兼容旧 API）
def _make_meeting(title: str, audio_path: str | None) -> int:
    return _pkg.pipeline._create_live_meeting(title, audio_path, "file")


def start_realtime_file(title, audio_path, app_id, asr_key, llm_key, *, asr_mode=None, llm_mode=None) -> int:
    meeting_id = _pkg.start_realtime_file(
        title, audio_path, app_id, asr_key, llm_key, asr_mode=asr_mode, llm_mode=llm_mode,
    )
    _sync_rt_state()
    return meeting_id


def start_realtime_mic(title, device_index, app_id, asr_key, llm_key, *, asr_mode=None, llm_mode=None) -> int:
    meeting_id = _pkg.start_realtime_mic(
        title, device_index, app_id, asr_key, llm_key, asr_mode=asr_mode, llm_mode=llm_mode,
    )
    _sync_rt_state()
    return meeting_id


def start_realtime_internal(title, device_index, app_id, asr_key, llm_key, *, asr_mode=None, llm_mode=None) -> int:
    meeting_id = _pkg.start_realtime_internal(
        title, device_index, app_id, asr_key, llm_key, asr_mode=asr_mode, llm_mode=llm_mode,
    )
    _sync_rt_state()
    return meeting_id


def stop_realtime_mic() -> None:
    _pkg.stop_realtime_mic()
    _sync_rt_state()


def stop_realtime_internal() -> None:
    _pkg.stop_realtime_internal()
    _sync_rt_state()


def _get_live_meeting():
    return _pkg.get_live_meeting()


def reset_rt_state() -> None:
    _pkg.reset_realtime()
    _sync_rt_state()


# 角色与登录
DEMO_USERS = _pkg.DEMO_USERS
login_user = _pkg.login_user
logout_user = _pkg.logout_user
current_user = _pkg.current_user
current_role = _pkg.current_role
can_edit = _pkg.can_edit
can_confirm = _pkg.can_confirm

# 配置
load_config = _pkg.load_config
save_config = _pkg.save_config
config_summary = _pkg.config_summary

# 混合架构：端云调度配置与探测
save_model_config = _pkg.save_model_config
local_model_summary = _pkg.local_model_summary
refresh_local_probe = _pkg.refresh_local_probe
llm_provider_mode = _pkg.llm_provider_mode
asr_provider_mode = _pkg.asr_provider_mode

# 路径常量
APP_DIR = _pkg.APP_DIR
DATA_DIR = _pkg.DATA_DIR
UPLOAD_DIR = _pkg.UPLOAD_DIR
DB_PATH = _pkg.DB_PATH
ALLOWED_SUFFIXES = _pkg.ALLOWED_SUFFIXES
STATUSES = _pkg.STATUSES
