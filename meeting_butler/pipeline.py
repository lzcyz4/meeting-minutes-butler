"""流式处理层 — 实时转写管线：接入 → 转写 → 增量抽取 → 落库。

这是系统的核心链路，对应开题报告「实时流数据采集与增量结果处理」：

```
音频来源(文件/麦克风/系统内录)
        ↓  采集层归一化为 16kHz/16bit/单声道 PCM，按 1280B / 40ms 分帧
   实时识别服务(云端 RTASR WebSocket  |  本地 VAD 分段 + Whisper)
        ↓  区分 partial（识别中）/ final（已锁定）双态回传
   内存共享缓冲区 _RT_LIVE ──► 界面定时快照渲染（不阻塞识别线程）
        ↓  仅 final 片段触发增量抽取（避免对半成品文本做无效分析）
   模型网关(端云调度 + 分级脱敏 + 熔断降级)
        ↓  增量写入 Decision / ActionItem，并回填来源片段与说话人
   数据库(会议 / 片段 / 决策 / 待办 / 审计日志)
```

设计要点：
* **并发**：识别在后台守护线程执行；界面线程通过缓冲区快照读取，互不阻塞；
* **节流**：增量抽取按「新增 final 数 ≥ 1 且距上次 ≥ 4s」或「距上次 ≥ 15s」触发；
* **可中断**：用户点击停止后立即冻结缓冲区，丢弃 in-flight partial，再产出定稿纪要；
* **端云可切换**：识别服务由 ``build_realtime_service()`` 按 ``ASR_PROVIDER`` 解析，
  抽取由模型网关按会议敏感度路由，离线环境（``ASR_PROVIDER=local`` +
  ``LLM_PROVIDER_MODE=local``）可完全不依赖外网运行；
* **说话人分离**：每次实时会话构造一个 ``StreamDiarization`` 并挂到识别服务上，
  同时登记到 ``diarization.REGISTRY`` 供界面读取说话人列表。识别引擎自己断句、
  分离器事后按时间戳回溯取音，所以**不增加识别延迟**（详见 ``diarization.stream``）。
  设 ``DIARIZATION_ENABLED=0`` 可整体关闭；
* **自愈**：任一步异常都会把会议标记为已完成并写入 ``error_message``，界面可提示用户。
"""
from __future__ import annotations

import os
import queue
import threading
import time
from contextlib import contextmanager
from typing import Generator

from . import audio, repository
from .config import load_config
from .db import SessionLocal
from .domain import DecisionPayload, Meeting, SegmentPayload
from .services.llm import XunfeiIntelligenceService

# 增量抽取节流参数
ANALYZE_MIN_INTERVAL = 4.0     # 有新 final 时的最小抽取间隔（秒）
ANALYZE_MAX_INTERVAL = 15.0    # 无新 final 时的强制抽取间隔（秒）


def diarization_enabled() -> bool:
    """说话人分离总开关（``DIARIZATION_ENABLED=0`` 关闭，默认开启）。"""
    return os.getenv("DIARIZATION_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")


@contextmanager
def live_diarization(meeting_id: int | None = None):
    """为一次实时会话准备说话人分离器，并登记到全局注册表。

    登记的目的是让**界面线程**能读到说话人列表（编号、显示名、语速时长），
    与 ``LIVE_BUFFER`` 是同一套思路：识别线程持有，界面线程按快照读取。
    会话结束（含异常）时注销，避免界面读到已停止会话的陈旧列表。

    **传 ``meeting_id`` 时同时把推送的音频落盘**：实时链路只能边收边判，会议结束后
    才有条件用完整音频做一次离线重聚类（实测公开语料 DER 51.21% → 31.49%）。
    落盘由 ``DIARIZATION_OFFLINE`` 控制，关闭或录音不可用时自动跳过。
    """
    from .diarization.diarizer import REGISTRY
    from .diarization.stream import build_stream_diarization

    stream = build_stream_diarization(enabled=diarization_enabled())
    recorder = None
    if stream is not None and meeting_id is not None:
        recorder = _start_recording(meeting_id)
        if recorder is not None:
            stream.attach_recorder(recorder)
    REGISTRY.attach(stream.diarizer if stream is not None else None)
    try:
        yield stream
    finally:
        REGISTRY.detach()
        if recorder is not None:
            recorder.close()


def _start_recording(meeting_id: int):
    """按配置启动实时会话音频落盘；离线重聚类关闭或录音不可用时返回 ``None``。"""
    from .config import offline_diarization_backend

    try:
        if offline_diarization_backend() == "off":
            return None
        recorder = audio.PcmRecorder(audio.realtime_recording_path(meeting_id))
        return recorder if recorder.active else None
    except Exception:  # noqa: BLE001 - 录音只是后处理输入，失败不影响识别
        return None


# ---------------------------------------------------------------------------
# 内存共享缓冲区：解耦「界面显示」与「数据库落库」
# ---------------------------------------------------------------------------

class RealtimeLiveBuffer:
    """实时转写内存缓冲区。

    识别线程每收到一帧结果调用 ``update()``；用户停止时 ``mark_stopped()``
    冻结缓冲区，此后即使仍有 in-flight 结果也不再更新显示；界面按固定
    频率读取 ``snapshot()`` 渲染，天然支持「逐字识别」与「识别中…」提示。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.segments: list[dict] = []
        self.stop_requested = False

    def reset(self) -> None:
        with self._lock:
            self.segments = []
            self.stop_requested = False

    def update(self, display: list[SegmentPayload]) -> None:
        with self._lock:
            if self.stop_requested:
                return
            self.segments = [
                {
                    "start": s.start_time,
                    "end": s.end_time,
                    "text": s.text,
                    "speaker": s.speaker,
                    "is_partial": s.is_partial,
                }
                for s in display
            ]

    def mark_stopped(self) -> None:
        with self._lock:
            self.stop_requested = True

    def snapshot(self) -> tuple[list[dict], bool]:
        with self._lock:
            return list(self.segments), self.stop_requested


LIVE_BUFFER = RealtimeLiveBuffer()


# ---------------------------------------------------------------------------
# 实时会话状态（进程内单例；RTASR 同一 APPID 同时只能保持一个连接）
# ---------------------------------------------------------------------------

class RealtimeSession:
    """实时处理会话状态：当前会议、来源模式、各来源的停止标记。"""

    def __init__(self) -> None:
        self.meeting_id: int | None = None
        self.mode: str | None = None          # file | mic | internal
        self.mic_stopped = False
        self.internal_stopped = False

    def reset(self) -> None:
        self.meeting_id = None
        self.mode = None
        self.mic_stopped = False
        self.internal_stopped = False
        LIVE_BUFFER.reset()
        audio.MIC_STOP_EVENT.clear()
        audio.INTERNAL_AUDIO_STOP_EVENT.clear()

    def as_dict(self) -> dict:
        """兼容旧接口的字典视图（部分界面代码按下标读取）。"""
        return {
            "meeting_id": self.meeting_id,
            "mode": self.mode,
            "mic_stopped": self.mic_stopped,
            "internal_stopped": self.internal_stopped,
        }

    def update(self, **kwargs) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


SESSION = RealtimeSession()


# ---------------------------------------------------------------------------
# 抽取编排（经统一模型网关：端云调度 + 分级脱敏 + 多级降级）
# ---------------------------------------------------------------------------

def _build_cloud_service(llm_key: str):
    """按配置构造云端抽取服务；未配置密钥时返回 None。"""
    if not llm_key:
        return None
    return XunfeiIntelligenceService(llm_key)


def _gateway(llm_key: str, *, prefer_local: bool | None = None):
    """构造（缓存）模型网关；云端服务在首次配置密钥后自动补齐。"""
    from .gateway import build_gateway

    if prefer_local is None:
        from .config import PROVIDER_LOCAL, llm_provider_mode

        mode = llm_provider_mode()
        prefer_local = mode == PROVIDER_LOCAL
    return build_gateway(cloud_service=_build_cloud_service(llm_key), prefer_local=prefer_local)


def _analyze_finals(
    segments: list[SegmentPayload], llm_key: str, *, level: str = "L2", meeting_id: int | None = None,
    prefer_local: bool | None = None,
):
    """对已锁定片段执行抽取。

    抽取路径按「开题报告主线优先」的顺序选择：

    1. **BIO 序列标注模型**（主线）。开题报告「研究内容（2）」要求基于 BIO
       标注的三要素抽取模型，因此模型就绪时优先走这条路径，产出
       ``extractor="bio"``，不再经过端云网关；
    2. **端云网关 / 规则兜底**（可选增强）。模型未训练或未装 torch 时退回原有
       网关链路（含脱敏、降级），保证功能不因模型缺失而不可用。

    返回 ``(摘要, 决策列表, 来源标注, 说明)``。来源取值为
    ``bio`` / ``local`` / ``cloud`` / ``rule``，供界面显示与审计。
    """
    finals = [s for s in segments if s.is_final]
    if not finals:
        from .gateway import SOURCE_RULE

        return "", [], SOURCE_RULE, "无有效片段"

    # 主线：BIO 抽取模型
    bio = _bio_extractor()
    if bio is not None:
        decisions = bio.extract(finals)
        if decisions:
            return "", decisions, "bio", f"BIO 序列标注模型，命中 {len(decisions)} 条"

    # 可选增强：端云网关（含脱敏与降级）
    from .compliance import Masker

    gw = _gateway(llm_key, prefer_local=prefer_local)
    result = gw.extract(finals, level=level, masker=Masker(), meeting_id=meeting_id)
    return result.summary, result.decisions, result.source, result.note


def _bio_extractor():
    """按可用性返回 BIO 抽取器；未训练/未装 torch 时返回 ``None``。

    这一层刻意做成惰性 + 容错：``torch`` 是可选依赖，未安装时
    ``annotation`` 子包仍要能正常导入，主链路不应因此报错。
    """
    try:
        from .annotation.extractor import build_default_extractor

        extractor = build_default_extractor()
    except Exception:  # noqa: BLE001 - 模型缺失不应影响主链路
        return None
    return extractor if getattr(extractor, "name", "") == "bio" else None


def incremental_analyze(
    meeting_id: int, segments: list[SegmentPayload], llm_key: str, *, prefer_local: bool | None = None,
) -> int:
    """增量抽取并落库；返回新增决策数。"""
    from .compliance import escalate_meeting_level, Masker

    finals = [s for s in segments if s.is_final]
    if not finals:
        return 0

    # 先做敏感度判定（只升不降），再据此路由抽取
    text_blob = "\n".join(s.text for s in finals)
    with SessionLocal() as db:
        meeting = db.get(Meeting, meeting_id)
        if meeting is None:
            return 0
        decision_sensitivity = escalate_meeting_level(meeting, text_blob)
        level = meeting.sensitivity_level
        db.commit()

    summary, decisions, source, note = _analyze_finals(
        segments, llm_key, level=level, meeting_id=meeting_id, prefer_local=prefer_local,
    )
    if not decisions and not summary:
        return 0

    with SessionLocal() as db:
        meeting = db.get(Meeting, meeting_id)
        if meeting is None:
            return 0
        if summary:
            meeting.summary = summary
        meeting.transcript = repository.render_transcript(finals)
        added = repository.upsert_decisions(
            db, meeting, decisions,
            operation=f"实时流式抽取（{source}）", source=source,
        )
        db.commit()
    return added


def finalize_realtime_meeting(meeting_id: int, llm_key: str, *, source: str, prefer_local: bool | None = None) -> None:
    """实时会话收尾：清理 partial、生成定稿摘要与决策、标记完成。"""
    with SessionLocal() as db:
        meeting = db.get(Meeting, meeting_id)
        if meeting is None:
            return

        repository.purge_partial_segments(db, meeting_id)
        rows = repository.list_segments(db, meeting_id, finals_only=True)
        finals = repository.segments_to_payloads(rows)

        if not finals:
            _discard_recording(meeting_id)
            hint = _diagnose_empty(source)
            meeting.summary = hint
            meeting.transcript = ""
            meeting.error_message = hint
            meeting.processing_status = "已完成"
            db.commit()
            return

        # 会议结束后用会话期间落盘的完整音频做一次离线重聚类，修正说话人归属
        finals = _refine_realtime_speakers(db, meeting_id, finals)

        # 敏感度判定（只升不降）后经网关抽取（端云调度 + 脱敏 + 降级）
        from .compliance import escalate_meeting_level
        escalate_meeting_level(meeting, "\n".join(s.text for s in finals))
        level = meeting.sensitivity_level
        db.commit()

        summary, decisions, gen_source, note = _analyze_finals(
            finals, llm_key, level=level, meeting_id=meeting_id, prefer_local=prefer_local,
        )
        operation = f"实时流式抽取（定稿·{gen_source}）"

        meeting.summary = summary
        meeting.transcript = repository.render_transcript(finals)
        repository.upsert_decisions(db, meeting, decisions, operation=operation, source=gen_source)
        repository.persist_realtime_segments(db, meeting, finals)
        meeting.processing_status = "已完成"
        if note:
            meeting.error_message = ""  # 降级说明已并入 summary/审计，不视为错误
        db.commit()


def _discard_recording(meeting_id: int) -> None:
    """删除实时会话的 PCM 录音（重聚类完成后清理，避免磁盘膨胀）。"""
    try:
        audio.realtime_recording_path(meeting_id).unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass


def _refine_realtime_speakers(
    db, meeting_id: int, finals: list,
) -> list:
    """实时会话收尾：用落盘的完整音频做**会议级离线重聚类**，回填说话人归属。

    实时链路受流式约束只能用在线贪心聚类（实测公开语料 DER 51.21%）；会议结束后
    拿到完整音频，即可改用「VAD 分段 → 段级嵌入 → 平均链接凝聚聚类 + Lloyd 细化 →
    按时间重叠回填」的离线路径（同协议 **31.49%**）。

    任何环节失败都**返回原片段**（只记审计），不影响定稿流程；录音文件一律清理。
    """
    path = audio.realtime_recording_path(meeting_id)
    try:
        from .config import offline_diarization_backend
        from .compliance import record_audit

        backend = offline_diarization_backend()
        if backend == "off" or not finals or not path.exists():
            return finals
        pcm = path.read_bytes()
        if len(pcm) < 2 * audio.TARGET_SAMPLE_RATE:   # 不足 1 秒，重聚类没有意义
            return finals

        from .diarization.batch_cluster import offline_diarize, remap_speakers_by_overlap
        from .diarization.benchmark import segment_by_vad
        from .diarization.features import pcm_to_float

        waveform = pcm_to_float(pcm)
        islands = segment_by_vad(waveform)
        if not islands:
            return finals
        hypothesis, used = offline_diarize(waveform, islands, backend=backend)
        refined = remap_speakers_by_overlap(finals, hypothesis)
        before = len({item.speaker for item in finals if item.speaker})
        after = len({item.speaker for item in refined if item.speaker})
        record_audit(
            "说话人重聚类",
            f"实时会话收尾完成：{used} 后端，说话人 {before} → {after} 人",
        )
        return refined
    except Exception as exc:  # noqa: BLE001 - 后处理失败不影响定稿
        try:
            from .compliance import record_audit

            record_audit("说话人重聚类", f"已跳过（{type(exc).__name__}）")
        except Exception:  # noqa: BLE001
            pass
        return finals
    finally:
        _discard_recording(meeting_id)


def _diagnose_empty(source: str) -> str:
    """没有识别到任何内容时，按来源给出可操作的排查提示。"""
    if source == "mic":
        with audio.MIC_AUDIO_STATS_LOCK:
            total_bytes = audio.MIC_AUDIO_STATS["bytes"]
            rms_max = audio.MIC_AUDIO_STATS["rms_max"]
        if total_bytes == 0:
            return "未收到麦克风音频。请确认已选择可用的麦克风输入设备并允许录音。"
        if rms_max < 50:
            return "检测到的麦克风音量过低（接近静音），未识别到有效语音。请检查麦克风是否正常工作。"
        return "未识别到语音内容。请确认发音清晰、环境噪声较小、网络正常。"
    if source == "internal":
        with audio.INTERNAL_AUDIO_STATS_LOCK:
            total_bytes = audio.INTERNAL_AUDIO_STATS["bytes"]
            rms_max = audio.INTERNAL_AUDIO_STATS["rms_max"]
        if total_bytes == 0:
            return "未收到系统内部音频。请确认已选择正确的回环/虚拟音频设备。"
        if rms_max < 50:
            return "检测到的系统内部音频音量过低（接近静音），未识别到有效语音。请检查设备是否正在播放声音。"
        return "未识别到语音内容。请确认所选设备有声音输出、发音清晰、网络正常。"
    return "未识别到语音内容。请确认音频文件包含清晰人声、格式为 mp3/wav/m4a，或改用「麦克风录音」方式重试。"


def _handle_pipeline_error(meeting_id: int, exc: Exception) -> None:
    err = f"{type(exc).__name__}: {exc}"
    with SessionLocal() as db:
        meeting = db.get(Meeting, meeting_id)
        if meeting is not None:
            meeting.processing_status = "已完成"
            meeting.error_message = err
            meeting.summary = f"实时处理失败：{err}（部分转写内容可能已保存，可前往会议详情查看）。"
            db.commit()


def _should_analyze(final_count: int, last_final_count: int, last_analyze_ts: float, now: float) -> bool:
    if final_count - last_final_count >= 1 and now - last_analyze_ts >= ANALYZE_MIN_INTERVAL:
        return True
    return now - last_analyze_ts >= ANALYZE_MAX_INTERVAL


def _run_stream(
    meeting_id: int,
    stream_factory,
    llm_key: str,
    *,
    source: str,
    stop_event: threading.Event | None = None,
    prefer_local: bool | None = None,
) -> None:
    """实时转写通用驱动循环（文件 / 设备来源共用）。"""
    try:
        final_segments: list[SegmentPayload] = []
        last_final_count = 0
        last_analyze_ts = time.time()

        for segments in stream_factory():
            if stop_event is not None and stop_event.is_set():
                break
            final_segments = segments
            LIVE_BUFFER.update(segments)
            with SessionLocal() as db:
                meeting = db.get(Meeting, meeting_id)
                if meeting is None:
                    break
                repository.persist_realtime_segments(db, meeting, segments)
            final_count = len([s for s in segments if s.is_final])
            now = time.time()
            if _should_analyze(final_count, last_final_count, last_analyze_ts, now):
                incremental_analyze(meeting_id, segments, llm_key, prefer_local=prefer_local)
                last_final_count = final_count
                last_analyze_ts = now
            time.sleep(0.001)

        if stop_event is not None and stop_event.is_set():
            LIVE_BUFFER.mark_stopped()
        finalize_realtime_meeting(meeting_id, llm_key, source=source, prefer_local=prefer_local)
    except Exception as exc:
        _handle_pipeline_error(meeting_id, exc)


# ---------------------------------------------------------------------------
# 三种来源的处理线程
#
# 界面可在本次会话内临时覆盖 provider（不写 .env），因此三个 run_* 管线都接受
# ``asr_mode`` / ``llm_mode`` 两个关键字参数：为空时按 .env 配置解析。
# ---------------------------------------------------------------------------

def _resolve_asr_mode(asr_mode: str | None) -> str | None:
    """把界面传入的 asr_mode 归一化；``None``/空表示沿用 .env 配置。"""
    mode = (asr_mode or "").strip().lower()
    return mode if mode in ("cloud", "local", "auto") else None


def _resolve_prefer_local(llm_mode: str | None) -> bool | None:
    """把界面传入的 llm_mode 转成网关的 ``prefer_local`` 语义。"""
    mode = (llm_mode or "").strip().lower()
    if mode == "local":
        return True
    if mode in ("cloud", "hybrid", "auto"):
        return False
    return None


def run_file_pipeline(
    meeting_id: int, audio_path: str, app_id: str, asr_key: str, llm_key: str,
    *, asr_mode: str | None = None, llm_mode: str | None = None,
) -> None:
    """文件来源：整段音频按帧推送识别（云端 RTASR 或 本地 VAD 分段）。"""
    from .services.demo import build_realtime_service

    with live_diarization(meeting_id) as stream:
        service = build_realtime_service(_resolve_asr_mode(asr_mode), diarization=stream)
        _run_stream(
            meeting_id,
            lambda: service.transcribe_stream(audio_path),
            llm_key, source="file", prefer_local=_resolve_prefer_local(llm_mode),
        )


def run_mic_pipeline(
    meeting_id: int, device_index: int | None, app_id: str, asr_key: str, llm_key: str,
    *, asr_mode: str | None = None, llm_mode: str | None = None,
) -> None:
    """麦克风来源：sounddevice 采集 → 队列 → 识别（云端或本地）。"""
    try:
        import sounddevice as sd
    except Exception as exc:
        _handle_pipeline_error(meeting_id, exc)
        return

    from .services.demo import build_realtime_service

    audio.reset_mic_state()
    LIVE_BUFFER.reset()
    audio.start_mic_debug_wav()
    try:
        stream = sd.InputStream(
            samplerate=audio.TARGET_SAMPLE_RATE, channels=audio.TARGET_CHANNELS,
            dtype="int16", callback=audio.mic_audio_callback,
            device=device_index, blocksize=None,
        )
        with stream:
            with live_diarization(meeting_id) as separation:
                service = build_realtime_service(
                    _resolve_asr_mode(asr_mode), diarization=separation,
                )
                _run_stream(
                    meeting_id,
                    lambda: service.transcribe_stream_from_queue(audio.MIC_AUDIO_QUEUE, audio.MIC_STOP_EVENT),
                    llm_key, source="mic", stop_event=audio.MIC_STOP_EVENT,
                    prefer_local=_resolve_prefer_local(llm_mode),
                )
    except Exception as exc:
        _handle_pipeline_error(meeting_id, exc)
    finally:
        audio.close_mic_debug_wav()


def run_internal_pipeline(
    meeting_id: int, device_index: int | None, app_id: str, asr_key: str, llm_key: str,
    *, asr_mode: str | None = None, llm_mode: str | None = None,
) -> None:
    """系统内部音频来源：回环/虚拟声卡采集 → 队列 → 识别（云端或本地）。"""
    try:
        import sounddevice as sd
    except Exception as exc:
        _handle_pipeline_error(meeting_id, exc)
        return

    from .services.demo import build_realtime_service

    audio.reset_internal_state()
    LIVE_BUFFER.reset()
    try:
        stream = sd.InputStream(
            samplerate=audio.TARGET_SAMPLE_RATE, channels=audio.TARGET_CHANNELS,
            dtype="int16", callback=audio.internal_audio_callback,
            device=device_index, blocksize=None,
        )
        with stream:
            with live_diarization(meeting_id) as separation:
                service = build_realtime_service(
                    _resolve_asr_mode(asr_mode), diarization=separation,
                )
                _run_stream(
                    meeting_id,
                    lambda: service.transcribe_stream_from_queue(
                        audio.INTERNAL_AUDIO_QUEUE, audio.INTERNAL_AUDIO_STOP_EVENT),
                    llm_key, source="internal", stop_event=audio.INTERNAL_AUDIO_STOP_EVENT,
                    prefer_local=_resolve_prefer_local(llm_mode),
                )
    except Exception as exc:
        _handle_pipeline_error(meeting_id, exc)


# ---------------------------------------------------------------------------
# 对外 API（界面层调用）
# ---------------------------------------------------------------------------

def _create_live_meeting(title: str, audio_path: str | None, source_type: str) -> int:
    with SessionLocal() as db:
        meeting = repository.create_meeting(
            db, title.strip() or "实时流式会议", audio_path,
            source_type=source_type, status="进行中", summary="实时转写进行中…",
        )
        return meeting.id


def get_live_meeting() -> Meeting | None:
    """返回当前实时会议（从数据库取最新快照）。"""
    meeting_id = SESSION.meeting_id
    if not meeting_id:
        return None
    with SessionLocal() as db:
        return db.get(Meeting, meeting_id)


def diarization_snapshot() -> list[dict]:
    """当前实时会话已检出的说话人列表（供界面渲染说话人面板）。

    列表元素形如 ``{"label": "SPK-1", "display": "说话人 1", "name": "",
    "manual": False, "segments": 4, "speech_ms": 15200}``。会话未开始或
    已被关闭（``DIARIZATION_ENABLED=0``）时返回空列表，界面据此隐藏面板。
    """
    from .diarization.diarizer import REGISTRY

    return REGISTRY.snapshot()


def rename_speaker(label: str, name: str) -> bool:
    """把匿名标签改为真实姓名（改名后所有引用该标签的片段都会显示姓名）。"""
    from .diarization.diarizer import REGISTRY

    return REGISTRY.rename(label, name)


def start_realtime_file(
    title: str, audio_path: str, app_id: str, asr_key: str, llm_key: str,
    *, asr_mode: str | None = None, llm_mode: str | None = None,
) -> int:
    meeting_id = _create_live_meeting(title, audio_path, "file")
    SESSION.update(meeting_id=meeting_id, mode="file", mic_stopped=False, internal_stopped=False)
    LIVE_BUFFER.reset()
    threading.Thread(
        target=run_file_pipeline,
        args=(meeting_id, audio_path, app_id, asr_key, llm_key),
        kwargs={"asr_mode": asr_mode, "llm_mode": llm_mode},
        daemon=True,
    ).start()
    return meeting_id


def start_realtime_mic(
    title: str, device_index: int | None, app_id: str, asr_key: str, llm_key: str,
    *, asr_mode: str | None = None, llm_mode: str | None = None,
) -> int:
    meeting_id = _create_live_meeting(title, None, "mic")
    SESSION.update(meeting_id=meeting_id, mode="mic", mic_stopped=False, internal_stopped=False)
    threading.Thread(
        target=run_mic_pipeline,
        args=(meeting_id, device_index, app_id, asr_key, llm_key),
        kwargs={"asr_mode": asr_mode, "llm_mode": llm_mode},
        daemon=True,
    ).start()
    return meeting_id


def start_realtime_internal(
    title: str, device_index: int | None, app_id: str, asr_key: str, llm_key: str,
    *, asr_mode: str | None = None, llm_mode: str | None = None,
) -> int:
    meeting_id = _create_live_meeting(title, None, "internal")
    SESSION.update(meeting_id=meeting_id, mode="internal", mic_stopped=False, internal_stopped=False)
    threading.Thread(
        target=run_internal_pipeline,
        args=(meeting_id, device_index, app_id, asr_key, llm_key),
        kwargs={"asr_mode": asr_mode, "llm_mode": llm_mode},
        daemon=True,
    ).start()
    return meeting_id


def stop_realtime_mic() -> None:
    audio.stop_mic_capture()
    LIVE_BUFFER.mark_stopped()
    SESSION.mic_stopped = True


def stop_realtime_internal() -> None:
    audio.stop_internal_capture()
    LIVE_BUFFER.mark_stopped()
    SESSION.internal_stopped = True


def reset_realtime() -> None:
    SESSION.reset()


def current_audio_stats(mode: str) -> dict:
    """返回当前来源的采集统计（供界面诊断提示）。"""
    if mode == "mic":
        with audio.MIC_AUDIO_STATS_LOCK:
            return dict(audio.MIC_AUDIO_STATS)
    if mode == "internal":
        with audio.INTERNAL_AUDIO_STATS_LOCK:
            return dict(audio.INTERNAL_AUDIO_STATS)
    return {}


def configured_llm_key() -> str:
    return load_config()["llm_key"]
