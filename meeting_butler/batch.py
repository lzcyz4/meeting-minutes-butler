"""流式处理层 — 批量（离线）处理管线。

用于对已创建的会议音频执行一次完整转写 + 抽取，适合长音频与"补做纪要"场景。
与实时管线共用抽取与落库逻辑，只是识别走**长语音 HTTP API**（batch）
或本地 faster-whisper，不做分帧流式推送。

识别与抽取均按 provider 配置解析（见 ``services.demo`` 与 ``gateway``），
因此 ``ASR_PROVIDER=local`` + ``LLM_PROVIDER_MODE=local`` 时整条批量链路
可在完全离线的环境下运行。
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from . import repository
from .compliance import Masker, judge_sensitivity, record_audit
from .config import llm_provider_mode, offline_diarization_backend, PROVIDER_LOCAL
from .domain import DecisionPayload, Meeting, SegmentPayload, TranscriptSegment
from .services.demo import build_services


def _refine_speakers(audio_path: str | None, segments: list[SegmentPayload]) -> list[SegmentPayload]:
    """**离线重聚类**：会议级全局聚类后，把说话人归属回填到转写片段上。

    实时链路只能「边收边判」（在线贪心聚类，受流式约束）；批量处理拿到的是完整音频，
    因此可以走「VAD 分段 → 段级嵌入 → 平均链接凝聚聚类 → 时间重叠回填」的离线路径。
    实测（AliMeeting 远场 3 场 ×600 s）：在线聚类 51.21% → 离线重聚类 **31.49%**。

    任何环节失败（音频读不出、依赖缺失、模型未下载）都**原样返回**，不拖垮批量流程。
    """
    backend = offline_diarization_backend()
    if backend == "off" or not segments or not audio_path:
        return segments
    try:
        from .audio import read_pcm_from_file
        from .diarization.batch_cluster import offline_diarize, remap_speakers_by_overlap
        from .diarization.benchmark import segment_by_vad
        from .diarization.features import pcm_to_float

        waveform = pcm_to_float(read_pcm_from_file(audio_path))
        islands = segment_by_vad(waveform)
        if not islands:
            return segments
        hypothesis, used = offline_diarize(waveform, islands, backend=backend)
        refined = remap_speakers_by_overlap(segments, hypothesis)
        before = len({item.speaker for item in segments if item.speaker})
        after = len({item.speaker for item in refined if item.speaker})
        record_audit(
            "说话人重聚类",
            f"批量后处理完成：{used} 后端，说话人 {before} → {after} 人",
        )
        return refined
    except Exception as exc:  # noqa: BLE001 - 后处理失败不应影响主流程
        record_audit("说话人重聚类", f"已跳过（{type(exc).__name__}）")
        return segments


def transcribe_and_extract(meeting: Meeting) -> tuple[str, list[SegmentPayload], list[DecisionPayload], str]:
    """执行转写与抽取，返回 ``(摘要, 片段, 决策, 抽取方式)``。

    抽取统一经**模型网关**：先按会前标签与正文规则判定敏感度，再由网关
    完成端云路由、出网脱敏、熔断降级，最终来源写入第 4 个返回值。
    """
    speech, _ = build_services()
    segments = speech.transcribe(meeting.audio_path)

    if not segments:
        return "未识别到语音内容。", [], [], "rule"

    text_blob = "\n".join(s.text for s in segments)
    decision = judge_sensitivity(
        text_blob,
        declared_level=getattr(meeting, "sensitivity_level", None),
    )
    if decision.level != getattr(meeting, "sensitivity_level", None):
        record_audit(
            "敏感度判定",
            f"会议 #{meeting.id} 批量处理判定为 {decision.label}：{'；'.join(decision.reasons) or '综合判定'}",
            level=decision.level,
        )

    from .gateway import build_gateway
    from .db import SessionLocal
    from .services.llm import XunfeiIntelligenceService
    from .config import load_config

    cfg = load_config()
    cloud = XunfeiIntelligenceService(cfg["llm_key"]) if cfg["llm_key"] else None
    gateway = build_gateway(
        cloud_service=cloud,
        prefer_local=llm_provider_mode() == PROVIDER_LOCAL,
    )
    result = gateway.extract(
        list(segments), level=decision.level, masker=Masker(), meeting_id=meeting.id,
    )
    return result.summary, list(segments), list(result.decisions), result.source


def prepare_meeting(db: Session, meeting: Meeting) -> None:
    """为会议生成转写片段、摘要与决策（幂等：已有片段则跳过）。"""
    if meeting.segments:
        return

    summary, segments, decisions, _ = transcribe_and_extract(meeting)
    # 批量处理拿到的是完整音频 → 先做一次会议级离线重聚类，再落库（实时链路做不到这点）
    segments = _refine_speakers(meeting.audio_path, segments)
    meeting.summary = summary
    meeting.transcript = repository.render_transcript(segments)
    if segments:
        text_blob = "\n".join(s.text for s in segments)
        decision = judge_sensitivity(text_blob, declared_level=meeting.sensitivity_level)
        meeting.sensitivity_level = decision.level

    for index, item in enumerate(segments, start=1):
        db.add(TranscriptSegment(
            meeting_id=meeting.id, sequence=index,
            start_time=item.start_time, end_time=item.end_time,
            text=item.text, segment_summary=item.summary or "会议转写片段。",
            speaker=item.speaker, displayed=False, is_partial=False,
        ))
    db.flush()

    repository.upsert_decisions(db, meeting, decisions, operation="批量转写抽取")
    meeting.processing_status = "处理中"
    db.commit()


def regenerate_meeting(meeting_id: int) -> None:
    """对已完成会议重新抽取（先清空历史片段/决策，再执行一次完整处理）。"""
    from .db import SessionLocal

    with SessionLocal() as db:
        meeting = db.get(Meeting, meeting_id)
        if meeting is None:
            return
        for segment in list(meeting.segments):
            db.delete(segment)
        for decision in list(meeting.decisions):
            db.delete(decision)
        meeting.summary = ""
        meeting.transcript = ""
        meeting.processing_status = "待处理"
        db.commit()
        prepare_meeting(db, meeting)
        meeting.processing_status = "已完成"
        db.commit()
