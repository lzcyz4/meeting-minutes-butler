"""应用层 — 演示数据写入（离线可跑通全链路）。

在演示模式下向空库写入一场示例高管会议，包含转写片段、决策、待办与审计日志，
使用户无需任何密钥即可体验「看板 / 详情 / 溯源 / 导出」完整功能。
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from .domain import (
    ActionItem,
    ActionLog,
    Decision,
    DecisionLog,
    Meeting,
    TranscriptSegment,
)
from .services.demo import DEMO_SEGMENTS, DemoIntelligenceService


def seed_demo_meeting(db: Session) -> Meeting:
    """写入一场完整的演示会议，返回该会议对象。"""
    intelligence = DemoIntelligenceService()
    segments = list(DEMO_SEGMENTS)
    summary, decisions = intelligence.analyze(segments)

    meeting = Meeting(
        title="高管项目例会：供应链协同平台上线决策",
        processing_status="已完成",
        source_type="file",
        summary=summary,
    )
    meeting.transcript = "\n".join(
        f"[{s.start_time}-{s.end_time}] {s.speaker} {s.text}" for s in segments
    )
    db.add(meeting)
    db.flush()

    segment_rows: dict[str, TranscriptSegment] = {}
    for index, item in enumerate(segments, start=1):
        row = TranscriptSegment(
            meeting_id=meeting.id, sequence=index,
            start_time=item.start_time, end_time=item.end_time,
            text=item.text, segment_summary=item.summary,
            speaker=item.speaker, displayed=True, is_partial=False,
        )
        db.add(row)
        segment_rows[item.start_time] = row
    db.flush()

    for item in decisions:
        source_segment = segment_rows.get(item.source_start_time)
        decision = Decision(
            meeting_id=meeting.id,
            source_segment_id=source_segment.id if source_segment else None,
            content=item.content,
            source_text=item.source_text,
            confirmed=True,
            extractor=item.extractor,
            confidence=item.confidence,
            speaker=item.speaker,
        )
        db.add(decision)
        db.flush()
        db.add(DecisionLog(
            decision_id=decision.id, operation="系统初始化",
            detail="演示会议决策已预确认，并已关联来源转写片段。",
        ))
        action = ActionItem(
            decision_id=decision.id, content=item.task, owner=item.owner,
            deadline=item.deadline, status="进行中",
        )
        db.add(action)
        db.flush()
        db.add(ActionLog(
            action_id=action.id, operation="系统初始化",
            detail="系统根据演示会议生成待办，等待人工跟踪。",
        ))

    db.commit()
    return meeting
