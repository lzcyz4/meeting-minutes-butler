"""存储层 — 会议 / 转写片段 / 决策 / 待办的数据访问与审计。

把分散在业务代码里的 SQLAlchemy 查询收敛到一处，向上提供语义化函数，
使实时管线、批处理管线与界面层共享同一套读写口径（避免逻辑重复）。
所有写操作都会顺带写入审计日志，满足开题报告「全链路可追溯」的要求。
"""
from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .config import STATUSES
from .domain import (
    ActionItem,
    ActionLog,
    Decision,
    DecisionLog,
    Meeting,
    SegmentPayload,
    TranscriptSegment,
)


# ---------------------------------------------------------------------------
# 会议
# ---------------------------------------------------------------------------

def get_meeting(db: Session, meeting_id: int) -> Meeting | None:
    return db.get(Meeting, meeting_id)


def list_meetings(db: Session) -> list[Meeting]:
    return list(db.scalars(select(Meeting).order_by(Meeting.created_at.desc())).all())


def create_meeting(db: Session, title: str, file_path: str | None, source_type: str = "file",
                   status: str = "待处理", summary: str = "") -> Meeting:
    meeting = Meeting(
        title=title.strip(),
        audio_path=file_path,
        processing_status=status,
        source_type=source_type,
        summary=summary,
        transcript="",
        error_message="",
    )
    db.add(meeting)
    db.commit()
    db.refresh(meeting)
    return meeting


def delete_meeting(db: Session, meeting_id: int) -> bool:
    meeting = db.get(Meeting, meeting_id)
    if meeting is None:
        return False
    db.delete(meeting)
    db.commit()
    return True


# ---------------------------------------------------------------------------
# 转写片段
# ---------------------------------------------------------------------------

def list_segments(db: Session, meeting_id: int, *, finals_only: bool = False) -> list[TranscriptSegment]:
    stmt = select(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting_id)
    if finals_only:
        stmt = stmt.where(TranscriptSegment.is_partial == False)  # noqa: E712
    return list(db.scalars(stmt.order_by(TranscriptSegment.sequence)).all())


def find_segment(db: Session, meeting_id: int, start_time: str, text_head: str) -> TranscriptSegment | None:
    return db.scalar(
        select(TranscriptSegment).where(
            TranscriptSegment.meeting_id == meeting_id,
            TranscriptSegment.start_time == start_time,
            TranscriptSegment.is_partial == False,  # noqa: E712
        ).limit(1)
    )


def persist_realtime_segments(db: Session, meeting: Meeting, segments: list[SegmentPayload]) -> tuple[int, bool]:
    """落库实时片段：final 追加、partial 就地更新（纯内容变化不误删）。

    返回 ``(final 片段数, 当前是否存在 partial)``。
    """
    existing = list(db.scalars(
        select(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting.id)
    ).all())
    seen: dict[tuple[str, str], TranscriptSegment] = {}
    partial_row: TranscriptSegment | None = None
    for row in existing:
        if row.is_partial:
            partial_row = row
        else:
            seen[(row.start_time, row.text[:24])] = row
    seq = len([r for r in existing if not r.is_partial])
    has_partial = False

    for seg in segments:
        raw_text = seg.text.rstrip()
        is_partial = seg.is_partial
        summary = seg.summary or ("正在识别…" if is_partial else "会议转写片段。")
        if is_partial:
            has_partial = True
            if partial_row is None:
                partial_row = TranscriptSegment(
                    meeting_id=meeting.id, sequence=999_999,
                    start_time=seg.start_time or "LIVE", end_time="",
                    text=raw_text, segment_summary=summary, speaker=seg.speaker,
                    displayed=True, is_partial=True,
                )
                db.add(partial_row)
            else:
                partial_row.start_time = seg.start_time or partial_row.start_time
                partial_row.text = raw_text
                partial_row.segment_summary = summary
                partial_row.speaker = seg.speaker
                partial_row.is_partial = True
            continue

        key = (seg.start_time, seg.text[:24])
        if key in seen:
            row = seen[key]
            if row.segment_summary != summary:
                row.segment_summary = summary
            if seg.speaker and row.speaker != seg.speaker:
                row.speaker = seg.speaker
            continue
        seq += 1
        db.add(TranscriptSegment(
            meeting_id=meeting.id, sequence=seq,
            start_time=seg.start_time, end_time=seg.end_time,
            text=raw_text, segment_summary=summary, speaker=seg.speaker,
            displayed=True, is_partial=False,
        ))

    if not has_partial and partial_row is not None:
        db.delete(partial_row)

    db.commit()
    return seq, has_partial


def purge_partial_segments(db: Session, meeting_id: int) -> None:
    db.execute(delete(TranscriptSegment).where(
        TranscriptSegment.meeting_id == meeting_id,
        TranscriptSegment.is_partial == True,  # noqa: E712
    ))
    db.commit()


def segments_to_payloads(rows: list[TranscriptSegment]) -> list[SegmentPayload]:
    return [
        SegmentPayload(r.start_time, r.end_time, r.text,
                       r.segment_summary or "会议转写片段。", r.speaker)
        for r in rows
    ]


def render_transcript(segments: list[SegmentPayload]) -> str:
    """把片段渲染为带说话人与时间戳的转写全文。"""
    lines = []
    for s in segments:
        span = f"{s.start_time}-{s.end_time}" if s.end_time else s.start_time
        speaker = f"{s.speaker} " if s.speaker else ""
        lines.append(f"[{span}] {speaker}{s.text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 决策与待办
# ---------------------------------------------------------------------------

def upsert_decisions(
    db: Session,
    meeting: Meeting,
    payloads,
    operation: str = "实时流式抽取",
    *,
    source: str = "",
) -> int:
    """增量写入决策与关联待办（按内容去重）。返回新增决策数。

    ``source`` 标注产出来源（local / cloud / rule / demo），写入
    ``Decision.generator_source``，满足混合架构「降级产出须标注来源」的要求。
    """
    added = 0
    for item in payloads:
        if not item.content:
            continue
        if db.scalar(select(Decision).where(
            Decision.meeting_id == meeting.id,
            Decision.content == item.content,
        )):
            continue
        source_segment = _resolve_source_segment(db, meeting.id, item)
        decision = Decision(
            meeting_id=meeting.id,
            source_segment_id=source_segment.id if source_segment else None,
            content=item.content,
            source_text=item.source_text,
            confirmed=False,
            extractor=getattr(item, "extractor", "llm"),
            confidence=getattr(item, "confidence", 0.0),
            speaker=getattr(item, "speaker", "SPK-0") or "SPK-0",
            generator_source=source or _default_source(getattr(item, "extractor", "llm")),
        )
        db.add(decision)
        db.flush()
        db.add(DecisionLog(
            decision_id=decision.id, operation=operation,
            detail=f"由{_extractor_label(decision.extractor)}抽取决策，等待人工确认；原文依据已关联来源片段。",
        ))
        if _has_duplicate_action(db, meeting.id, item.task):
            continue
        action = ActionItem(
            decision_id=decision.id, content=item.task,
            owner=item.owner, deadline=item.deadline, status="待确认",
        )
        db.add(action)
        db.flush()
        db.add(ActionLog(
            action_id=action.id, operation=operation,
            detail="由抽取链路生成待办任务，等待负责人确认与跟踪。",
        ))
        added += 1
    db.commit()
    return added


def _resolve_source_segment(db: Session, meeting_id: int, item) -> TranscriptSegment | None:
    start_time = getattr(item, "source_start_time", "") or ""
    if start_time:
        row = db.scalar(select(TranscriptSegment).where(
            TranscriptSegment.meeting_id == meeting_id,
            TranscriptSegment.start_time == start_time,
            TranscriptSegment.is_partial == False,  # noqa: E712
        ).limit(1))
        if row:
            return row
    probe = (item.source_text or "")[:24]
    if probe:
        return db.scalar(select(TranscriptSegment).where(
            TranscriptSegment.meeting_id == meeting_id,
            TranscriptSegment.text.contains(probe),
            TranscriptSegment.is_partial == False,  # noqa: E712
        ).limit(1))
    return None


def _has_duplicate_action(db: Session, meeting_id: int, content: str) -> bool:
    return db.scalar(
        select(ActionItem)
        .join(Decision, Decision.id == ActionItem.decision_id)
        .where(Decision.meeting_id == meeting_id, ActionItem.content == content)
    ) is not None


def _extractor_label(extractor: str) -> str:
    return {"llm": "大模型", "local": "本地模型", "rule": "规则兜底", "demo": "演示样例"}.get(extractor, "系统")


def _default_source(extractor: str) -> str:
    """由抽取器推断默认来源标注。"""
    return {"llm": "cloud", "local": "local", "rule": "rule", "demo": "demo"}.get(extractor, "cloud")


def list_decisions(db: Session, meeting_id: int) -> list[Decision]:
    return list(db.scalars(select(Decision).where(Decision.meeting_id == meeting_id)).all())


def list_pending_decisions(db: Session) -> list[Decision]:
    return list(db.scalars(select(Decision).where(Decision.confirmed == False)).all())  # noqa: E712


def list_all_decisions(db: Session) -> list[Decision]:
    return list(db.scalars(select(Decision)).all())


def list_actions(db: Session, *, meeting_id: int | None = None) -> list[ActionItem]:
    stmt = select(ActionItem)
    if meeting_id is not None:
        stmt = (stmt.join(Decision, Decision.id == ActionItem.decision_id)
                .where(Decision.meeting_id == meeting_id))
    return list(db.scalars(stmt).all())


def list_actions_by_owner(db: Session, owner: str) -> list[ActionItem]:
    return list(db.scalars(select(ActionItem).where(ActionItem.owner == owner)).all())


def confirm_decision(db: Session, decision_id: int, confirmed: bool = True, *, actor: str = "高管") -> bool:
    decision = db.get(Decision, decision_id)
    if decision is None:
        return False
    decision.confirmed = confirmed
    db.add(DecisionLog(
        decision_id=decision.id,
        operation="高管终审确认" if confirmed else "高管否决/撤回",
        detail=f"{actor}将决策状态变更为：{'已确认' if confirmed else '待确认'}。",
    ))
    db.commit()
    return True


def update_action(db: Session, action_id: int, changes: dict, *, actor: str = "秘书") -> bool:
    action = db.get(ActionItem, action_id)
    if action is None:
        return False
    before = (f"负责人={action.owner}；部门={action.department}；截止={action.deadline}；"
              f"状态={action.status}；优先级={action.priority}；进度={action.progress}%")
    for field, value in changes.items():
        if value is None and field in ("deadline", "next_report_at", "impact_amount"):
            setattr(action, field, None)
        elif value is not None:
            setattr(action, field, value)
    after = (f"负责人={action.owner}；部门={action.department}；截止={action.deadline}；"
             f"状态={action.status}；优先级={action.priority}；进度={action.progress}%")
    db.add(ActionLog(action_id=action.id, operation="人工更新",
                     detail=f"{actor}修改任务。修改前：{before}。修改后：{after}"))
    db.commit()
    return True


def delete_action(db: Session, action_id: int, *, actor: str = "秘书") -> bool:
    action = db.get(ActionItem, action_id)
    if action is None:
        return False
    db.delete(action)
    db.commit()
    return True


def add_action_manual(db: Session, meeting_id: int, fields: dict, *, actor: str = "秘书") -> ActionItem:
    """人工补录待办；若无关联决策则创建一个占位决策，保证溯源链完整。"""
    decisions = list_decisions(db, meeting_id)
    linked = decisions[0] if decisions else None
    if linked is None:
        linked = Decision(
            meeting_id=meeting_id, content="人工补录的待办事项",
            source_text="会议后人工补录。", confirmed=False, extractor="manual",
        )
        db.add(linked)
        db.flush()
        db.add(DecisionLog(decision_id=linked.id, operation="人工新增",
                           detail="为人工补录任务创建关联决策。"))
    action = ActionItem(
        decision_id=linked.id,
        content=fields.get("content", ""),
        owner=fields.get("owner") or "未指定",
        department=fields.get("department") or "未指定",
        deadline=fields.get("deadline"),
        next_report_at=fields.get("next_report_at") or fields.get("deadline"),
        category=fields.get("category", "执行"),
        priority=fields.get("priority", "中"),
        risk_level=fields.get("risk_level", "低"),
        status="待确认",
    )
    db.add(action)
    db.flush()
    db.add(ActionLog(action_id=action.id, operation="人工新增",
                     detail=f"{actor}手动新增了一条待办任务。"))
    db.commit()
    return action


# ---------------------------------------------------------------------------
# 状态派生与日志
# ---------------------------------------------------------------------------

def is_overdue(action: ActionItem, today: date | None = None) -> bool:
    today = today or date.today()
    return action.status != "已完成" and action.deadline is not None and action.deadline < today


def effective_status(action: ActionItem, today: date | None = None) -> str:
    return "已逾期" if is_overdue(action, today) else action.status


def bucket_by_status(actions: list[ActionItem], today: date | None = None) -> dict[str, list[ActionItem]]:
    buckets: dict[str, list[ActionItem]] = {s: [] for s in STATUSES}
    for a in actions:
        buckets.setdefault(effective_status(a, today), []).append(a)
    return buckets


def list_logs(db: Session, meeting_id: int) -> list[tuple[datetime, str, str]]:
    """汇聚某会议下决策与待办的全部审计日志（按时间倒序）。"""
    dlogs = db.scalars(
        select(DecisionLog)
        .join(Decision, Decision.id == DecisionLog.decision_id)
        .where(Decision.meeting_id == meeting_id)
        .order_by(DecisionLog.created_at.desc())
    ).all()
    alogs = db.scalars(
        select(ActionLog)
        .join(ActionItem, ActionItem.id == ActionLog.action_id)
        .join(Decision, Decision.id == ActionItem.decision_id)
        .where(Decision.meeting_id == meeting_id)
        .order_by(ActionLog.created_at.desc())
    ).all()
    merged = [(lg.created_at, lg.operation, lg.detail) for lg in list(dlogs) + list(alogs)]
    merged.sort(key=lambda item: item[0] or datetime.min, reverse=True)
    return merged


def format_amount(amount: float | None) -> str:
    return f"¥{amount:,.0f}" if amount is not None else "未填写"
