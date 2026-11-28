"""领域模型与数据契约（纯数据层，不依赖数据库与界面）。

定义四层数据模型的 ORM 映射：``Meeting → TranscriptSegment → Decision → ActionItem``，
并附审计日志表。任一待办均可沿 ``ActionItem.decision_id → Decision.meeting_id``
回溯到来源会议，再经 ``Decision.source_segment_id`` 定位到原始转写片段与说话人，
满足开题报告「结论可溯源」的审计要求。

同时定义跨层传输的不可变数据契约 ``SegmentPayload`` / ``DecisionPayload``，
供服务层与管线层解耦使用。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Meeting(Base):
    """会议：一次实时转写或批量处理的完整会话单元。"""

    __tablename__ = "meetings"
    # 首页会议列表按创建时间倒序；SQLite 可反向扫描升序索引，无需 DESC 索引
    __table_args__ = (Index("ix_meetings_created_at", "created_at"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(120))
    audio_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    processing_status: Mapped[str] = mapped_column(String(30), default="待处理")
    transcript: Mapped[str] = mapped_column(Text, default="")
    summary: Mapped[str] = mapped_column(Text, default="")
    error_message: Mapped[str] = mapped_column(Text, default="")
    source_type: Mapped[str] = mapped_column(String(20), default="file")  # file | mic | internal
    # 数据敏感度分级（L1 公开 / L2 内部 / L3 敏感 / L4 机密）；默认内部级
    sensitivity_level: Mapped[str] = mapped_column(String(4), default="L2")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    segments: Mapped[list["TranscriptSegment"]] = relationship(
        back_populates="meeting", cascade="all, delete-orphan"
    )
    decisions: Mapped[list["Decision"]] = relationship(
        back_populates="meeting", cascade="all, delete-orphan"
    )


class TranscriptSegment(Base):
    """转写片段：承载「说话人—时间—文本」三元组，是抽取的最小输入单元。

    ``is_partial=True`` 表示流式识别中的中间结果（尾部带光标符），不进入抽取；
    仅 ``is_partial=False`` 的已锁定片段（final）触发增量抽取。
    """

    __tablename__ = "transcript_segments"
    # 「按会议取片段并按序排列」是实时页/详情页的主查询：复合索引同时覆盖
    # WHERE meeting_id 与 ORDER BY sequence，避免每次全表扫 + 临时排序
    __table_args__ = (Index("ix_segments_meeting_seq", "meeting_id", "sequence"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id"))
    sequence: Mapped[int] = mapped_column(Integer)
    start_time: Mapped[str] = mapped_column(String(20))
    end_time: Mapped[str] = mapped_column(String(20))
    text: Mapped[str] = mapped_column(Text)
    segment_summary: Mapped[str] = mapped_column(Text)
    speaker: Mapped[str] = mapped_column(String(60), default="SPK-0")
    displayed: Mapped[bool] = mapped_column(Boolean, default=False)
    is_partial: Mapped[bool] = mapped_column(Boolean, default=False)

    meeting: Mapped["Meeting"] = relationship(back_populates="segments")
    decisions: Mapped[list["Decision"]] = relationship(back_populates="source_segment")


class Decision(Base):
    """决策：从已锁定片段中抽取的结构化决议，默认进入待确认队列。"""

    __tablename__ = "decisions"
    # 决策几乎总是「按会议」取（详情页/看板/日志联表扫描的驱动表）
    __table_args__ = (Index("ix_decisions_meeting", "meeting_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id"))
    source_segment_id: Mapped[int | None] = mapped_column(
        ForeignKey("transcript_segments.id"), nullable=True
    )
    content: Mapped[str] = mapped_column(Text)
    source_text: Mapped[str] = mapped_column(Text)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    extractor: Mapped[str] = mapped_column(String(30), default="llm")  # llm | rule | manual
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    speaker: Mapped[str] = mapped_column(String(60), default="SPK-0")
    # 生成来源标注：local | cloud | rule | demo —— 混合架构下降级产出必须可辨识
    generator_source: Mapped[str] = mapped_column(String(20), default="cloud")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    meeting: Mapped["Meeting"] = relationship(back_populates="decisions")
    source_segment: Mapped["TranscriptSegment | None"] = relationship(back_populates="decisions")
    actions: Mapped[list["ActionItem"]] = relationship(
        back_populates="decision", cascade="all, delete-orphan"
    )
    logs: Mapped[list["DecisionLog"]] = relationship(
        back_populates="decision", cascade="all, delete-orphan"
    )


class ActionItem(Base):
    """待办：决策拆解出的可执行任务，承载「任务—负责人—截止时间」三要素。"""

    __tablename__ = "action_items"
    # 待办永远经 decision_id 关联决策（列表、去重、日志联表都走这条边）
    __table_args__ = (Index("ix_actions_decision", "decision_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    decision_id: Mapped[int | None] = mapped_column(ForeignKey("decisions.id"), nullable=True)
    content: Mapped[str] = mapped_column(Text)
    owner: Mapped[str] = mapped_column(String(60), default="未指定")
    deadline: Mapped[date | None] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="待确认")
    category: Mapped[str] = mapped_column(String(30), default="执行")
    priority: Mapped[str] = mapped_column(String(10), default="中")
    risk_level: Mapped[str] = mapped_column(String(10), default="低")
    department: Mapped[str] = mapped_column(String(60), default="未指定")
    impact_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    progress: Mapped[int] = mapped_column(Integer, default=0)
    next_report_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)

    decision: Mapped["Decision | None"] = relationship(back_populates="actions")
    logs: Mapped[list["ActionLog"]] = relationship(
        back_populates="action", cascade="all, delete-orphan"
    )


class ActionLog(Base):
    """待办操作审计日志。"""

    __tablename__ = "action_logs"
    # 日志按所属待办取并按时间倒序（详情页「操作历史」）
    __table_args__ = (Index("ix_action_logs_action", "action_id", "created_at"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    action_id: Mapped[int] = mapped_column(ForeignKey("action_items.id"))
    operation: Mapped[str] = mapped_column(String(60))
    detail: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    action: Mapped["ActionItem"] = relationship(back_populates="logs")


class DecisionLog(Base):
    """决策操作审计日志。"""

    __tablename__ = "decision_logs"
    # 同上：按决策取日志 + 时间倒序
    __table_args__ = (Index("ix_decision_logs_decision", "decision_id", "created_at"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    decision_id: Mapped[int] = mapped_column(ForeignKey("decisions.id"))
    operation: Mapped[str] = mapped_column(String(60))
    detail: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    decision: Mapped["Decision"] = relationship(back_populates="logs")


# ---------------------------------------------------------------------------
# 跨层数据契约（不可变）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SegmentPayload:
    """一条转写片段：说话人 + 起止时间 + 文本 + 片段摘要。"""

    start_time: str
    end_time: str
    text: str
    summary: str = ""
    speaker: str = "SPK-0"

    @property
    def is_partial(self) -> bool:
        """未锁定片段（流式识别中）：无结束时间或尾部带光标符。"""
        return (not self.end_time) or self.text.rstrip().endswith("▍")

    @property
    def is_final(self) -> bool:
        return not self.is_partial


@dataclass(frozen=True)
class DecisionPayload:
    """一次抽取结果：决策结论 + 原文依据 + 「任务—负责人—截止时间」三要素。"""

    content: str
    source_text: str
    task: str
    owner: str
    deadline: date | None
    extractor: str = "llm"
    confidence: float = 0.0
    speaker: str = "SPK-0"
    source_start_time: str = ""
    elements: dict[str, str] = field(default_factory=dict)
