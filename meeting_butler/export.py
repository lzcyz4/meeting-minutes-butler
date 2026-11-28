"""应用层 — Word 会议纪要导出。

按「摘要 → 决策结论 → 待办跟踪 → 转写全文」四段式生成横向排版的
会议纪要与决策跟踪表，可直接交给企业归档使用。
"""
from __future__ import annotations

from datetime import datetime

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from .config import DATA_DIR
from .domain import ActionItem, Decision, Meeting
from .repository import effective_status
from .tracking import build_review_report

EXTRACTOR_LABEL = {"llm": "大模型抽取", "rule": "规则兜底", "demo": "演示样例", "manual": "人工补录"}


def build_docx(
    meeting: Meeting,
    decisions: list[Decision],
    actions: list[ActionItem],
    *,
    include_review: bool = True,
) -> bytes:
    """生成会议纪要 DOCX 字节流。"""
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("会议纪要与决策跟踪表")
    run.bold, run.font.size = True, Pt(18)

    doc.add_paragraph(f"会议名称：{meeting.title}")
    doc.add_paragraph(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    doc.add_paragraph(f"抽取来源：{EXTRACTOR_LABEL.get('llm')} + 规则兜底（三级降级解析保障）")

    doc.add_heading("一、会议摘要", level=1)
    doc.add_paragraph(meeting.summary or "会议尚未完成处理。")

    doc.add_heading("二、决策结论与原文依据", level=1)
    if not decisions:
        doc.add_paragraph("本次会议未抽取到明确决策。")
    for index, decision in enumerate(decisions, start=1):
        doc.add_paragraph(f"{index}. {decision.content}")
        speaker = f"｜说话人：{decision.speaker}" if decision.speaker else ""
        doc.add_paragraph(
            f"原文依据：{decision.source_text}"
            f"（抽取方式：{EXTRACTOR_LABEL.get(decision.extractor, decision.extractor)}"
            f"{speaker}｜状态：{'已确认' if decision.confirmed else '待高管确认'}）"
        )

    doc.add_heading("三、待办事项跟踪", level=1)
    table = doc.add_table(rows=1, cols=8)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = ["任务", "负责人/部门", "类型", "优先级/风险", "进度", "截止日期", "下次汇报", "状态"]
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text
    for action in actions:
        cells = table.add_row().cells
        cells[0].text = action.content
        cells[1].text = f"{action.owner}\n{action.department}"
        cells[2].text = action.category
        cells[3].text = f"{action.priority}/{action.risk_level}"
        cells[4].text = f"{action.progress}%"
        cells[5].text = action.deadline.isoformat() if action.deadline else "未指定"
        cells[6].text = action.next_report_at.isoformat() if action.next_report_at else "未指定"
        cells[7].text = effective_status(action)

    if include_review:
        report = build_review_report_for(meeting.id)
        doc.add_heading("四、上次会议进度回顾", level=1)
        doc.add_paragraph(report)

    doc.add_heading("五、会议转写全文", level=1)
    doc.add_paragraph(meeting.transcript or "暂无转写内容。")

    return _doc_bytes(doc)


def build_review_report_for(meeting_id: int) -> str:
    """跨会议回顾文本（独立函数便于在导出与界面复用）。"""
    from .db import SessionLocal

    with SessionLocal() as db:
        return build_review_report(db, meeting_id).text


def save_docx(meeting: Meeting, decisions: list[Decision], actions: list[ActionItem]) -> bytes:
    """生成并落盘到 ``data/meeting_{id}_minutes.docx``，返回字节内容。"""
    data = build_docx(meeting, decisions, actions)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / f"meeting_{meeting.id}_minutes.docx").write_bytes(data)
    return data


def _doc_bytes(doc: Document) -> bytes:
    import io

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
