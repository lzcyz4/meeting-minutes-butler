"""桌面端「相似决议」入口的回归测试。

对应开题报告研究内容 3 的「相似匹配」能力在界面上的落点：决策知识库页新增
「相似决议」按钮，以**任务核心**检索跨会议重复 / 延续议题并弹窗提示。

设计说明：本文件是**唯一**涉及 PySide6 的测试。为不拖累其余 200+ 个纯离线用例，
它在缺少 PySide6 或没有可用显示后端时**自动跳过**（``pytest.skip``），
因此不会让整套测试变成 GUI 依赖。运行时用 ``offscreen`` 平台，不弹窗口。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

pytest.importorskip("PySide6", reason="未安装 PySide6，跳过桌面端界面测试")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

import desktop_app as app  # noqa: E402
import meeting_core as core  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    """全局唯一的 QApplication（offscreen，不创建可见窗口）。"""
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture()
def page(qapp):
    widget = app.KnowledgePage(parent=None)
    widget.refresh()
    yield widget
    widget.deleteLater()


@pytest.fixture()
def captured(monkeypatch):
    """拦截对话框与提示框，返回被捕获的查询列表。"""
    opened: list[str] = []

    class _FakeDialog:
        def __init__(self, query, db, parent=None):
            opened.append(query)

        def exec(self):  # pragma: no cover - 不真正进入事件循环
            return 0

    monkeypatch.setattr(app, "SimilarDecisionsDialog", _FakeDialog)
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    return opened


# ---------------------------------------------------------------------------
# 入口存在性
# ---------------------------------------------------------------------------

def test_knowledge_page_exposes_similar_button(page):
    """知识库页应提供「相似决议」入口（此前 find_similar_decisions 无界面调用）。"""
    assert hasattr(page, "similar_btn")
    assert page.similar_btn.text() == "相似决议"
    assert page.similar_btn.toolTip()  # 有说明，符合「结论需人工核对」的提示要求


def test_knowledge_page_refresh_populates_rows(page):
    """页面应能从库里取到待办（回归：接线后数据通路正常）。"""
    assert page.table.rowCount() == len(page._rows)


# ---------------------------------------------------------------------------
# 查询来源的选取（曾出现「清除选中後仍用旧行」的缺陷）
# ---------------------------------------------------------------------------

def test_empty_query_does_not_open_dialog(page, captured):
    """无选中、无关键词时只提示，不应打开对话框。"""
    page.table.clearSelection()
    page.kw_edit.clear()
    page._show_similar()
    assert captured == []


def test_selected_row_takes_priority(page, captured):
    """有选中行时，用该行内容作为查询。"""
    page.table.selectRow(0)
    page._show_similar()
    assert captured[-1] == page._rows[0]["content"]


def test_cleared_selection_falls_back_to_keyword(page, captured):
    """⚠️ 回归：清除选中后必须改用关键词，不能沿用上一次选中的行。

    根因是 Qt 的 ``currentRow()`` 在清除选中后**仍返回旧行号**，
    因此判断「是否有选中」必须用 ``selectionModel().hasSelection()``。
    """
    page.table.selectRow(0)
    page._show_similar()
    assert captured[-1] == page._rows[0]["content"]

    page.table.clearSelection()
    page.kw_edit.setText("准12万元专项清洗")
    page._show_similar()
    assert captured[-1] == "准12万元专项清洗"      # 而非旧行内容
    assert captured[-1] != page._rows[0]["content"]


# ---------------------------------------------------------------------------
# 对话框行为
# ---------------------------------------------------------------------------

def test_dialog_renders_cross_meeting_matches(qapp):
    """对话框应正确渲染跨会议命中（相似度 / 决议 / 来源会议 / 状态 四列）。"""
    with core.SessionLocal() as db:
        rows = core.find_similar_decisions(db, "批准12万元专项清洗预算。", limit=20)
    dialog = app.SimilarDecisionsDialog("批准12万元专项清洗预算。", core.SessionLocal, None)
    assert dialog.table.columnCount() == 4
    assert dialog.table.rowCount() == len(rows)


def test_dialog_default_threshold_is_half(qapp):
    dialog = app.SimilarDecisionsDialog("任意查询", core.SessionLocal, None)
    assert dialog.threshold_spin.value() == 0.50


def test_dialog_threshold_adjustment_changes_results(qapp):
    """调高阈值应减少（或持平）命中数——验证阈值控件真的生效。"""
    dialog = app.SimilarDecisionsDialog("批准12万元专项清洗预算。", core.SessionLocal, None)
    loose = dialog.table.rowCount()
    dialog.threshold_spin.setValue(0.95)
    assert dialog.table.rowCount() <= loose


def test_dialog_empty_state_shows_guidance(qapp):
    """无命中时应给出可操作提示，而不是空白表格。"""
    dialog = app.SimilarDecisionsDialog("完全不相关的宇宙飞船维修流程", core.SessionLocal, None)
    assert dialog.table.rowCount() == 0
    assert dialog._empty_label.text()          # 有提示文案
    assert "下调阈值" in dialog._empty_label.text()


def test_dialog_without_db_does_not_crash(qapp):
    """未传 session 工厂时不应抛异常（防御性：仅不填充结果）。"""
    dialog = app.SimilarDecisionsDialog("任意查询", None, None)
    assert dialog.table.rowCount() == 0
