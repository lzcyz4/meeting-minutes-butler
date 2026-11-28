"""UI 冒烟测试（离屏）：主窗口/页面切换、详情页表格、实时页「有变化才刷」、淡入跳过重页面。"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel, QTableWidget, QWidget  # noqa: E402

import desktop_app  # noqa: E402


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    yield instance


def test_main_window_builds_and_switches(app):
    window = desktop_app.MainWindow()
    try:
        assert len(window.pages) == 6
        for index in range(len(window.pages)):
            window._switch(index)  # 不应抛异常
        assert window.pages[3].body_widget is not None
    finally:
        window.close()


def test_detail_page_uses_tables(app):
    window = desktop_app.MainWindow()
    try:
        window._switch(3)
        tables = window.pages[3].body_widget.findChildren(QTableWidget)
        for table in tables:
            # 决策表 3 列 / 待办表 7 列；不应再出现按卡片堆控件的老实现
            assert table.columnCount() in (3, 7)
    finally:
        window.close()


def test_realtime_tick_skips_unchanged_updates(app):
    page = desktop_app.RealtimePage(None)
    try:
        page.live_meeting_id = 999_999  # 不存在的会议：每 tick 数据都不变
        page._tick()  # 首次建立签名
        calls: list[tuple] = []
        original = desktop_app.update_readonly_text
        desktop_app.update_readonly_text = lambda *args, **kwargs: calls.append(args)
        try:
            page._tick()
            page._tick()
        finally:
            desktop_app.update_readonly_text = original
        assert calls == [], "数据未变化时不应重复刷新文本框"
    finally:
        page.close()


def test_realtime_tick_updates_when_data_changes(app):
    class FakeLive:
        def __init__(self):
            self.segments = []
            self.stopped = False

        def snapshot(self):
            return list(self.segments), self.stopped

    page = desktop_app.RealtimePage(None)
    page.live_meeting_id = 999_999
    fake = FakeLive()
    original_live = desktop_app.core._RT_LIVE
    original_update = desktop_app.update_readonly_text
    calls: list[tuple] = []
    desktop_app.core._RT_LIVE = fake
    desktop_app.update_readonly_text = lambda *args, **kwargs: calls.append(args)
    try:
        page._tick()  # 首次：转写 + 决策各刷一次
        first = len(calls)
        assert first >= 2
        page._tick()  # 数据未变：不应再刷
        assert len(calls) == first
        fake.segments.append({
            "start": "00:01", "end": "00:02", "text": "测试新句子",
            "is_partial": False, "speaker": "SPK-1",
        })
        page._tick()  # 数据变化：转写应刷新
        assert len(calls) > first
    finally:
        desktop_app.core._RT_LIVE = original_live
        desktop_app.update_readonly_text = original_update
        page.close()


def test_local_availability_reports_configured_engine(app):
    from meeting_butler.config import local_asr_engine
    from meeting_butler.services.local import local_availability, refresh_local_availability

    refresh_local_availability()
    _ok, message = local_availability()["asr"]
    if local_asr_engine() == "funasr":
        assert "FunASR" in message
    else:
        assert "Whisper" in message or "whisper" in message


def test_settings_dialog_engine_label_matches_config(app):
    dialog = desktop_app.SettingsDialog(None)
    try:
        index = dialog.asr_mode.findData("local")
        assert index >= 0
        assert dialog.asr_mode.itemText(index) == f"local — 本地 {desktop_app.local_asr_engine_label()}"
    finally:
        dialog.close()


def test_fade_in_skips_heavy_page(app):
    light = QWidget()
    for _ in range(3):
        QLabel(light)
    desktop_app.fade_in(light)
    assert light.graphicsEffect() is not None

    heavy = QWidget()
    for _ in range(450):
        QLabel(heavy)
    desktop_app.fade_in(heavy)
    assert heavy.graphicsEffect() is None


def test_brand_assets_load(app):
    """应用图标与 6 个导航矢量图标都必须能加载（缺文件会静默变空图标）。"""
    icon = desktop_app.app_icon()
    assert not icon.isNull(), "应用图标未加载"
    assert icon.pixmap(64, 64).width() == 64
    for name in ("realtime", "meetings", "process", "detail", "dashboard", "knowledge"):
        assert not desktop_app.asset_icon(name).isNull(), f"导航图标缺失：{name}"


def test_window_and_login_use_brand_icon(app):
    """窗口/登录框都要带图标（任务栏与 Alt-Tab 才不会显示 python 默认图标）。"""
    desktop_app.apply_app_identity(app)  # 不应抛异常
    window = desktop_app.MainWindow()
    try:
        assert not window.windowIcon().isNull()
    finally:
        window.close()
    dialog = desktop_app.LoginDialog()
    try:
        assert not dialog.windowIcon().isNull()
    finally:
        dialog.close()

