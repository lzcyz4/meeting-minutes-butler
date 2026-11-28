"""会议纪要管家 — 独立桌面图形界面应用（PySide6）。

将原有基于浏览器/Streamlit 的交互整体迁移为本地窗口应用，完整保留全部业务逻辑
（讯飞长语音/实时语音转写、星火大模型纪要与决策抽取、实时内存缓冲区、决策/任务追踪、
Word 导出、角色权限等）。交互方式由网页访问替换为菜单、按钮、表单与数据展示区域。

运行：``python desktop_app.py``
"""

from __future__ import annotations

import os
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from PySide6.QtCharts import (
    QBarSeries,
    QBarSet,
    QCategoryAxis,
    QChart,
    QChartView,
    QLineSeries,
    QValueAxis,
)
from PySide6.QtCore import QDate, QEvent, QMargins, Qt, QThread, QTimer, QPropertyAnimation, QSize, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGraphicsOpacityEffect,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import meeting_core as core
from sqlalchemy import func


# ---------------------------------------------------------------------------
# 设计系统（Design Tokens）
# ---------------------------------------------------------------------------

# 配色（协调、舒适的企业级蓝灰体系）
COLOR = {
    "bg": "#f1f5f9",          # 内容区背景
    "surface": "#ffffff",     # 卡片/表面
    "border": "#e2e8f0",      # 描边
    "ink": "#0f172a",         # 主文字
    "muted": "#64748b",       # 次级文字
    "brand": "#2563eb",       # 品牌蓝（主操作）
    "brand_d": "#1d4ed8",     # 品牌蓝-悬停
    "brand_p": "#1e40af",     # 品牌蓝-按下
    "danger": "#dc2626",      # 危险红
    "danger_d": "#b91c1c",
    "success": "#16a34a",
    "warning": "#d97706",
    "sidebar": "#0f172a",     # 侧边栏
    "sidebar_2": "#1e293b",   # 侧边栏悬停/选中底
    "sidebar_text": "#cbd5e1",
}

STYLESHEET = """
/* ===================== 基础 ===================== */
QMainWindow, QWidget {
    background-color: #f1f5f9;
    color: #0f172a;
    font-family: "Microsoft YaHei UI", "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 14px;
}
/* 上面的容器背景会被所有 QWidget 子类继承；标签必须显式透明，
   否则卡片里每行文字都会拖一条 #f1f5f9 的灰条（白卡片上非常明显）。 */
QLabel, QCheckBox, QRadioButton { background: transparent; }
QLabel#HeaderTitle { font-size: 21px; font-weight: 700; color: #0f172a; }
QLabel#PageSubtitle { font-size: 13px; color: #64748b; line-height: 1.5; }
QLabel#Hint { color: #64748b; font-size: 12px; }
QLabel#Brand { font-size: 18px; font-weight: 800; color: #ffffff; }
QLabel#BrandSub { font-size: 11px; color: #94a3b8; }
QLabel#UserChip { font-size: 12px; color: #cbd5e1; }
QLabel#UserMeta { font-size: 12px; color: #e2e8f0; font-weight: 600; }
QLabel#UserRole { font-size: 11px; color: #94a3b8; }
QLabel#Version { font-size: 11px; color: #475569; }
QLabel#MetricTitle { font-size: 11px; color: #64748b; font-weight: 600; }
QLabel#MetricValue { font-size: 21px; font-weight: 800; color: #0f172a; }
QLabel#RowText { font-size: 13px; color: #0f172a; }
QLabel#NavCaption { color: #64748b; font-size: 11px; font-weight: 700; letter-spacing: 2px;
    padding: 2px 22px 6px 22px; }
QLabel#Avatar { background: #2563eb; color: #ffffff; border-radius: 16px;
    font-size: 14px; font-weight: 800; }

/* ===================== 菜单栏（与侧边栏同色，避免顶部一条突兀的灰条） ===================== */
QMenuBar { background: #0f172a; color: #cbd5e1; padding: 4px 8px; border-bottom: 1px solid #1e293b; }
QMenuBar::item { background: transparent; padding: 6px 12px; border-radius: 6px; }
QMenuBar::item:selected { background: #1e293b; color: #ffffff; }
QMenuBar::item:pressed { background: #2563eb; color: #ffffff; }
QMenu { background: #ffffff; border: 1px solid #e2e8f0; padding: 6px; }
QMenu::item { padding: 7px 28px 7px 16px; border-radius: 6px; color: #334155; }
QMenu::item:selected { background: #eff6ff; color: #1d4ed8; }
QMenu::item:disabled { color: #94a3b8; }
QMenu::separator { height: 1px; background: #e2e8f0; margin: 6px 10px; }
QToolTip { background: #0f172a; color: #e2e8f0; border: none; padding: 6px 10px; }

/* ===================== 卡片 ===================== */
QGroupBox {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    margin-top: 16px;
    padding: 16px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    top: 8px;
    padding: 0 6px;
    background: #ffffff;
    color: #334155;
    font-weight: 700;
    font-size: 13px;
}

/* ===================== 输入控件 ===================== */
QLineEdit, QTextEdit, QComboBox, QDateEdit, QSpinBox, QDoubleSpinBox {
    border: 1.5px solid #cbd5e1;
    border-radius: 9px;
    padding: 8px 12px;
    background: #ffffff;
    color: #0f172a;
    min-height: 24px;
    selection-background-color: #bfdbfe;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QDateEdit:focus, QSpinBox:focus,
QDoubleSpinBox:focus {
    border: 1.5px solid #2563eb;
}
QLineEdit:disabled, QTextEdit:disabled, QComboBox:disabled {
    background: #f8fafc; color: #94a3b8;
}
QTextEdit { line-height: 1.5; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: top right; width: 28px; border: none; }
QComboBox QAbstractItemView {
    background: #ffffff; border: 1px solid #e2e8f0;
    selection-background-color: #eff6ff; padding: 4px;
}

/* ===================== 按钮 ===================== */
QPushButton {
    background: #ffffff; color: #334155; border: 1px solid #cbd5e1;
    border-radius: 9px; padding: 9px 16px; font-weight: 600;
}
QPushButton:hover { background: #f8fafc; border-color: #94a3b8; }
QPushButton:pressed { background: #eef2f7; }
QPushButton:disabled { background: #f1f5f9; color: #94a3b8; border-color: #e2e8f0; }
QPushButton#PrimaryBtn { background: #2563eb; color: #ffffff; border: none; }
QPushButton#PrimaryBtn:hover { background: #1d4ed8; }
QPushButton#PrimaryBtn:pressed { background: #1e40af; }
QPushButton#StopBtn { background: #dc2626; color: #ffffff; border: none; }
QPushButton#StopBtn:hover { background: #b91c1c; }
QPushButton#StopBtn:pressed { background: #991b1b; }
QPushButton#ApproveBtn { background: #059669; color: #ffffff; border: none; }
QPushButton#ApproveBtn:hover { background: #047857; }
QPushButton#ApproveBtn:pressed { background: #065f46; }
/* 卡片内的轻量操作：描边幽灵按钮，避免整屏红色实心块 */
QPushButton#GhostDanger {
    background: transparent; color: #b91c1c; border: 1px solid #fecaca;
    padding: 3px 10px; font-size: 12px; font-weight: 600; border-radius: 7px;
}
QPushButton#GhostDanger:hover { background: #fef2f2; border-color: #fca5a5; }
/* 卡片右上角的 22×22 删除按钮：padding 必须为 0，否则文字被挤没 */
QPushButton#GhostIcon {
    background: transparent; color: #94a3b8; border: 1px solid transparent;
    border-radius: 6px; padding: 0; font-size: 15px; font-weight: 700;
}
QPushButton#GhostIcon:hover { background: #fef2f2; color: #b91c1c; border-color: #fecaca; }

/* 只读状态标签（秘书视角下的决策状态） */
QLabel#MutedTag { color: #64748b; background: #f1f5f9; border: 1px solid #e2e8f0;
    border-radius: 8px; padding: 6px 12px; font-weight: 600; }
QLabel#PendingTitle { color: #b45309; font-weight: 700; font-size: 13px; }
QLabel#ApprovedTitle { color: #047857; font-weight: 700; font-size: 13px; }

/* ===================== 列表（会议历史） ===================== */
QListWidget { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; outline: 0; padding: 8px; }
QListWidget::item { padding: 0; border: none; }

/* 会议历史行卡片 */
QWidget#Row { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; }
QWidget#Row:hover { background: #f8fafc; border-color: #bfdbfe; }

/* ===================== 侧边栏导航 ===================== */
QWidget#Sidebar { background: #0f172a; border: none; }
QListWidget#Nav { background: transparent; border: none; outline: 0; padding: 0 6px; }
QListWidget#Nav::item {
    color: #cbd5e1; padding: 11px 14px; border-radius: 10px; margin: 2px 6px; spacing: 10px;
}
QListWidget#Nav::item:hover { background: #1e293b; color: #ffffff; }
QListWidget#Nav::item:selected { background: #2563eb; color: #ffffff; }
QListWidget#Nav::item:selected:hover { background: #1d4ed8; }

/* ===================== 表格 ===================== */
QTableWidget {
    background: #ffffff; gridline-color: #eef2f7; border: 1px solid #e2e8f0;
    alternate-background-color: #f8fafc;
    selection-background-color: #dbeafe; selection-color: #0f172a;
}
QTableWidget::item { padding: 6px 8px; }
QHeaderView::section { background: #f1f5f9; color: #475569; border: none; padding: 8px; font-weight: 700; }
QTableCornerButton::section { background: #f1f5f9; border: none; }

/* ===================== 状态分组卡片（看板） ===================== */
QFrame#KanbanCard { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; }
QFrame#KanbanCard:hover { border-color: #bfdbfe; background: #fbfdff; }
QLabel#KanbanTitle { font-size: 13px; font-weight: 600; color: #0f172a; }
QLabel#KanbanMeta { font-size: 12px; color: #64748b; }
QLabel#Chip { background: #f1f5f9; color: #475569; border-radius: 6px;
    padding: 2px 8px; font-size: 11px; font-weight: 600; }

/* ===================== 进度条 ===================== */
QProgressBar {
    border: 1px solid #e2e8f0; border-radius: 8px; background: #eef2f7;
    text-align: center; color: #334155; height: 16px;
}
QProgressBar::chunk { background: #2563eb; border-radius: 8px; }

/* ===================== 滚动条 ===================== */
QScrollBar:vertical { background: #f1f5f9; width: 10px; border-radius: 5px; }
QScrollBar::handle:vertical { background: #cbd5e1; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #94a3b8; }
QScrollBar:horizontal { background: #f1f5f9; height: 10px; border-radius: 5px; }
QScrollBar::handle:horizontal { background: #cbd5e1; border-radius: 5px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollArea { border: none; background: transparent; }

/* ===================== 状态栏 / 对话框 ===================== */
QStatusBar { background: #ffffff; color: #64748b; border-top: 1px solid #e2e8f0; }
QStatusBar::item { border: none; }
QDialog { background: #ffffff; }
QFrame#LoginHintBox { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; }
"""


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def std_icon(sp: QStyle.StandardPixmap) -> QIcon:
    """取 Qt 内置标准图标（离线可用，无需外部资源）。"""
    return QApplication.style().standardIcon(sp)


# ---------------------------------------------------------------------------
# 品牌资源（应用图标 + 导航矢量图标）
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
APP_VERSION = "2.0"

_ICON_CACHE: dict[str, QIcon] = {}


def asset_icon(name: str) -> QIcon:
    """取 ``assets/icons`` 下的矢量图标（缺失时回落到 Qt 内置图标）。"""
    cached = _ICON_CACHE.get(name)
    if cached is not None:
        return cached
    icon = QIcon()
    for suffix in (".svg", ".png"):
        path = ASSETS_DIR / "icons" / f"{name}{suffix}"
        if path.exists():
            icon = QIcon(str(path))
            break
    if icon.isNull() and QApplication.instance() is not None:
        icon = std_icon(QStyle.SP_FileIcon)
    _ICON_CACHE[name] = icon
    return icon


def app_icon() -> QIcon:
    """应用图标（窗口 / 任务栏 / 登录页 / 关于页共用；矢量优先）。"""
    cached = _ICON_CACHE.get("app")
    if cached is not None:
        return cached
    icon = QIcon()
    for candidate in (ASSETS_DIR / "app_icon.svg", ASSETS_DIR / "app_icon.png",
                      ASSETS_DIR / "app_icon.ico"):
        if candidate.exists():
            icon.addFile(str(candidate))
            break
    _ICON_CACHE["app"] = icon
    return icon


def apply_app_identity(app: QApplication) -> None:
    """设置窗口图标与 Windows 任务栏分组 ID。

    不设置 AppUserModelID 时，Windows 任务栏会用 ``python.exe`` 的图标、并把
    窗口归到「Python」分组；设置后任务栏才显示本应用图标。
    """
    icon = app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "JXU.MeetingButler.Desktop")
    except Exception:  # noqa: BLE001 - 受限环境忽略即可，不影响功能
        pass


def localize_dialog_buttons(box: QDialogButtonBox) -> None:
    """Qt 默认按钮文案是英文（OK / Cancel / Close），统一换成中文。"""
    texts = {
        QDialogButtonBox.Ok: "确定",
        QDialogButtonBox.Cancel: "取消",
        QDialogButtonBox.Close: "关闭",
        QDialogButtonBox.Save: "保存",
        QDialogButtonBox.Yes: "是",
        QDialogButtonBox.No: "否",
    }
    for standard, text in texts.items():
        button = box.button(standard)
        if button is not None:
            button.setText(text)


def table_item(text: str, color: str | None = None) -> QTableWidgetItem:
    """表格单元格：统一左对齐 + 垂直居中，可选文字色（状态类走颜色区分）。"""
    item = QTableWidgetItem(text)
    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    if color:
        item.setForeground(QColor(color))
    return item


def tint(color: str, alpha: float) -> str:
    """把 ``#rrggbb`` 转成带透明度的 ``rgba(...)``（用于图标底色的浅色晕染）。"""
    value = color.lstrip("#")
    red, green, blue = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"


def add_shadow(widget, radius: int = 16, y: int = 4, opacity: int = 45):
    """为控件附加静态柔和阴影，强化卡片层次。"""
    sh = QGraphicsDropShadowEffect(widget)
    sh.setBlurRadius(radius)
    sh.setOffset(0, y)
    sh.setColor(QColor(15, 23, 42, opacity))
    widget.setGraphicsEffect(sh)
    return sh


class HoverCard(QFrame):
    """带悬停抬升微交互的卡片（用于看板指标卡等核心组件）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setStyleSheet("QFrame#Card{background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;}")
        # 阴影改为「悬停时才创建」：常驻阴影会让每个卡片每帧离屏渲染，
        # 看板有几十张卡片时滚动/切页明显变卡（实测看板 54 个阴影）。
        self._sh = None

    def enterEvent(self, ev: QEvent) -> None:
        if self._sh is None:
            self._sh = QGraphicsDropShadowEffect(self)
            self._sh.setBlurRadius(26)
            self._sh.setOffset(0, 9)
            self._sh.setColor(QColor(15, 23, 42, 75))
            self.setGraphicsEffect(self._sh)
        super().enterEvent(ev)

    def leaveEvent(self, ev: QEvent) -> None:
        if self._sh is not None:
            self.setGraphicsEffect(None)
            self._sh = None
        super().leaveEvent(ev)


def fade_in(widget, duration: int = 220) -> None:
    """页面切换时的淡入微动效。

    ⚠️ 重页面（控件多）跳过：``QGraphicsOpacityEffect`` 会让 Qt 每帧把整页离屏重绘，
    实测详情页 2338 个控件 + 40 个阴影时，220ms 动画能把一次点击拖成数秒卡顿。
    """
    if len(widget.findChildren(QWidget)) > 400:
        return
    eff = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(eff)
    anim = QPropertyAnimation(eff, b"opacity")
    anim.setDuration(duration)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.finished.connect(lambda: widget.setGraphicsEffect(None))
    widget._fade_anim = anim  # 防止被 GC
    anim.start()


def show_error(parent, text: str) -> None:
    QMessageBox.critical(parent, "出错了", text)


def show_info(parent, text: str) -> None:
    QMessageBox.information(parent, "提示", text)


def local_asr_engine_label() -> str:
    """本地识别引擎的中文标签（与 .env 的 LOCAL_ASR_ENGINE 保持一致，避免文案误导）。"""
    try:
        from meeting_butler.config import local_asr_engine

        return "FunASR 流式识别" if local_asr_engine() == "funasr" else "Whisper 离线识别"
    except Exception:  # pragma: no cover - 配置读取失败时退回默认文案
        return "Whisper 离线识别"


def load_meetings() -> list[dict]:
    """返回 [{id, title, status, created_at, action_count}]。

    待办数量用**一次分组统计**取回：早先每条会议单独 ``select(ActionItem)`` 再
    ``scalar()``，拿到的是 ORM 对象而不是数量，界面上直接把对象地址印了出来。
    """
    out: list[dict] = []
    with core.SessionLocal() as db:
        rows = db.execute(
            core.select(core.Meeting).order_by(core.Meeting.created_at.desc())
        ).scalars().all()
        counts = dict(
            db.execute(
                core.select(core.Decision.meeting_id, func.count(core.ActionItem.id))
                .join(core.ActionItem, core.ActionItem.decision_id == core.Decision.id)
                .group_by(core.Decision.meeting_id)
            ).all()
        )
        for m in rows:
            out.append({
                "id": m.id,
                "title": m.title,
                "status": m.processing_status,
                "created_at": m.created_at.strftime("%Y-%m-%d %H:%M"),
                "action_count": counts.get(m.id, 0),
            })
    return out


def page_header(title: str, subtitle: str) -> tuple[QLabel, QLabel]:
    """统一的页面标题 + 副标题，保证排版一致。"""
    t = QLabel(title)
    t.setObjectName("HeaderTitle")
    s = QLabel(subtitle)
    s.setObjectName("PageSubtitle")
    s.setWordWrap(True)
    return t, s


def py_to_qdate(d):
    """将 Python date 转为 QDate（兼容本环境 PySide6 版本）。"""
    if d is None:
        return QDate.currentDate()
    return QDate(d.year, d.month, d.day)


# ---------------------------------------------------------------------------
# 登录对话框
# ---------------------------------------------------------------------------

class LoginDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("会议纪要管家 · 登录")
        self.setWindowIcon(app_icon())
        self.setModal(True)
        self.setFixedSize(420, 520)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 品牌横幅
        banner = QWidget()
        banner.setStyleSheet(
            "background: qlineargradient(x1:0, y1:0, x2:1, y2:1,"
            " stop:0 #2563eb, stop:1 #1e3a8a);")
        bl = QHBoxLayout(banner)
        bl.setContentsMargins(24, 22, 24, 22)
        bl.setSpacing(14)
        logo = QLabel()
        logo.setFixedSize(52, 52)
        logo.setPixmap(app_icon().pixmap(52, 52))
        logo.setScaledContents(True)
        bl.addWidget(logo)
        btext = QVBoxLayout()
        btext.setSpacing(2)
        title = QLabel("会议纪要管家")
        title.setStyleSheet("color:#ffffff;font-size:23px;font-weight:800;")
        sub = QLabel("实时流数据 · 决策追踪 · 本地优先")
        sub.setStyleSheet("color:#dbeafe;font-size:12px;")
        btext.addWidget(title)
        btext.addWidget(sub)
        bl.addLayout(btext, 1)
        root.addWidget(banner)

        # 表单区
        body = QWidget()
        body.setStyleSheet("background:#ffffff;")
        bly = QVBoxLayout(body)
        bly.setContentsMargins(32, 26, 32, 26)
        bly.setSpacing(16)

        form = QFormLayout()
        form.setVerticalSpacing(18)
        form.setHorizontalSpacing(12)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.user_edit = QLineEdit()
        self.user_edit.setPlaceholderText("用户名")
        self._style_login_edit(self.user_edit)
        form.addRow("用户名", self.user_edit)

        # 密码行：输入框 + 显示/隐藏按钮
        self.pass_edit = QLineEdit()
        self.pass_edit.setPlaceholderText("密码")
        self.pass_edit.setEchoMode(QLineEdit.Password)
        self._style_login_edit(self.pass_edit)
        self.pass_edit.returnPressed.connect(self.try_login)

        self.show_pass_btn = QPushButton("显示")
        self.show_pass_btn.setCheckable(True)
        self.show_pass_btn.setFixedWidth(56)
        self.show_pass_btn.setMinimumHeight(40)
        self.show_pass_btn.setStyleSheet(
            "QPushButton { background:#f1f5f9; color:#475569; border:1.5px solid #cbd5e1; "
            "border-radius:8px; padding:0 8px; font-size:12px; font-weight:600; }"
            "QPushButton:checked { background:#eff6ff; color:#2563eb; border-color:#2563eb; }"
            "QPushButton:hover { background:#e2e8f0; }"
        )
        self.show_pass_btn.toggled.connect(self._toggle_password_visibility)

        pass_row = QWidget()
        pass_ly = QHBoxLayout(pass_row)
        pass_ly.setContentsMargins(0, 0, 0, 0)
        pass_ly.setSpacing(8)
        pass_ly.addWidget(self.pass_edit, 1)
        pass_ly.addWidget(self.show_pass_btn)
        form.addRow("密码", pass_row)

        bly.addLayout(form)

        btn = QPushButton("登 录")
        btn.setObjectName("PrimaryBtn")
        btn.setMinimumHeight(44)
        btn.setDefault(True)
        btn.setStyleSheet(
            "QPushButton { background:#2563eb; color:#ffffff; border:none; "
            "border-radius:10px; padding:10px 20px; font-size:15px; font-weight:700; }"
            "QPushButton:hover { background:#1d4ed8; }"
            "QPushButton:pressed { background:#1e40af; }"
        )
        btn.clicked.connect(self.try_login)
        bly.addWidget(btn)

        enter_hint = QLabel("演示账号可在下方卡片中查看；忘记密码请查部署文档。")
        enter_hint.setObjectName("Hint")
        enter_hint.setAlignment(Qt.AlignCenter)
        bly.addWidget(enter_hint)
        bly.addStretch(1)

        hint_box = QFrame()
        hint_box.setObjectName("LoginHintBox")
        hint_layout = QVBoxLayout(hint_box)
        hint_layout.setContentsMargins(14, 12, 14, 12)
        hint = QLabel(
            "演示账号\n"
            "高管 exec · 决策终审（确认 / 否决决策）\n"
            "秘书 sec · 录入维护（创建 / 编辑会议与任务）")
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        hint_layout.addWidget(hint)
        bly.addWidget(hint_box)

        self.user_edit.returnPressed.connect(btn.click)

        root.addWidget(body, 1)

    def _style_login_edit(self, edit: QLineEdit) -> None:
        edit.setMinimumHeight(40)
        edit.setStyleSheet(
            "QLineEdit { color:#0f172a; background:#ffffff; border:1.5px solid #cbd5e1; "
            "border-radius:8px; padding:8px 14px; font-size:15px; }"
            "QLineEdit:focus { border:2px solid #2563eb; }"
        )

    def _toggle_password_visibility(self, checked: bool) -> None:
        self.pass_edit.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password)
        self.show_pass_btn.setText("隐藏" if checked else "显示")

    def try_login(self) -> None:
        user = core.login_user(self.user_edit.text(), self.pass_edit.text())
        if user is None:
            show_error(self, "用户名或密码错误。")
            return
        self.accept()


# ---------------------------------------------------------------------------
# 设置对话框（讯飞配置）
# ---------------------------------------------------------------------------

class SettingsDialog(QDialog):
    """配置对话框：云端凭据 + 端云调度模式 + 本地模型端点。

    对应混合架构的「控制平面」——用户在这里决定推理发生在内网还是云端，
    并可直接查看本地模型是否就绪（避免配好才发现服务没启动）。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("模型配置（云端 / 本地）")
        self.setMinimumWidth(560)
        cfg = core.load_config()
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)

        # ---- 云端凭据 ----
        cloud_box = QGroupBox("云端模型（讯飞开放平台）")
        cl = QFormLayout(cloud_box)
        cl.setSpacing(10)
        self.app_id = QLineEdit(cfg["app_id"])
        self.asr_key = QLineEdit(cfg["asr_key"])
        self.llm_key = QLineEdit(cfg["llm_key"])
        cl.addRow("IFLYTEK_APP_ID", self.app_id)
        cl.addRow("IFLYTEK_ASR_SECRET_KEY", self.asr_key)
        cl.addRow("IFLYTEK_API_PASSWORD", self.llm_key)
        cloud_hint = QLabel("留空则云端不可用；此时系统会自动沿降级链回落本地模型或规则抽取。")
        cloud_hint.setObjectName("Hint")
        cloud_hint.setWordWrap(True)
        cl.addRow(cloud_hint)
        root.addWidget(cloud_box)

        # ---- 调度模式 ----
        mode_box = QGroupBox("端云调度模式")
        ml = QFormLayout(mode_box)
        ml.setSpacing(10)
        self.llm_mode = QComboBox()
        self.llm_mode.addItem("cloud — 强制云端（默认）", "cloud")
        self.llm_mode.addItem("local — 本地优先，离线可运行", "local")
        self.llm_mode.addItem("auto — 自动：本地就绪则用本地", "auto")
        self.llm_mode.addItem("hybrid — 端云协同：按敏感度分级路由", "hybrid")
        self._select_data(self.llm_mode, core.llm_provider_mode())

        self.asr_mode = QComboBox()
        self.asr_mode.addItem("cloud — 讯飞实时语音转写", "cloud")
        self.asr_mode.addItem(f"local — 本地 {local_asr_engine_label()}", "local")
        self.asr_mode.addItem("auto — 自动选择", "auto")
        self._select_data(self.asr_mode, core.asr_provider_mode())

        self.local_base = QLineEdit(os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434"))
        self.local_model = QLineEdit(os.getenv("LOCAL_LLM_MODEL", "qwen2.5:3b-instruct"))
        self.asr_model = QLineEdit(os.getenv("LOCAL_ASR_MODEL", "small"))
        ml.addRow("大模型调度", self.llm_mode)
        ml.addRow("识别调度", self.asr_mode)
        ml.addRow("本地端点", self.local_base)
        ml.addRow("本地大模型", self.local_model)
        ml.addRow("本地识别模型", self.asr_model)
        mode_hint = QLabel(
            "调度模式保存后立即生效，无需重启：已保存的会议与后续处理都会按新模式路由。"
        )
        mode_hint.setObjectName("Hint")
        mode_hint.setWordWrap(True)
        ml.addRow(mode_hint)
        # 下拉框一改即写盘，避免用户以为要另点「确定」才生效
        self.llm_mode.currentIndexChanged.connect(self._apply_mode_now)
        self.asr_mode.currentIndexChanged.connect(self._apply_mode_now)
        root.addWidget(mode_box)

        # ---- 本地就绪状态 ----
        probe_box = QGroupBox("本地模型状态")
        pl = QVBoxLayout(probe_box)
        self.probe_label = QLabel("点击「检测」以确认本地推理服务与识别依赖是否就绪。")
        self.probe_label.setObjectName("Hint")
        self.probe_label.setWordWrap(True)
        pl.addWidget(self.probe_label)
        probe_btn = QPushButton("检测本地模型")
        probe_btn.clicked.connect(self._probe)
        pl.addWidget(probe_btn)
        serve_btn = QPushButton("启动本地模型服务（ollama serve）")
        serve_btn.clicked.connect(self._start_ollama)
        pl.addWidget(serve_btn)
        root.addWidget(probe_box)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        localize_dialog_buttons(btns)
        btns.button(QDialogButtonBox.Ok).setText("保存")
        btns.accepted.connect(self.save)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

    @staticmethod
    def _select_data(combo: QComboBox, data: str) -> None:
        idx = combo.findData(data)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _apply_mode_now(self, *args) -> None:
        """调度模式一变就立刻落盘并刷新探测缓存（无需等「确定」）。"""
        try:
            core.save_model_config(
                llm_mode=self.llm_mode.currentData(),
                asr_mode=self.asr_mode.currentData(),
                local_base_url=self.local_base.text(),
                local_model=self.local_model.text(),
                asr_model=self.asr_model.text(),
            )
        except Exception as error:
            show_error(self, f"调度模式保存失败：{error}")
            return
        try:
            core.refresh_local_probe()
        except Exception:
            pass
        self._notify_mode_changed()

    def _notify_mode_changed(self) -> None:
        """把调度变更广播给主窗口，让页面上的引擎状态即时同步。"""
        window = self.parent()
        handler = getattr(window, "on_model_config_changed", None)
        if callable(handler):
            try:
                handler()
            except Exception:
                pass

    def _probe(self) -> None:
        try:
            summary = core.local_model_summary()
        except Exception as error:
            self.probe_label.setText(f"检测失败：{error}")
            return
        lines = []
        for key, label in (("llm", "本地大模型"), ("asr", "本地识别")):
            item = summary.get("available", {}).get(key)
            if not item:
                lines.append(f"{label}：未检测")
                continue
            mark = "就绪" if item.get("ok") else "不可用"
            lines.append(f"{label}：{mark} —— {item.get('message', '')}")
        cfg = summary.get("llm", {})
        lines.append("")
        lines.append(
            f"当前端点：{cfg.get('base_url', '')} ｜ 模型：{cfg.get('model', '')}。"
            "首次检测会加载模型，可能耗时数十秒。"
        )
        self.probe_label.setText("\n".join(lines))

    def _start_ollama(self) -> None:
        """启动本地模型服务：优先 Ollama 桌面应用（等同双击启动），否则 serve + OLLAMA_MODELS。"""
        import shutil
        import subprocess

        from meeting_butler.config import ollama_models_dir
        from meeting_butler.services.demo import local_llm_ready

        core.refresh_local_probe()
        ok, message = local_llm_ready()
        if ok:
            show_info(self, f"本地大模型已在运行：{message}")
            return

        install_dirs = [
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama"),
            os.path.expandvars(r"%ProgramFiles%\Ollama"),
        ]
        app_exe = next(
            (os.path.join(base, "ollama app.exe") for base in install_dirs
             if os.path.exists(os.path.join(base, "ollama app.exe"))),
            None,
        )
        serve_exe = next(
            (os.path.join(base, "ollama.exe") for base in install_dirs
             if os.path.exists(os.path.join(base, "ollama.exe"))),
            None,
        ) or shutil.which("ollama")

        models_dir = ollama_models_dir()
        try:
            if app_exe is not None:
                # 关键：用 ShellExecute 打开且工作目录设为安装目录——行为等同用户双击。
                # 之前用 Popen + DETACHED_PROCESS 从项目目录启动，Ollama 找不到自身资源，
                # 界面会一直停在 Loading…
                install_dir = os.path.dirname(app_exe)
                try:
                    os.startfile(app_exe, cwd=install_dir)  # Python 3.10+
                except TypeError:  # pragma: no cover - 兼容旧版本
                    os.startfile(app_exe)
                self.probe_label.setText("已启动 Ollama 桌面应用，等待其加载模型…（约 10 秒后自动重新检测）")
                QTimer.singleShot(8000, self._probe_after_start)
                return
            if serve_exe is not None:
                env = os.environ.copy()
                if models_dir:
                    env["OLLAMA_MODELS"] = models_dir
                flags = 0x08000000  # CREATE_NO_WINDOW
                subprocess.Popen(
                    [serve_exe, "serve"], creationflags=flags, env=env,
                    cwd=os.path.dirname(serve_exe),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
                )
                suffix = (
                    f"（OLLAMA_MODELS={models_dir}）"
                    if models_dir
                    else "（未配置 OLLAMA_MODELS，将使用默认模型目录）"
                )
                self.probe_label.setText(f"已后台启动 ollama serve{suffix}，等待加载…（约 8 秒后自动重新检测）")
                QTimer.singleShot(8000, self._probe_after_start)
                return
        except Exception as exc:  # noqa: BLE001
            show_error(self, f"启动 ollama 失败：{exc}")
            return
        show_error(
            self,
            "未找到 Ollama。请先安装（https://ollama.com/download），"
            "并执行 `ollama pull qwen2.5:3b-instruct`。",
        )

    def _probe_after_start(self) -> None:
        """启动后自动复查（清缓存再检测），避免用户以为没成功。"""
        core.refresh_local_probe()
        self._probe()

    def save(self) -> None:
        try:
            core.save_config(self.app_id.text(), self.asr_key.text(), self.llm_key.text())
            core.save_model_config(
                llm_mode=self.llm_mode.currentData(),
                asr_mode=self.asr_mode.currentData(),
                local_base_url=self.local_base.text(),
                local_model=self.local_model.text(),
                asr_model=self.asr_model.text(),
            )
        except Exception as error:
            show_error(self, f"配置保存失败：{error}")
            return
        try:
            core.refresh_local_probe()
        except Exception:
            pass
        self._notify_mode_changed()
        show_info(self, "配置已保存到 .env 并即时生效（当前进程已同步）。")
        self.accept()


# ---------------------------------------------------------------------------
# 关于对话框
# ---------------------------------------------------------------------------

class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("关于")
        self.setWindowIcon(app_icon())
        self.setFixedSize(470, 260)
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 24, 26, 20)
        root.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(14)
        logo = QLabel()
        logo.setFixedSize(56, 56)
        logo.setPixmap(app_icon().pixmap(56, 56))
        logo.setScaledContents(True)
        head.addWidget(logo)
        htext = QVBoxLayout()
        htext.setSpacing(2)
        title = QLabel("会议纪要管家")
        title.setStyleSheet("font-size:22px;font-weight:800;color:#1d4ed8;")
        version = QLabel(f"桌面版 v{APP_VERSION}")
        version.setObjectName("Hint")
        htext.addWidget(title)
        htext.addWidget(version)
        head.addLayout(htext, 1)
        root.addLayout(head)

        for text in [
            "面向企业高管的会议纪要、实时流数据与决策追踪系统",
            "技术栈：PySide6 + SQLAlchemy + 讯飞实时语音转写 + 星火大模型",
            "本地优先：FunASR 流式识别 / faster-whisper / Ollama，断网可运行",
        ]:
            lab = QLabel(text)
            lab.setObjectName("Hint")
            lab.setWordWrap(True)
            root.addWidget(lab)
        root.addStretch(1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close_btn = QPushButton("关闭")
        close_btn.setFixedWidth(88)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)


class SimilarDecisionsDialog(QDialog):
    """相似历史决议提示：跨会议重复 / 延续议题的检索结果。

    对应开题报告研究内容 3 的「相似匹配」能力。比较对象为**任务核心**
    （由 :func:`meeting_butler.tracking.task_core` 取得，BIO 模型标注的 TASK
    跨度为主、规则剥离为兜底），而非整句——这样「同一件事、不同负责人 /
    截止时间 / 说话人」的跨会议表述才能被正确召回。

    结论仅供**提示**，不参与自动判决；每条结果都给出会议来源与是否已确认，
    便于管理层人工核对，与「机器产出须经管理层确认」的原则一致。
    """

    def __init__(self, query: str, db=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("相似历史决议")
        self.setMinimumSize(800, 500)
        self._query = query
        self._db = db
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)

        title = QLabel("相似历史决议")
        title.setStyleSheet("font-size:18px;font-weight:800;color:#0E3489;")
        root.addWidget(title)

        # 阈值可调：任务核心口径下 0.50 为默认；真实长句的核心可能偏长，
        # 放宽阈值可提高召回（本功能仅供人工核对，宁可多提示不可漏提示）。
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self.hint_label = QLabel("")
        self.hint_label.setObjectName("Hint")
        self.hint_label.setWordWrap(True)
        ctrl.addWidget(self.hint_label, 1)
        ctrl.addWidget(QLabel("相似度阈值"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.10, 0.95)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(0.50)
        self.threshold_spin.setFixedWidth(84)
        self.threshold_spin.valueChanged.connect(self._reload)
        ctrl.addWidget(self.threshold_spin)
        root.addLayout(ctrl)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["相似度", "历史决议", "来源会议", "状态"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)

        self._empty_label = QLabel("")
        self._empty_label.setObjectName("Hint")
        self._empty_label.setWordWrap(True)
        root.addWidget(self._empty_label)

        btns = QDialogButtonBox(QDialogButtonBox.Close)
        localize_dialog_buttons(btns)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._reload()

    def _reload(self):
        """按当前阈值重新检索并填充表格。"""
        if self._db is None:
            return
        with self._db() as db:
            rows = core.find_similar_decisions(
                db, self._query, threshold=self.threshold_spin.value(), limit=20
            )
        self.table.setRowCount(0)
        for row in rows:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(f"{row.get('similarity', 0):.2f}"))
            self.table.setItem(r, 1, QTableWidgetItem(row.get("content") or "—"))
            self.table.setItem(r, 2, QTableWidgetItem(row.get("meeting_title") or "—"))
            self.table.setItem(
                r, 3, QTableWidgetItem("已确认" if row.get("confirmed") else "待确认")
            )
        self.table.resizeColumnsToContents()
        self.hint_label.setText(
            f"以「任务核心」检索：{self._query or '—'}（阈值 {self.threshold_spin.value():.2f}）"
        )
        self._empty_label.setText(
            "" if rows else "没有足够接近的历史决议。可下调阈值放宽条件后重试。"
        )


# ---------------------------------------------------------------------------
# 实时流式处理页
# ---------------------------------------------------------------------------

def update_readonly_text(edit: QTextEdit, text: str) -> None:
    """更新只读文本框内容，同时保留用户的滚动位置。

    实时页面每 350ms 刷新一次；若直接用 ``setPlainText`` 会重置光标与滚动条，
    导致用户一旦向上滚动就被强制拉回顶部。此函数遵循两条规则：

    * 内容未变化时直接返回，不触碰滚动条；
    * 内容变化时，若用户原本停在底部则跟随最新内容自动滚到底部，
      否则保持其当前滚动位置（尊重用户「往回翻看」的意图）。
    """
    if edit.toPlainText() == text:
        return
    bar = edit.verticalScrollBar()
    at_bottom = bar.value() >= bar.maximum() - 4
    pos = bar.value()
    edit.setPlainText(text)
    if at_bottom:
        edit.moveCursor(QTextCursor.MoveOperation.End)
        edit.ensureCursorVisible()
        bar.setValue(bar.maximum())
    else:
        bar.setValue(min(pos, bar.maximum()))


class RealtimePage(QWidget):
    #: 引擎可用性提示由后台线程算好后通过信号回传（避免探测阻塞 UI 线程）
    engine_hint_ready = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main = parent
        self.live_meeting_id = None
        self.mode = None
        self._build_setup()
        self._build_live()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.setup_widget)
        self.stack.addWidget(self.live_widget)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.stack)
        self.timer = QTimer(self)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self._tick)
        self._reset_tick_cache()

    def _reset_tick_cache(self) -> None:
        """清空「有变化才刷」用的签名缓存（新会话/重置时调用）。"""
        self._last_text_sig = None
        self._last_speaker_sig = None
        self._last_decision_sig = None
        self._last_db_poll = None
        self._last_display = []
        self._last_status = "进行中"
        self._last_error = ""
        self._last_summary = ""
        self._last_diag_text = ""
        self._last_status_text = ""

    # ---- 设置视图 ----
    def _build_setup(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)
        t, s = page_header("实时流式处理",
            "上传音频或录音后，系统将音频以流式方式推送到讯飞实时语音转写引擎，"
            "文字随音频逐句实时出现；转写的同时系统会持续抽取决策与待办并写入数据库。")
        layout.addWidget(t)
        layout.addWidget(s)

        form = QGroupBox("会议信息")
        add_shadow(form)
        fl = QFormLayout(form)
        fl.setSpacing(12)
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("例如：周度产品评审会")
        fl.addRow("会议标题", self.title_edit)

        self.source_combo = QComboBox()
        self.source_combo.addItems(["上传音频文件", "麦克风录音", "系统内部音频（无需麦克风）"])
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        fl.addRow("音频来源", self.source_combo)

        # 识别引擎：与「设置」里的 ASR_PROVIDER 联动，可在此临时切换（仅影响本次）
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("云端 · 讯飞实时转写（需联网）", "cloud")
        self.engine_combo.addItem(f"本地 · {local_asr_engine_label()}", "local")
        self.engine_combo.addItem("自动选择（本地就绪则用本地）", "auto")
        self.engine_combo.setToolTip(
            "本地识别引擎由 .env 的 LOCAL_ASR_ENGINE 决定（当前："
            + ("funasr" if local_asr_engine_label().startswith("FunASR") else "whisper")
            + "）；切换引擎需重启应用。"
        )
        idx = self.engine_combo.findData(core.asr_provider_mode())
        if idx >= 0:
            self.engine_combo.setCurrentIndex(idx)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        fl.addRow("识别引擎", self.engine_combo)

        # 抽取引擎：本地 / 云端 / 端云协同
        self.llm_combo = QComboBox()
        self.llm_combo.addItem("云端 · 星火大模型", "cloud")
        self.llm_combo.addItem("本地 · 离线大模型", "local")
        self.llm_combo.addItem("自动 · 本地就绪则用本地", "auto")
        self.llm_combo.addItem("端云协同 · 按敏感度分级路由", "hybrid")
        idx = self.llm_combo.findData(core.llm_provider_mode())
        if idx >= 0:
            self.llm_combo.setCurrentIndex(idx)
        self.llm_combo.currentIndexChanged.connect(self._on_engine_changed)
        fl.addRow("抽取引擎", self.llm_combo)

        layout.addWidget(form)

        # 引擎状态提示（离线可用性一目了然）
        self.engine_hint = QLabel("")
        self.engine_hint.setObjectName("Hint")
        self.engine_hint.setWordWrap(True)
        layout.addWidget(self.engine_hint)
        self.engine_hint_ready.connect(self.engine_hint.setText)
        # 延后到事件循环执行：本地模型探测要等网络超时，放在构造期会卡住首屏
        QTimer.singleShot(0, self._on_engine_changed)

        self.source_area = QWidget()
        self.source_area_layout = QVBoxLayout(self.source_area)
        self.source_area_layout.setContentsMargins(0, 0, 0, 0)
        self.source_area_layout.setSpacing(10)
        layout.addWidget(self.source_area)

        self.start_btn = QPushButton("开始实时流式处理")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.setMinimumHeight(42)
        self.start_btn.setIcon(std_icon(QStyle.SP_MediaPlay))
        self.start_btn.clicked.connect(self._on_start)
        layout.addWidget(self.start_btn)
        layout.addStretch(1)
        self.setup_widget = w
        self._on_source_changed(self.source_combo.currentText())

    def on_model_config_changed(self) -> None:
        """外部（设置对话框 / 设置菜单）改了调度配置时，同步本页下拉框与提示。"""
        for combo, getter in (
            (getattr(self, "engine_combo", None), core.asr_provider_mode),
            (getattr(self, "llm_combo", None), core.llm_provider_mode),
        ):
            if combo is None:
                continue
            idx = combo.findData(getter())
            if idx >= 0 and idx != combo.currentIndex():
                blocked = combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(blocked)
        self._on_engine_changed()

    def _on_engine_changed(self, *args) -> None:
        """引擎选择变化时：写入配置使其持久生效，并即时给出可用性提示。"""
        asr_mode = self.engine_combo.currentData()
        llm_mode = self.llm_combo.currentData()
        # 在本页切换等同于改配置，直接落盘，避免「这次切了、下次又变回去」
        try:
            cfg = core.local_llm_config()
            core.save_model_config(
                llm_mode=llm_mode,
                asr_mode=asr_mode,
                local_base_url=cfg["base_url"],
                local_model=cfg["model"],
                asr_model=core.local_asr_config()["model"],
            )
            core.refresh_local_probe()
            main = getattr(self, "main", None)
            sync = getattr(main, "_sync_mode_actions", None)
            if callable(sync):
                sync()
        except Exception:
            pass

        # 探测（含网络超时）交给后台线程，避免 UI 卡顿
        self._update_engine_hint(asr_mode, llm_mode)

    def _update_engine_hint(self, asr_mode: str, llm_mode: str) -> None:
        """后台计算引擎可用性提示，算好后经信号回传（探测不能阻塞 UI 线程）。"""
        import threading

        def _work() -> None:
            parts: list[str] = []
            try:
                avail = core.local_model_summary().get("available", {})
                llm_ok = bool(avail.get("llm", {}).get("ok"))
                asr_ok = bool(avail.get("asr", {}).get("ok"))
            except Exception:
                llm_ok = asr_ok = False

            if asr_mode == "cloud":
                parts.append("识别走云端：需要联网与讯飞凭据。")
            elif asr_mode == "local":
                parts.append(
                    f"识别走本地：完全离线（引擎：{local_asr_engine_label()}）。"
                    + ("本地识别模型已就绪。" if asr_ok else "本地识别模型未就绪：请安装 faster-whisper 或检查 funasr 模型目录。")
                )
            else:
                parts.append("识别自动选择：" + ("本地已就绪，将优先本地。" if asr_ok else "本地未就绪，将回落云端。"))

            if llm_mode == "cloud":
                parts.append("抽取走云端：内容将按敏感度脱敏后出网。")
            elif llm_mode == "local":
                parts.append(
                    "抽取走本地：完全离线。" + ("本地大模型已就绪。" if llm_ok else "本地大模型未就绪：请启动 Ollama 并拉取模型；不可用时将回落云端或规则。")
                )
            else:
                parts.append("抽取端云协同：L4 机密强制本地，其余按云端优先并在失败时逐级降级。")

            parts.append("任何一侧不可用都不会中断处理，系统会沿「云端→本地→规则」降级并标注来源。")
            self.engine_hint_ready.emit(" ".join(parts))

        threading.Thread(target=_work, daemon=True, name="engine-hint").start()

    def _on_source_changed(self, text):
        while self.source_area_layout.count():
            item = self.source_area_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if text == "上传音频文件":
            self.file_path = None
            self.file_label = QLabel("尚未选择音频文件。")
            self.file_label.setObjectName("Hint")
            pick = QPushButton("选择音频文件（mp3/wav/m4a）")
            pick.setIcon(std_icon(QStyle.SP_DirOpenIcon))
            pick.clicked.connect(self._pick_file)
            self.source_area_layout.addWidget(self.file_label)
            self.source_area_layout.addWidget(pick)
        elif text == "麦克风录音":
            self.mic_combo = QComboBox()
            for d in core._list_input_audio_devices():
                self.mic_combo.addItem(f"{d['name']} (设备 {d['index']})", d["index"])
            if self.mic_combo.count() == 0:
                self.source_area_layout.addWidget(QLabel("未检测到麦克风输入设备。"))
            else:
                self.source_area_layout.addWidget(QLabel("选择麦克风设备"))
                self.source_area_layout.addWidget(self.mic_combo)
        else:
            self.int_combo = QComboBox()
            devices = core._list_input_audio_devices()
            loopbacks = [d for d in devices if d.get("is_loopback")]
            for d in devices:
                self.int_combo.addItem(f"{d['name']} (设备 {d['index']})", d["index"])
            if self.int_combo.count() == 0:
                self.source_area_layout.addWidget(QLabel(
                    "未检测到音频输入设备。请安装虚拟声卡（如 VB-CABLE / BlackHole / 立体声混音）后重试。"))
            else:
                if loopbacks:
                    self.int_combo.setCurrentIndex(
                        next(i for i in range(self.int_combo.count())
                             if self.int_combo.itemData(i) == loopbacks[0]["index"]))
                self.source_area_layout.addWidget(QLabel("选择音频采集设备（建议选回环/内部音频设备）"))
                self.source_area_layout.addWidget(self.int_combo)
        self.start_btn.setText(
            "开始实时流式处理" if text == "上传音频文件" else "开始录音"
        )

    def _pick_file(self):
        path, _ = self.main.get_open_audio_path()
        if path:
            suffix = Path(path).suffix.lower()
            if suffix not in core.ALLOWED_SUFFIXES:
                show_error(self, "仅支持 MP3、WAV、M4A 格式。")
                return
            dest = core.UPLOAD_DIR / f"rt_{os.urandom(5).hex()}{suffix}"
            dest.write_bytes(Path(path).read_bytes())
            self.file_path = str(dest)
            self.file_label.setText(f"已选择：{Path(path).name}")
            self.file_label.setObjectName("")

    def _on_start(self):
        cfg = core.load_config()
        asr_mode = self.engine_combo.currentData()
        llm_mode = self.llm_combo.currentData()
        # 云端模式才强制要求讯飞凭据；本地/自动模式允许完全离线运行
        if asr_mode == "cloud" and not (cfg["app_id"] and cfg["asr_key"]):
            show_error(
                self,
                "云端识别需要讯飞配置（IFLYTEK_APP_ID + IFLYTEK_ASR_SECRET_KEY）。\n\n"
                "可以改为把「识别引擎」设为「本地 · " + local_asr_engine_label() + "」，"
                "并确认本地引擎已安装（faster-whisper 或 funasr 模型），"
                "即可在不联网的情况下运行；也可通过「设置」菜单填写云端凭据。",
            )
            return
        title = self.title_edit.text()
        src = self.source_combo.currentText()
        try:
            if src == "上传音频文件":
                if not getattr(self, "file_path", None):
                    show_error(self, "请先选择音频文件。")
                    return
                self.live_meeting_id = core.start_realtime_file(
                    title, self.file_path, cfg["app_id"], cfg["asr_key"], cfg["llm_key"],
                    asr_mode=asr_mode, llm_mode=llm_mode,
                )
                self.mode = "file"
            elif src == "麦克风录音":
                if getattr(self, "mic_combo", None) is None or self.mic_combo.count() == 0:
                    show_error(self, "未检测到麦克风输入设备。")
                    return
                dev = self.mic_combo.currentData()
                self.live_meeting_id = core.start_realtime_mic(
                    title, dev, cfg["app_id"], cfg["asr_key"], cfg["llm_key"],
                    asr_mode=asr_mode, llm_mode=llm_mode,
                )
                self.mode = "mic"
            else:
                if getattr(self, "int_combo", None) is None or self.int_combo.count() == 0:
                    show_error(self, "未检测到音频输入设备。")
                    return
                dev = self.int_combo.currentData()
                self.live_meeting_id = core.start_realtime_internal(
                    title, dev, cfg["app_id"], cfg["asr_key"], cfg["llm_key"],
                    asr_mode=asr_mode, llm_mode=llm_mode,
                )
                self.mode = "internal"
        except Exception as e:
            show_error(self, f"启动失败：{e}")
            return
        self._enter_live_view()

    # ---- 实时视图 ----
    def _build_live(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        self.status_label = QLabel("")
        self.status_label.setObjectName("HeaderTitle")
        layout.addWidget(self.status_label)
        self.diag_label = QLabel("")
        self.diag_label.setObjectName("Hint")
        layout.addWidget(self.diag_label)

        box = QGroupBox("实时转写内容")
        add_shadow(box)
        bl = QVBoxLayout(box)
        self.transcript_edit = QTextEdit()
        self.transcript_edit.setReadOnly(True)
        self.transcript_edit.setMinimumHeight(240)
        bl.addWidget(self.transcript_edit)
        layout.addWidget(box)

        # 说话人面板：分离器按声学特征在线聚类出的参会者。编号是匿名的
        # （SPK-1/SPK-2…），秘书可在转写过程中直接改名，改完后续片段与导出
        # 纪要都会用真实姓名，从而实现「决策 → 发言人」的溯源。
        self.speaker_box = QGroupBox("参会说话人（可改名）")
        add_shadow(self.speaker_box)
        sbl = QVBoxLayout(self.speaker_box)
        self.speaker_hint = QLabel(
            "系统正在按声学特征区分说话人。编号为自动生成的匿名编号，"
            "双击「姓名」列可改为真实姓名。"
        )
        self.speaker_hint.setObjectName("Hint")
        self.speaker_hint.setWordWrap(True)
        sbl.addWidget(self.speaker_hint)
        self.speaker_table = QTableWidget(0, 4)
        self.speaker_table.setHorizontalHeaderLabels(["编号", "姓名（双击修改）", "语句数", "累计发言"])
        self.speaker_table.verticalHeader().setVisible(False)
        self.speaker_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.speaker_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.speaker_table.setMaximumHeight(150)
        header = self.speaker_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.speaker_table.cellDoubleClicked.connect(self._on_speaker_cell)
        sbl.addWidget(self.speaker_table)
        self.speaker_box.setVisible(False)
        layout.addWidget(self.speaker_box)

        box2 = QGroupBox("已抽取决策 / 任务")
        add_shadow(box2)
        bl2 = QVBoxLayout(box2)
        self.decisions_edit = QTextEdit()
        self.decisions_edit.setReadOnly(True)
        self.decisions_edit.setMaximumHeight(160)
        bl2.addWidget(self.decisions_edit)
        layout.addWidget(box2)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.stop_btn = QPushButton("停止录音")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.setIcon(std_icon(QStyle.SP_MediaStop))
        self.stop_btn.clicked.connect(self._on_stop)
        self.new_btn = QPushButton("开始新的实时处理")
        self.new_btn.setIcon(std_icon(QStyle.SP_BrowserReload))
        self.new_btn.clicked.connect(self._reset_to_setup)
        btn_row.addWidget(self.stop_btn)
        btn_row.addWidget(self.new_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        self.live_widget = w

    def _enter_live_view(self):
        self.stop_btn.setVisible(self.mode in ("mic", "internal"))
        self.new_btn.setVisible(False)
        self.stack.setCurrentWidget(self.live_widget)
        self._reset_tick_cache()
        self.timer.start()

    def _on_stop(self):
        if self.mode == "mic":
            core.stop_realtime_mic()
        elif self.mode == "internal":
            core.stop_realtime_internal()
        self.status_label.setText("🛑 已停止录音，正在生成最终纪要…（不再采集/识别新声音）")
        self.stop_btn.setEnabled(False)

    def _reset_to_setup(self):
        core.reset_rt_state()
        self.live_meeting_id = None
        self.mode = None
        self.transcript_edit.clear()
        self.decisions_edit.clear()
        self.diag_label.clear()
        self.speaker_table.setRowCount(0)
        self.speaker_box.setVisible(False)
        self.stop_btn.setEnabled(True)
        self.timer.stop()
        self._reset_tick_cache()
        self.stack.setCurrentWidget(self.setup_widget)

    # ---- 说话人面板 ----

    def _on_speaker_cell(self, row: int, column: int) -> None:
        """双击「姓名」列把匿名编号改名为真实姓名。"""
        if column != 1:
            return
        item = self.speaker_table.item(row, 0)
        if item is None:
            return
        label = item.data(Qt.UserRole) or item.text()
        current = self.speaker_table.item(row, 1)
        default = (current.text() if current else "") or ""
        name, ok = QInputDialog.getText(
            self, "修改说话人姓名",
            f"为 {item.text()} 指定姓名（留空则恢复匿名编号）：", text=default,
        )
        if not ok:
            return
        try:
            core.rename_speaker(label, name.strip())
        except Exception as e:
            show_error(self, f"改名失败：{e}")
            return
        self._last_speaker_sig = None
        self._tick()

    def _refresh_speakers(self) -> None:
        """按分离器快照刷新说话人面板（会话未启用分离时隐藏面板）。"""
        try:
            rows = core.diarization_snapshot()
        except Exception:
            rows = []
        self.speaker_box.setVisible(bool(rows))
        if not rows:
            return
        self.speaker_table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            label = str(row.get("label", ""))
            manual = "（手动）" if row.get("manual") else ""
            cell0 = QTableWidgetItem(label)
            cell0.setData(Qt.UserRole, label)
            self.speaker_table.setItem(i, 0, cell0)
            display = str(row.get("display") or label) + manual
            self.speaker_table.setItem(i, 1, QTableWidgetItem(display))
            self.speaker_table.setItem(i, 2, QTableWidgetItem(str(row.get("segments", 0))))
            seconds = int(row.get("speech_ms", 0) or 0) / 1000.0
            self.speaker_table.setItem(i, 3, QTableWidgetItem(f"{seconds:.1f}s"))

    def _tick(self):
        if self.live_meeting_id is None:
            return
        import time as _time

        now = _time.monotonic()
        live_segments, stopped = core._RT_LIVE.snapshot()
        display = live_segments
        poll_due = self._last_db_poll is None or now - self._last_db_poll >= 1.0
        if not display and poll_due:
            with core.SessionLocal() as db:
                rows = db.scalars(
                    core.select(core.TranscriptSegment)
                    .where(core.TranscriptSegment.meeting_id == self.live_meeting_id)
                    .order_by(core.TranscriptSegment.sequence)
                ).all()
                display = [
                    {"start": r.start_time, "end": r.end_time, "text": r.text,
                     "is_partial": bool(r.is_partial), "speaker": r.speaker}
                    for r in rows
                ]
            self._last_display = display
            self._last_db_poll = now
        elif not display:
            display = list(self._last_display)
        if stopped:
            display = [s for s in display if not s["is_partial"]]

        # 转写文本：只有内容变化才重设文本框（每 350ms 全量 setText 会持续触发重绘）
        last_seg = display[-1] if display else None
        text_sig = (
            len(display),
            (last_seg or {}).get("text", ""),
            bool((last_seg or {}).get("is_partial")),
            stopped,
        )
        if text_sig != self._last_text_sig:
            lines = []
            for seg in display:
                # 说话人标签直接显示在每行开头，使「谁说的」与「说了什么」一一对应
                speaker = str(seg.get("speaker") or "").strip()
                prefix = f"【{speaker}】" if speaker and speaker != core.DEFAULT_SPEAKER else ""
                if seg["is_partial"]:
                    lines.append(f"[{seg['start']}] {prefix}{seg['text']}  (识别中…)")
                else:
                    end = seg["end"] or ""
                    lines.append(f"[{seg['start']}-{end}] {prefix}{seg['text']}")
            update_readonly_text(self.transcript_edit, "\n".join(lines) if lines else "正在等待首个识别结果…")
            self._last_text_sig = text_sig

        # 说话人面板：说话人/文本集合变化时才刷新（内部含数据库查询与表格重建）
        speaker_sig = tuple((str(s.get("speaker") or ""), str(s.get("text") or "")) for s in display)
        if speaker_sig != self._last_speaker_sig:
            self._refresh_speakers()
            self._last_speaker_sig = speaker_sig

        # 决策/状态：最多每秒查一次库，且只在内容变化时更新文本框
        status, error, summary = self._last_status, self._last_error, self._last_summary
        if poll_due:
            with core.SessionLocal() as db:
                decisions = db.scalars(
                    core.select(core.Decision).where(core.Decision.meeting_id == self.live_meeting_id)
                ).all()
                actions = db.scalars(
                    core.select(core.ActionItem)
                    .join(core.Decision, core.Decision.id == core.ActionItem.decision_id)
                    .where(core.Decision.meeting_id == self.live_meeting_id)
                ).all()
                m = db.get(core.Meeting, self.live_meeting_id)
                status = m.processing_status if m else "进行中"
                error = m.error_message if m else ""
                summary = m.summary if m else ""
            self._last_status, self._last_error, self._last_summary = status, error, summary

            dlines = []
            for i, d in enumerate(decisions, 1):
                spk = d.speaker if d.speaker and d.speaker != core.DEFAULT_SPEAKER else "未识别"
                dlines.append(f"{i}. {d.content}（发言人：{spk}）")
                for a in actions:
                    if a.decision_id == d.id:
                        dlines.append(f"   - 任务：{a.content}（负责人：{a.owner or '未分配'}）")
            if dlines:
                decision_text = "\n".join(dlines)
            elif not stopped and not display:
                decision_text = "正在等待识别到有效语音后再抽取决策…"
            elif not stopped:
                decision_text = "正在识别中，已锁定语句会自动触发决策抽取（约每 4~15 秒一次）…"
            elif status == "进行中":
                decision_text = "已停止采集，正在生成最终纪要与决策，请稍候…"
            else:
                decision_text = "本次识别到的语句中未包含明确决策/待办（含关键词如「负责/完成/提交/确认」的句子才会被抽取）。"
                if "规则兜底" in summary or "失败" in summary or error:
                    decision_text += f"\n抽取提示：{error or summary}"

            decision_sig = (
                len(decisions),
                tuple((d.id, d.content, d.speaker) for d in decisions),
                tuple((a.id, a.content, a.owner) for a in actions),
                status, error, summary,
            )
            if decision_sig != self._last_decision_sig:
                update_readonly_text(self.decisions_edit, decision_text)
                self._last_decision_sig = decision_sig

        if status == "进行中":
            if not stopped:
                diag_text = ""
                if self.mode == "mic":
                    with core._MIC_AUDIO_STATS_LOCK:
                        b = core._MIC_AUDIO_STATS["bytes"]; rms = core._MIC_AUDIO_STATS["rms_max"]; fr = core._MIC_AUDIO_STATS["frames"]
                    dur = b / 32000 if b else 0
                    diag_text = f"[麦克风诊断] 已接收 {b} 字节（约 {dur:.1f} 秒）｜帧数 {fr}｜最大 RMS {rms:.1f}（<50 可能为静音）"
                elif self.mode == "internal":
                    with core._INTERNAL_AUDIO_STATS_LOCK:
                        b = core._INTERNAL_AUDIO_STATS["bytes"]; rms = core._INTERNAL_AUDIO_STATS["rms_max"]; fr = core._INTERNAL_AUDIO_STATS["frames"]
                    dur = b / 32000 if b else 0
                    diag_text = f"[内部音频诊断] 已接收 {b} 字节（约 {dur:.1f} 秒）｜帧数 {fr}｜最大 RMS {rms:.1f}（<50 可能为静音）"
                if diag_text and diag_text != self._last_diag_text:
                    self.diag_label.setText(diag_text)
                    self._last_diag_text = diag_text
                status_text = "正在实时识别…（转写与决策会逐句出现）"
            else:
                status_text = "🛑 已停止录音，正在生成最终纪要…（不再采集/识别新声音）"
        else:
            self.timer.stop()
            self.stop_btn.setVisible(False)
            self.new_btn.setVisible(True)
            if error:
                status_text = f"处理未能完成：{error}"
            else:
                status_text = "处理完成，可前往「决策追踪看板」或「会议详情」查看与维护。"
        if status_text != self._last_status_text:
            self.status_label.setText(status_text)
            self._last_status_text = status_text

    def activate(self):
        live = core._get_live_meeting()
        if live is not None:
            self.live_meeting_id = live.id
            self.mode = core.RT_STATE.get("mode")
            if live.processing_status == "进行中":
                self._enter_live_view()
            else:
                self._enter_live_view()
                self._tick()

    def deactivate(self):
        self.timer.stop()


# ---------------------------------------------------------------------------
# 会议管理页
# ---------------------------------------------------------------------------

class _MeetingListRow(QWidget):
    """会议历史列表的自定义行控件：左侧显示会议信息，右侧为删除按钮（仅秘书可见）。"""

    def __init__(self, meeting: dict, page: "MeetingListPage"):
        super().__init__(page)
        self.setObjectName("Row")
        self.meeting_id = meeting["id"]
        self.page = page
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(2)
        title = QLabel(f"#{meeting['id']} · {meeting['title']}")
        title.setStyleSheet("font-size:14px;font-weight:700;color:#0f172a;")
        title.setWordWrap(True)
        meta = QLabel(
            f"{meeting['created_at']} · {meeting['status']} · "
            f"跟踪任务 {meeting['action_count']} 项")
        meta.setObjectName("Hint")
        left.addWidget(title)
        left.addWidget(meta)
        layout.addLayout(left, 1)

        if core.can_edit():
            del_btn = QPushButton("删除")
            del_btn.setObjectName("GhostDanger")
            del_btn.setFixedSize(56, 26)
            del_btn.setToolTip("删除此会议及其转写、决策、任务和日志")
            del_btn.setCursor(Qt.PointingHandCursor)
            del_btn.clicked.connect(self._confirm_delete)
            layout.addWidget(del_btn, 0, Qt.AlignVCenter)

    def _confirm_delete(self):
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"确定要删除会议 #{self.meeting_id} 吗？\n\n该操作将同步删除其转写片段、决策、任务及操作日志，不可恢复。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.page._delete_meeting(self.meeting_id)


class MeetingListPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main = parent
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)
        t, s = page_header("会议管理", "创建新会议（上传音频），或查看/删除历史记录。实时转写在「实时流式处理」发起。")
        root.addWidget(t)
        root.addWidget(s)

        form = QGroupBox("创建会议")
        add_shadow(form)
        fl = QFormLayout(form)
        fl.setSpacing(12)
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("例如：供应链协同平台上线决策会")
        self.file_label = QLabel("尚未选择音频文件。")
        self.file_label.setObjectName("Hint")
        pick = QPushButton("选择音频文件")
        pick.setIcon(std_icon(QStyle.SP_DirOpenIcon))
        pick.clicked.connect(self._pick)
        self.file_path = None
        fl.addRow("会议标题", self.title_edit)
        fl.addRow("会议音频", self.file_label)
        fl.addRow("", pick)
        create_btn = QPushButton("创建会议")
        create_btn.setObjectName("PrimaryBtn")
        create_btn.clicked.connect(self._create)
        fl.addRow("", create_btn)
        root.addWidget(form)

        root.addWidget(QLabel("历史会议"))
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        root.addWidget(self.list_widget, 1)
        self.refresh()

    def _pick(self):
        path, _ = self.main.get_open_audio_path()
        if path:
            suffix = Path(path).suffix.lower()
            if suffix not in core.ALLOWED_SUFFIXES:
                show_error(self, "仅支持 MP3、WAV、M4A 格式。")
                return
            dest = core.UPLOAD_DIR / f"up_{os.urandom(5).hex()}{suffix}"
            dest.write_bytes(Path(path).read_bytes())
            self.file_path = str(dest)
            self.file_label.setText(f"已选择：{Path(path).name}")

    def _create(self):
        ok, msg, mid = core.create_meeting(self.title_edit.text(), self.file_path)
        if not ok:
            show_error(self, msg)
            return
        show_info(self, msg)
        self.title_edit.clear()
        self.file_label.setText("尚未选择音频文件。")
        self.file_path = None
        self.refresh()

    def _delete_meeting(self, meeting_id: int):
        ok, msg = core.delete_meeting(meeting_id)
        if not ok:
            show_error(self, msg)
        else:
            show_info(self, msg)
        self.refresh()

    def refresh(self):
        self.list_widget.clear()
        for m in load_meetings():
            item = QListWidgetItem()
            row = _MeetingListRow(m, self)
            item.setSizeHint(row.sizeHint())
            item.setData(Qt.UserRole, m["id"])
            self.list_widget.addItem(item)
            self.list_widget.setItemWidget(item, row)

    def activate(self):
        self.refresh()

    def deactivate(self):
        pass


# ---------------------------------------------------------------------------
# 会议处理页（准实时批量）
# ---------------------------------------------------------------------------

class ProcessingWorker(QThread):
    progress = Signal(int, int, str, str)
    finished = Signal()
    error = Signal(str)

    def __init__(self, meeting_id):
        super().__init__()
        self.meeting_id = meeting_id

    def run(self):
        try:
            with core.SessionLocal() as db:
                m = db.get(core.Meeting, self.meeting_id)
                if m is None:
                    return
                if m.processing_status == "已完成":
                    for seg in m.segments:
                        seg.displayed = False
                    m.processing_status = "待处理"
                    db.commit()
                core.prepare_meeting(db, m)
                segs = db.scalars(
                    core.select(core.TranscriptSegment)
                    .where(core.TranscriptSegment.meeting_id == self.meeting_id)
                    .order_by(core.TranscriptSegment.sequence)
                ).all()
                total = len(segs)
                revealed = []
                for i, seg in enumerate(segs, 1):
                    seg.displayed = True
                    db.commit()
                    revealed.append(seg)
                    transcript = "\n\n".join(f"[{s.start_time}-{s.end_time}] {s.text}" for s in revealed)
                    summary = "\n\n".join(f"- {s.segment_summary}" for s in revealed)
                    self.progress.emit(i, total, transcript, summary)
                    time.sleep(0.8)
                m.processing_status = "已完成"
                db.commit()
            self.finished.emit()
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}")


class ProcessingPage(QWidget):
    #: 配置摘要由后台线程算好后经信号回传（探测含网络超时，不能阻塞 UI）
    config_ready = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main = parent
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)
        t, s = page_header("会议处理", "对已创建的会议重新生成纪要（准实时批量处理）。新建并实时识别请使用「实时流式处理」。")
        root.addWidget(t)
        root.addWidget(s)

        self.combo = QComboBox()
        root.addWidget(QLabel("选择会议"))
        root.addWidget(self.combo)

        self.cfg_label = QLabel("")
        self.cfg_label.setObjectName("Hint")
        self.config_ready.connect(self.cfg_label.setText)
        root.addWidget(self.cfg_label)

        self.start_btn = QPushButton("开始准实时处理")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.setIcon(std_icon(QStyle.SP_MediaPlay))
        self.start_btn.clicked.connect(self._start)
        root.addWidget(self.start_btn)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.progress)
        self.progress_label = QLabel("")
        self.progress_label.setObjectName("Hint")
        root.addWidget(self.progress_label)

        box = QGroupBox("实时生成预览")
        add_shadow(box)
        bl = QVBoxLayout(box)
        transcript_caption = QLabel("转写全文")
        transcript_caption.setObjectName("Hint")
        bl.addWidget(transcript_caption)
        self.transcript_edit = QTextEdit()
        self.transcript_edit.setReadOnly(True)
        self.transcript_edit.setMinimumHeight(200)
        self.transcript_edit.setPlaceholderText("处理开始后，这里按片段逐条显示转写文本…")
        bl.addWidget(self.transcript_edit)
        summary_caption = QLabel("纪要摘要")
        summary_caption.setObjectName("Hint")
        bl.addWidget(summary_caption)
        self.summary_edit = QTextEdit()
        self.summary_edit.setReadOnly(True)
        self.summary_edit.setMaximumHeight(150)
        self.summary_edit.setPlaceholderText("处理开始后，这里逐段显示纪要摘要（按片段生成）。")
        bl.addWidget(self.summary_edit)
        root.addWidget(box)
        self.worker = None

    def refresh(self):
        self.combo.clear()
        for m in load_meetings():
            self.combo.addItem(f"#{m['id']} · {m['title']}（{m['status']}）", m["id"])
        # 配置摘要含本地模型探测（Ollama 未运行时要等网络超时），放到后台线程算
        self._refresh_config_async()

    def _refresh_config_async(self) -> None:
        import threading

        def _work() -> None:
            try:
                text = core.config_summary()
            except Exception:
                return
            if text:
                self.config_ready.emit(text)

        threading.Thread(target=_work, daemon=True, name="processing-config").start()

    def _start(self):
        if self.combo.count() == 0:
            show_error(self, "请先创建一场会议。")
            return
        mid = self.combo.currentData()
        if self.worker and self.worker.isRunning():
            show_error(self, "已有处理任务在运行，请等待完成。")
            return
        self.transcript_edit.clear()
        self.summary_edit.clear()
        self.progress.setValue(0)
        self.progress_label.setText("正在调用讯飞语音转写与星火大模型，请耐心等待（通常 1-5 分钟）…")
        self.worker = ProcessingWorker(mid)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, idx, total, transcript, summary):
        self.progress.setValue(int(idx / total * 100) if total else 0)
        self.progress_label.setText(f"已处理 {idx}/{total} 个会议片段")
        self.transcript_edit.setPlainText(transcript)
        self.summary_edit.setPlainText(summary)

    def _on_finished(self):
        self.progress.setValue(100)
        self.progress_label.setText("处理完成：纪要与决策事项已生成。可到「会议详情」进行确认和跟踪。")
        self.refresh()

    def _on_error(self, msg):
        self.progress_label.setText(f"处理失败：{msg}")
        show_error(self, f"准实时处理失败：{msg}")

    def activate(self):
        self.refresh()

    def deactivate(self):
        pass


# ---------------------------------------------------------------------------
# 会议详情页（编辑 / 导出）
# ---------------------------------------------------------------------------

class DetailPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main = parent
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)
        t, s = page_header("会议详情", "查看摘要、决策与待办，并维护负责人/截止/状态等跟踪信息（秘书可编辑）。")
        root.addWidget(t)
        root.addWidget(s)
        self.combo = QComboBox()
        root.addWidget(QLabel("选择会议"))
        root.addWidget(self.combo)
        self.body = QScrollArea()
        self.body.setWidgetResizable(True)
        self.body_widget = QWidget()
        self.body.setWidget(self.body_widget)
        root.addWidget(self.body, 1)
        self.combo.currentIndexChanged.connect(self.refresh_body)

    def refresh(self):
        cur = self.combo.currentData()
        # 重填下拉框时屏蔽信号，避免 clear()/setCurrentIndex() 各触发一次整页重建
        blocked = self.combo.blockSignals(True)
        try:
            self.combo.clear()
            for m in load_meetings():
                self.combo.addItem(f"#{m['id']} · {m['title']}（{m['status']}）", m["id"])
            if cur is not None:
                idx = self.combo.findData(cur)
                if idx >= 0:
                    self.combo.setCurrentIndex(idx)
        finally:
            self.combo.blockSignals(blocked)
        self.refresh_body()

    def _body_fingerprint(self, db, mid: int):
        """详情页数据指纹：内容没变时跳过整页重建（每次点击都重建是卡顿来源之一）。"""
        decisions = db.scalars(
            core.select(core.Decision).where(core.Decision.meeting_id == mid)
        ).all()
        actions = db.scalars(
            core.select(core.ActionItem)
            .join(core.Decision, core.Decision.id == core.ActionItem.decision_id)
            .where(core.Decision.meeting_id == mid)
        ).all()
        return (
            mid,
            tuple(sorted((d.id, bool(d.confirmed), d.content)
                         for d in decisions)),
            tuple(sorted((a.id, a.content, a.owner, a.department,
                          str(a.deadline), a.status, int(a.progress or 0))
                         for a in actions)),
        )

    def refresh_body(self):
        mid = self.combo.currentData()
        if mid is not None:
            try:
                with core.SessionLocal() as fdb:
                    fingerprint = self._body_fingerprint(fdb, mid)
            except Exception:
                fingerprint = None
            if (
                fingerprint is not None
                and fingerprint == getattr(self, "_fingerprint", None)
                and self.body_widget.findChildren(QWidget)
            ):
                return  # 内容未变：保留现有控件，避免重建 + 重绘
        else:
            fingerprint = None

        old = self.body.takeWidget()
        self.body_widget = QWidget()
        self.body.setWidget(self.body_widget)
        layout = QVBoxLayout(self.body_widget)
        layout.setSpacing(14)
        if old is not None:
            old.deleteLater()
        if mid is None:
            return
        with core.SessionLocal() as db:
            m = db.get(core.Meeting, mid)
            if m is None or m.processing_status != "已完成":
                layout.addWidget(QLabel("会议尚未完成处理。请先在「会议处理」中启动准实时处理。"))
                return
            decisions = db.scalars(core.select(core.Decision).where(core.Decision.meeting_id == mid)).all()
            actions = db.scalars(
                core.select(core.ActionItem)
                .join(core.Decision, core.Decision.id == core.ActionItem.decision_id)
                .where(core.Decision.meeting_id == mid)
            ).all()
            box = QGroupBox("管理层摘要")
            bl = QVBoxLayout(box)
            summary_text = (m.summary or "").strip()
            summary_label = QLabel(
                summary_text or "本次会议暂无摘要（可在「会议处理」重新生成，或由秘书补写）。")
            if not summary_text:
                summary_label.setObjectName("Hint")
            summary_label.setWordWrap(True)
            summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            bl.addWidget(summary_label)
            layout.addWidget(box)

            # 上次会议回顾：跨会议追踪的入口（开题报告研究内容 3）
            # 在本次会议详情里直接呈现上一场会议的待办落实情况，
            # 对应报告目标「在下一次会议中自动回顾上次的待办进度」。
            review = core.build_review_report(db, mid)
            if review.total:
                rbox = QGroupBox("上次会议回顾 · 待办落实进度")
                rl = QVBoxLayout(rbox)
                rl.addWidget(QLabel(
                    f"上一次会议：{review.previous_meeting_title}"
                    f"（#{review.previous_meeting_id}），共 {review.total} 项待办"
                ))
                brief = QTextEdit()
                brief.setReadOnly(True)
                brief.setPlainText(review.text)
                # 33 项待办全铺开会把整页挤满，固定高度 + 内部滚动更好翻
                brief.setMaximumHeight(170)
                rl.addWidget(brief)
                layout.addWidget(rbox)

            # 决策：表格渲染（原来每条决策建 label+按钮，33 条就 200+ 控件，滚动卡）
            box = QGroupBox(f"决策结论与原文依据（{len(decisions)} 条）")
            bl = QVBoxLayout(box)
            decision_table = QTableWidget(len(decisions), 3)
            decision_table.setHorizontalHeaderLabels(["状态", "决策结论", "原文依据"])
            decision_table.verticalHeader().setVisible(False)
            decision_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            decision_table.setSelectionBehavior(QAbstractItemView.SelectRows)
            decision_table.setWordWrap(True)
            decision_table.setAlternatingRowColors(True)
            decision_table.verticalHeader().setDefaultSectionSize(36)
            decision_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
            decision_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
            decision_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
            for row_index, d in enumerate(decisions):
                status = "已确认" if d.confirmed else "待高管确认"
                decision_table.setItem(
                    row_index, 0,
                    table_item(status, "#047857" if d.confirmed else "#b45309"))
                decision_table.setItem(row_index, 1, table_item(d.content))
                decision_table.setItem(row_index, 2, table_item(d.source_text))
            decision_table.setFixedHeight(min(340, 38 + 38 * max(1, len(decisions))))
            if decisions and core.can_confirm():
                decision_table.setToolTip("双击一行可切换「确认 / 取消确认」")
                decision_table.cellDoubleClicked.connect(
                    lambda row, _col: self._toggle_decision(decisions[row].id))
            bl.addWidget(decision_table)
            layout.addWidget(box)

            # 待办：表格渲染，双击弹窗编辑（原来每张卡片 12 个表单控件 × 33 张）
            editable = core.can_edit()
            box = QGroupBox(f"待办事项（{len(actions)} 条）")
            bl = QVBoxLayout(box)
            action_table = QTableWidget(len(actions), 7)
            action_table.setHorizontalHeaderLabels(
                ["状态", "任务", "负责人", "部门", "截止", "进度", "优先级"])
            action_table.verticalHeader().setVisible(False)
            action_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            action_table.setSelectionBehavior(QAbstractItemView.SelectRows)
            action_table.setWordWrap(True)
            action_table.setAlternatingRowColors(True)
            action_table.verticalHeader().setDefaultSectionSize(36)
            for column in range(7):
                action_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
            action_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
            for row_index, a in enumerate(actions):
                status = core.effective_status(a)
                action_table.setItem(row_index, 0, table_item(
                    status,
                    {"已完成": "#047857", "已逾期": "#dc2626",
                     "进行中": "#2563eb", "待确认": "#b45309"}.get(status)))
                action_table.setItem(row_index, 1, table_item(a.content))
                action_table.setItem(row_index, 2, table_item(a.owner))
                action_table.setItem(row_index, 3, table_item(a.department))
                action_table.setItem(row_index, 4, table_item(str(a.deadline or "未设")))
                action_table.setItem(row_index, 5, table_item(f"{int(a.progress or 0)}%"))
                action_table.setItem(row_index, 6, table_item(a.priority))
            action_table.setFixedHeight(min(380, 38 + 38 * max(1, len(actions))))
            if actions and editable:
                action_table.setToolTip("双击一行编辑该待办（含删除）")
                action_table.cellDoubleClicked.connect(
                    lambda row, _col: self._edit_action(actions[row]))
            bl.addWidget(action_table)
            layout.addWidget(box)

            if editable:
                add_box = QGroupBox("新增任务")
                fl = QFormLayout(add_box)
                self.new_content = QLineEdit()
                self.new_owner = QLineEdit()
                self.new_dept = QLineEdit()
                self.new_deadline = QDateEdit(QDate.currentDate().addDays(7))
                self.new_category = QComboBox()
                self.new_category.addItems(["执行", "战略", "预算", "项目", "风险", "人事"])
                self.new_priority = QComboBox()
                self.new_priority.addItems(["高", "中", "低"])
                self.new_priority.setCurrentIndex(1)
                self.new_risk = QComboBox()
                self.new_risk.addItems(["高", "中", "低"])
                self.new_risk.setCurrentIndex(2)
                fl.addRow("内容", self.new_content)
                fl.addRow("负责人", self.new_owner)
                fl.addRow("责任部门", self.new_dept)
                fl.addRow("截止日期", self.new_deadline)
                fl.addRow("类型", self.new_category)
                fl.addRow("优先级", self.new_priority)
                fl.addRow("风险", self.new_risk)
                add_btn = QPushButton("新增任务")
                add_btn.setObjectName("PrimaryBtn")
                add_btn.clicked.connect(lambda _=False: self._add_action(mid))
                fl.addRow("", add_btn)
                layout.addWidget(add_box)

            box = QGroupBox("转写全文（含说话人）")
            bl = QVBoxLayout(box)
            seg_rows = core.list_segments(db, mid)
            if seg_rows:
                # 说话人面板：把匿名编号的语句数汇总出来，便于核对「这个编号是谁」
                counts: dict[str, int] = {}
                for row in seg_rows:
                    key = (row.speaker or "未标注").strip() or "未标注"
                    counts[key] = counts.get(key, 0) + 1
                bl.addWidget(QLabel(
                    "参会说话人：" + "、".join(f"{k}（{v} 句）" for k, v in counts.items())
                ))
                area = QTextEdit()
                area.setReadOnly(True)
                area.setMinimumHeight(180)
                area.setPlainText(core.render_transcript(core.segments_to_payloads(seg_rows)))
                bl.addWidget(area)
            else:
                bl.addWidget(QLabel("本次会议没有转写片段。"))
            layout.addWidget(box)

            box = QGroupBox("操作历史")
            bl = QVBoxLayout(box)
            dlogs = db.scalars(
                core.select(core.DecisionLog)
                .join(core.Decision, core.Decision.id == core.DecisionLog.decision_id)
                .where(core.Decision.meeting_id == mid)
                .order_by(core.DecisionLog.created_at.desc())
            ).all()
            alogs = db.scalars(
                core.select(core.ActionLog)
                .join(core.ActionItem, core.ActionItem.id == core.ActionLog.action_id)
                .join(core.Decision, core.Decision.id == core.ActionItem.decision_id)
                .where(core.Decision.meeting_id == mid)
                .order_by(core.ActionLog.created_at.desc())
            ).all()
            log_lines = [
                f"{lg.created_at.strftime('%Y-%m-%d %H:%M')} · {lg.operation}：{lg.detail}"
                for lg in list(dlogs) + list(alogs)
            ]
            if log_lines:
                # 91 条历史原来各建一个 QLabel，滚动时重绘极慢；合成一个只读文本框
                log_area = QTextEdit()
                log_area.setReadOnly(True)
                log_area.setMinimumHeight(120)
                log_area.setPlainText("\n".join(log_lines))
                bl.addWidget(log_area)
            else:
                bl.addWidget(QLabel("暂无操作历史。"))
            layout.addWidget(box)

            export_btn = QPushButton("下载 Word 会议纪要")
            export_btn.setObjectName("PrimaryBtn")
            export_btn.setIcon(std_icon(QStyle.SP_DialogSaveButton))
            export_btn.clicked.connect(lambda _=False: self._export(mid))
            layout.addWidget(export_btn)
        layout.addStretch(1)
        self._fingerprint = fingerprint  # 记录本次渲染的数据指纹，下次未变则跳过重建

    def _toggle_decision(self, decision_id):
        with core.SessionLocal() as db:
            d = db.get(core.Decision, decision_id)
            if d:
                d.confirmed = not d.confirmed
                core.log_decision_change(db, d, "人工确认" if d.confirmed else "取消确认",
                                         f"决策状态变更为：{'已确认' if d.confirmed else '待确认'}。")
                db.commit()
        self.refresh_body()

    def _save_action(self, aid, content, owner, dept, deadline, status, category, priority, risk, progress, impact, next_report):
        with core.SessionLocal() as db:
            a = db.get(core.ActionItem, aid)
            if not a:
                return
            before = f"负责人={a.owner}；部门={a.department}；截止={a.deadline}；状态={a.status}；优先级={a.priority}；进度={a.progress}%"
            a.content = content.strip()
            a.owner = owner.strip() or "未指定"
            a.department = dept.strip() or "未指定"
            a.deadline = deadline
            a.status = status
            a.category = category
            a.priority = priority
            a.risk_level = risk
            a.progress = progress
            a.impact_amount = impact or None
            a.next_report_at = next_report
            core.log_change(db, a, "人工更新",
                            f"修改前：{before}。修改后：负责人={a.owner}；部门={a.department}；截止={a.deadline}；状态={a.status}；优先级={a.priority}；进度={a.progress}%")
            db.commit()
        show_info(self, "已保存并记录操作历史。")
        self.refresh_body()

    def _delete_action(self, aid):
        with core.SessionLocal() as db:
            a = db.get(core.ActionItem, aid)
            if a:
                core.log_change(db, a, "人工删除", "在会议详情中手动删除。")
                db.delete(a)
                db.commit()
        self.refresh_body()

    def _add_action(self, meeting_id):
        content = self.new_content.text().strip()
        if not content:
            show_error(self, "新任务内容不能为空。")
            return
        with core.SessionLocal() as db:
            m = db.get(core.Meeting, meeting_id)
            decisions = db.scalars(core.select(core.Decision).where(core.Decision.meeting_id == meeting_id)).all()
            linked = decisions[0] if decisions else None
            if linked is None:
                linked = core.Decision(meeting_id=meeting_id, content="人工补录的待办事项", source_text="会议后人工补录。", confirmed=False)
                db.add(linked)
                db.flush()
                core.log_decision_change(db, linked, "人工新增", "为人工补录任务创建关联决策。")
            a = core.ActionItem(
                decision_id=linked.id, content=content,
                owner=self.new_owner.text().strip() or "未指定",
                department=self.new_dept.text().strip() or "未指定",
                deadline=self.new_deadline.date().toPython(),
                next_report_at=self.new_deadline.date().toPython(),
                category=self.new_category.currentText(), priority=self.new_priority.currentText(),
                risk_level=self.new_risk.currentText(), status="待确认",
            )
            db.add(a)
            db.flush()
            core.log_change(db, a, "人工新增", "用户手动新增了一条待办任务。")
            db.commit()
        show_info(self, "新任务已创建。")
        self.refresh_body()

    def _edit_action(self, action):
        """双击待办表格行：弹窗编辑/删除（避免详情页堆积大量表单控件导致滚动卡顿）。"""
        if not core.can_edit():
            return
        # 表格里的 action 来自已关闭的会话，重新取一份快照，避免 DetachedInstanceError
        with core.SessionLocal() as db:
            fresh = db.get(core.ActionItem, action.id)
            if fresh is None:
                return
            snapshot = {
                "content": fresh.content, "owner": fresh.owner, "department": fresh.department,
                "deadline": fresh.deadline, "status": fresh.status, "category": fresh.category,
                "priority": fresh.priority, "risk_level": fresh.risk_level,
                "progress": fresh.progress or 0, "impact_amount": fresh.impact_amount or 0,
                "next_report_at": fresh.next_report_at,
            }
        dialog = QDialog(self)
        dialog.setWindowTitle(f"编辑待办 #{action.id}")
        form = QFormLayout(dialog)
        content = QLineEdit(snapshot["content"])
        owner = QLineEdit(snapshot["owner"])
        dept = QLineEdit(snapshot["department"])
        deadline = QDateEdit(py_to_qdate(snapshot["deadline"] or date.today()))
        status_c = QComboBox()
        status_c.addItems([s for s in core.STATUSES if s != "已逾期"])
        status_c.setCurrentText(snapshot["status"] if snapshot["status"] in ["待确认", "进行中", "已完成"] else "进行中")
        category = QComboBox()
        category.addItems(["执行", "战略", "预算", "项目", "风险", "人事"])
        category.setCurrentText(snapshot["category"] if snapshot["category"] in ["执行", "战略", "预算", "项目", "风险", "人事"] else "执行")
        priority = QComboBox()
        priority.addItems(["高", "中", "低"])
        priority.setCurrentText(snapshot["priority"] if snapshot["priority"] in ["高", "中", "低"] else "中")
        risk = QComboBox()
        risk.addItems(["高", "中", "低"])
        risk.setCurrentText(snapshot["risk_level"] if snapshot["risk_level"] in ["高", "中", "低"] else "低")
        progress = QSpinBox()
        progress.setRange(0, 100)
        progress.setValue(max(0, min(100, int(snapshot["progress"]))))
        impact = QSpinBox()
        impact.setRange(0, 100000000)
        impact.setSingleStep(10000)
        impact.setValue(int(snapshot["impact_amount"]))
        next_report = QDateEdit(py_to_qdate(snapshot["next_report_at"] or (snapshot["deadline"] or date.today())))
        for label, widget in (
            ("内容", content), ("负责人", owner), ("部门", dept), ("截止", deadline),
            ("状态", status_c), ("类型", category), ("优先级", priority), ("风险", risk),
            ("进度", progress), ("影响金额", impact), ("下次汇报", next_report),
        ):
            form.addRow(label, widget)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        localize_dialog_buttons(buttons)
        delete_btn = QPushButton("删除此任务")
        delete_btn.setObjectName("StopBtn")
        form.addRow(buttons)
        form.addRow(delete_btn)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        delete_btn.clicked.connect(lambda: (dialog.reject(), self._delete_action(action.id)))
        if dialog.exec() != QDialog.Accepted:
            return
        self._save_action(
            action.id, content.text(), owner.text(), dept.text(),
            deadline.date().toPython(), status_c.currentText(), category.currentText(),
            priority.currentText(), risk.currentText(), progress.value(), impact.value(),
            next_report.date().toPython(),
        )

    def _export(self, meeting_id):
        with core.SessionLocal() as db:
            m = db.get(core.Meeting, meeting_id)
            decisions = db.scalars(core.select(core.Decision).where(core.Decision.meeting_id == meeting_id)).all()
            actions = db.scalars(
                core.select(core.ActionItem)
                .join(core.Decision, core.Decision.id == core.ActionItem.decision_id)
                .where(core.Decision.meeting_id == meeting_id)
            ).all()
            data = core.export_docx(m, decisions, actions)
        path, _ = self.main.get_save_docx_path(m.title)
        if path:
            Path(path).write_bytes(data)
            show_info(self, f"已导出到：{path}")

    def activate(self):
        self.refresh()

    def deactivate(self):
        pass


# ---------------------------------------------------------------------------
# 决策知识库（跨会议追踪 · 开题报告研究内容 3）
# ---------------------------------------------------------------------------

class KnowledgePage(QWidget):
    """跨会议决策知识库：检索历史决策/待办，并做结论溯源。

    对应开题报告「三、研究内容 3. 跨会议追踪与决策知识库」：
    会议产生的决策与待办沉淀为可检索的知识库，任一待办都能逐级回溯到
    来源会议 → 原始转写片段 → 说话人，实现「可查询、可追溯」。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main = parent
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)
        t, s = page_header(
            "决策知识库",
            "跨会议检索历史决策与待办，并可逐级回溯到来源会议、原始转写片段与说话人。",
        )
        root.addWidget(t)
        root.addWidget(s)

        # 检索条
        search_box = HoverCard()
        sb = QHBoxLayout(search_box)
        sb.setContentsMargins(16, 12, 16, 12)
        sb.setSpacing(10)
        sb.addWidget(QLabel("关键词"))
        self.kw_edit = QLineEdit()
        self.kw_edit.setPlaceholderText("如：供应商 / 投标 / 预算")
        self.kw_edit.returnPressed.connect(self.refresh)
        sb.addWidget(self.kw_edit, 1)

        sb.addWidget(QLabel("负责人"))
        self.owner_combo = QComboBox()
        self.owner_combo.setMinimumWidth(120)
        sb.addWidget(self.owner_combo)

        sb.addWidget(QLabel("起始日"))
        self.since_edit = QDateEdit()
        self.since_edit.setCalendarPopup(True)
        self.since_edit.setDisplayFormat("yyyy-MM-dd")
        self.since_edit.setDate(QDate.currentDate().addMonths(-6))
        sb.addWidget(self.since_edit)

        self.search_btn = QPushButton("检索")
        self.search_btn.setObjectName("Primary")
        self.search_btn.clicked.connect(self.refresh)
        sb.addWidget(self.search_btn)

        reset_btn = QPushButton("重置")
        reset_btn.clicked.connect(self._reset)
        sb.addWidget(reset_btn)

        # 相似决议：以关键词为查询，检索跨会议重复 / 延续议题
        self.similar_btn = QPushButton("相似决议")
        self.similar_btn.setToolTip(
            "以「任务核心」检索历史库，提示跨会议的重复或延续议题（人工核对，不自动判决）"
        )
        self.similar_btn.clicked.connect(self._show_similar)
        sb.addWidget(self.similar_btn)
        root.addWidget(search_box)

        # 结果区（左：决策列表 / 右：溯源详情）
        body = QHBoxLayout()
        body.setSpacing(14)

        left = QVBoxLayout()
        left.setSpacing(8)
        self.result_label = QLabel("")
        self.result_label.setObjectName("Hint")
        self.result_label.setWordWrap(True)
        left.addWidget(self.result_label)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["决策结论", "负责人", "截止", "来源会议"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_select)
        left.addWidget(self.table, 1)
        body.addLayout(left, 3)

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(QLabel("结论溯源"))
        self.trace_box = QTextEdit()
        self.trace_box.setReadOnly(True)
        self.trace_box.setPlaceholderText("在上表中选择一条待办，这里会显示它的完整来源链路。")
        right.addWidget(self.trace_box, 1)
        body.addLayout(right, 2)
        root.addLayout(body, 1)

        self._rows: list[dict] = []

    # -- 数据 --

    def _reload_owners(self):
        """刷新负责人下拉项（跨会议聚合出的人员集合）。"""
        current = self.owner_combo.currentText()
        self.owner_combo.blockSignals(True)
        self.owner_combo.clear()
        self.owner_combo.addItem("全部")
        with core.SessionLocal() as db:
            for owner in core.list_owners(db):
                if owner and owner != "未指定":
                    self.owner_combo.addItem(owner)
        idx = self.owner_combo.findText(current)
        self.owner_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.owner_combo.blockSignals(False)

    def _reset(self):
        self.kw_edit.clear()
        self.owner_combo.setCurrentIndex(0)
        self.since_edit.setDate(QDate.currentDate().addMonths(-6))
        self.refresh()

    def _show_similar(self):
        """以当前选中行（优先）或关键词为查询，弹出相似历史决议。

        选中行优先：用户通常先在某条待办上点选、再看它是否与历史议题重复；
        未选中时退回关键词输入框，避免空查询。

        注意必须用 ``selectionModel().hasSelection()`` 判断，不能用
        ``currentRow() >= 0``——后者在清除选中后仍保留旧行号，会导致
        用「上一次选中的内容」发起查询。
        """
        query = ""
        if self.table.selectionModel() is not None and self.table.selectionModel().hasSelection():
            idx = self.table.currentRow()
            if 0 <= idx < len(self._rows):
                query = self._rows[idx]["content"]
                if query == "—":
                    query = ""
        if not query:
            query = self.kw_edit.text().strip()
        if not query:
            QMessageBox.information(
                self, "相似决议",
                "请先在结果表中选中一条待办，或在「关键词」中输入要检索的决议内容。",
            )
            return
        SimilarDecisionsDialog(query, core.SessionLocal, self).exec()

    def refresh(self):
        self._reload_owners()
        keyword = self.kw_edit.text().strip()
        owner = self.owner_combo.currentText()
        owner = "" if owner in ("全部", "") else owner
        since = self.since_edit.date().toPython()

        with core.SessionLocal() as db:
            actions = core.search_actions(db, keyword=keyword, owner=owner, limit=300)
            # search_actions 返回的是普通字典（便于跨层传递），字段为
            # action_id / content / owner / deadline / status / decision_id。
            # 会议信息需经 decision_id 反查，用于展示来源会议与时间过滤。
            decision_ids = [a.get("decision_id") for a in actions if a.get("decision_id")]
            decisions = {}
            if decision_ids:
                for d in db.scalars(
                    core.select(core.Decision).where(core.Decision.id.in_(decision_ids))
                ).all():
                    decisions[d.id] = d
            meetings = {m.id: m for m in db.scalars(core.select(core.Meeting)).all()}

        rows: list[dict] = []
        for a in actions:
            decision = decisions.get(a.get("decision_id"))
            meeting = meetings.get(decision.meeting_id) if decision else None
            created = (meeting.created_at.date() if meeting and meeting.created_at else None)
            if created and created < since:
                continue
            deadline = a.get("deadline")
            if isinstance(deadline, date):
                deadline = deadline.isoformat()
            rows.append({
                "id": a.get("action_id"),
                "content": a.get("content") or "—",
                "owner": a.get("owner") or "未指定",
                "deadline": deadline or "—",
                "status": a.get("status") or "—",
                "meeting": (meeting.title if meeting else "—"),
                "meeting_id": (meeting.id if meeting else None),
            })
        self._rows = rows

        self.table.setRowCount(0)
        for row in rows:
            r = self.table.rowCount()
            self.table.insertRow(r)
            flag = ""
            self.table.setItem(r, 0, QTableWidgetItem(flag + row["content"]))
            self.table.setItem(r, 1, QTableWidgetItem(row["owner"]))
            self.table.setItem(r, 2, QTableWidgetItem(row["deadline"]))
            self.table.setItem(r, 3, QTableWidgetItem(row["meeting"]))
        self.table.resizeColumnsToContents()

        cross = len({row["meeting_id"] for row in rows})
        self.result_label.setText(
            f"命中 {len(rows)} 条待办，覆盖 {cross} 场会议"
            + ("（已按关键词/负责人/起始日过滤）" if (keyword or owner) else "")
        )
        if not rows:
            self.trace_box.setPlainText("没有命中的记录。可放宽关键词或时间范围后重试。")

    def _on_select(self):
        idx = self.table.currentRow()
        if idx < 0 or idx >= len(self._rows):
            return
        row = self._rows[idx]
        with core.SessionLocal() as db:
            trace = core.trace_action(db, row["id"])
        if trace is None:
            self.trace_box.setPlainText("未找到该待办的来源链路（可能已被删除）。")
            return
        lines = [
            f"待办：{row['content']}",
            f"负责人：{row['owner']}    截止：{row['deadline']}    状态：{row['status']}",
            "",
            "— 来源链路 —",
            f"来源会议：{trace.meeting_title}（#{trace.meeting_id}）",
            f"原始转写：{trace.source_text or '—'}",
            f"说话人：{trace.speaker or '—'}    出现时间：{trace.start_time or '—'}",
            f"所属决策：{trace.decision_content or '—'}",
            f"决策是否已确认：{'是' if trace.decision_confirmed else '否'}",
            f"抽取来源：{trace.extractor or '—'}",
        ]
        self.trace_box.setPlainText("\n".join(lines))

    def deactivate(self):
        pass


# ---------------------------------------------------------------------------
# 决策追踪看板
# ---------------------------------------------------------------------------

class DashboardPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main = parent
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)
        t, s = page_header("决策追踪看板", "已逾期由系统根据截止日期自动计算；其他状态由人工确认与维护。")
        root.addWidget(t)
        root.addWidget(s)

        # 概览指标（横向滚动，窄屏可滑动）
        self.overview_scroll = QScrollArea()
        self.overview_scroll.setWidgetResizable(True)
        self.overview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.overview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.overview_inner = QWidget()
        self.overview = QHBoxLayout(self.overview_inner)
        self.overview.setContentsMargins(0, 0, 0, 0)
        self.overview.setSpacing(14)
        self.overview_scroll.setWidget(self.overview_inner)
        self.overview_scroll.setFixedHeight(96)
        root.addWidget(self.overview_scroll, 0)

        # 高管专属：待我确认决策（终审权）
        self.pending_group = QGroupBox("待我确认决策 · 高管终审权")
        self.pending_group.setObjectName("PendingGroup")
        pg_layout = QVBoxLayout(self.pending_group)
        self.pending_scroll = QScrollArea()
        self.pending_scroll.setWidgetResizable(True)
        self.pending_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.pending_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pending_inner = QWidget()
        self.pending_area = QHBoxLayout(self.pending_inner)
        self.pending_area.setContentsMargins(0, 0, 0, 0)
        self.pending_area.setSpacing(14)
        self.pending_scroll.setWidget(self.pending_inner)
        pg_layout.addWidget(self.pending_scroll)
        root.addWidget(self.pending_group, 0)

        self.warn_label = QLabel("")
        self.warn_label.setObjectName("Hint")
        self.warn_label.setWordWrap(True)
        root.addWidget(self.warn_label)

        # 趋势图
        self.chart_area = QHBoxLayout()
        self.chart_area.setSpacing(14)
        root.addLayout(self.chart_area)

        # 状态分组（横向滚动）
        self.status_scroll = QScrollArea()
        self.status_scroll.setWidgetResizable(True)
        self.status_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.status_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.status_inner = QWidget()
        self.status_area = QHBoxLayout(self.status_inner)
        self.status_area.setContentsMargins(0, 0, 0, 0)
        self.status_area.setSpacing(14)
        self.status_scroll.setWidget(self.status_inner)
        root.addWidget(self.status_scroll, 1)

    def _metric_box(self, title, value, icon_sp=None, accent: str = "#2563eb") -> HoverCard:
        """指标卡：左侧色块图标 + 右侧「标题 / 数值」，高度固定，保证一行对齐。"""
        card = HoverCard()
        card.setMinimumWidth(156)
        card.setFixedHeight(80)
        ly = QHBoxLayout(card)
        ly.setContentsMargins(14, 10, 14, 10)
        ly.setSpacing(10)
        if icon_sp is not None:
            chip = QLabel()
            chip.setFixedSize(34, 34)
            chip.setAlignment(Qt.AlignCenter)
            chip.setPixmap(std_icon(icon_sp).pixmap(18, 18))
            chip.setStyleSheet(
                f"QLabel {{ background:{tint(accent, 0.12)}; border-radius:9px; }}")
            ly.addWidget(chip)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        title_lab = QLabel(title)
        title_lab.setObjectName("MetricTitle")
        val_lab = QLabel(str(value))
        val_lab.setObjectName("MetricValue")
        val_lab.setStyleSheet(f"color:{accent};")
        texts.addWidget(title_lab)
        texts.addWidget(val_lab)
        ly.addLayout(texts, 1)
        return card

    def _render_pending(self, decisions, meetings):
        """高管专属：渲染待确认决策列表；秘书或无待办时隐藏该区。"""
        # 清空旧内容
        while self.pending_area.count():
            item = self.pending_area.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not core.can_confirm():
            self.pending_group.setVisible(False)
            return

        self.pending_group.setVisible(True)
        title_by_id = {m.id: m.title for m in meetings}
        pending = [d for d in decisions if not d.confirmed]
        if not pending:
            label = QLabel("暂无待确认决策，所有决策均已由您终审。")
            label.setObjectName("ApprovedTitle")
            self.pending_area.addWidget(label)
            return

        for d in pending:
            card = HoverCard()
            card.setMinimumWidth(260)
            cl = QVBoxLayout(card)
            cl.setSpacing(6)
            head = QLabel(f"会议：{title_by_id.get(d.meeting_id, d.meeting_id)}")
            head.setObjectName("PendingTitle")
            cl.addWidget(head)
            cl.addWidget(QLabel(d.content))
            cl.addWidget(QLabel(f"原文依据：{d.source_text}"))
            btn = QPushButton("确认此决策")
            btn.setObjectName("ApproveBtn")
            btn.setIcon(std_icon(QStyle.SP_DialogApplyButton))
            btn.clicked.connect(lambda _=False, did=d.id: self._confirm_decision(did))
            cl.addWidget(btn)
            self.pending_area.addWidget(card)

    def _confirm_decision(self, decision_id):
        """高管在面板上一键确认决策（终审）。"""
        with core.SessionLocal() as db:
            d = db.get(core.Decision, decision_id)
            if d and not d.confirmed:
                d.confirmed = True
                core.log_decision_change(db, d, "高管终审确认", "高管在决策追踪看板确认了该决策。")
                db.commit()
        self.refresh()

    def refresh(self):
        live = core._get_live_meeting()
        with core.SessionLocal() as db:
            actions = db.scalars(core.select(core.ActionItem).order_by(core.ActionItem.updated_at.desc())).all()
            decisions = db.scalars(core.select(core.Decision)).all()
            meetings = db.scalars(core.select(core.Meeting)).all()

        # 数据指纹：内容没变就跳过整页重建（趋势图/状态分组重建很贵）
        fingerprint = (
            date.today().isoformat(),
            getattr(live, "id", None),
            getattr(live, "processing_status", None),
            tuple(sorted((m.id, m.processing_status) for m in meetings)),
            tuple(sorted((d.id, bool(d.confirmed), d.content) for d in decisions)),
            tuple(sorted(
                (a.id, core.effective_status(a), a.owner, a.department, str(a.deadline),
                 int(a.progress or 0), a.priority, a.risk_level, int(a.impact_amount or 0),
                 str(a.updated_at))
                for a in actions
            )),
        )
        if fingerprint == getattr(self, "_fingerprint", None) and self.overview.count():
            return
        self._fingerprint = fingerprint

        # 概览
        while self.overview.count():
            item = self.overview.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if live is not None and live.processing_status == "进行中":
            self.warn_label.setText(f"实时处理中：{live.title}（看板同步刷新）")
        else:
            self.warn_label.setText("")
        buckets = {s: [] for s in core.STATUSES}
        for a in actions:
            buckets[core.effective_status(a)].append(a)
        high_priority = [a for a in actions if a.priority == "高" and core.effective_status(a) != "已完成"]
        high_risk = [a for a in actions if a.risk_level == "高" and core.effective_status(a) != "已完成"]
        total_impact = sum(a.impact_amount or 0 for a in actions)
        confirmed = sum(1 for d in decisions if d.confirmed)
        pending = sum(1 for d in decisions if not d.confirmed)
        self.overview.addWidget(self._metric_box("待确认决策", pending, QStyle.SP_MessageBoxQuestion, "#d97706"))
        self.overview.addWidget(self._metric_box("已确认决策", f"{confirmed}/{len(decisions)}", QStyle.SP_DialogApplyButton, "#16a34a"))
        self.overview.addWidget(self._metric_box("未完成高优任务", len(high_priority), QStyle.SP_ArrowUp, "#dc2626"))
        self.overview.addWidget(self._metric_box("未关闭高风险事项", len(high_risk), QStyle.SP_MessageBoxWarning, "#ea580c"))
        self.overview.addWidget(self._metric_box("关联金额", core.format_amount(total_impact) if total_impact else "未填写", QStyle.SP_DialogSaveButton, "#2563eb"))
        self.overview.addStretch(1)

        # 高管专属：待我确认决策（终审权）
        self._render_pending(decisions, meetings)

        # 预警
        today = date.today()
        overdue = [a for a in actions if core.effective_status(a) == "已逾期"]
        upcoming = [a for a in actions if a.deadline and a.deadline > today
                    and (a.deadline - today).days <= 3 and core.effective_status(a) != "已完成"]
        warns = []
        if overdue:
            warns.append(f"逾期事项（{len(overdue)} 项）：" + "；".join(dict.fromkeys(a.content for a in overdue)))
        if upcoming:
            warns.append(f"即将到期（3 天内，{len(upcoming)} 项）：" + "；".join(dict.fromkeys(a.content for a in upcoming)))
        self.warn_label.setText("\n".join(warns))

        # 趋势图
        while self.chart_area.count():
            item = self.chart_area.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        try:
            day_total, day_done = defaultdict(int), defaultdict(int)
            for a in actions:
                d = a.updated_at.date().isoformat()
                day_total[d] += 1
                if a.status == "已完成":
                    day_done[d] += 1
            trend = sorted(day_total.keys())
            if trend:
                bar_set = QBarSet("新增任务")
                bar_set.setColor(QColor("#2563eb"))
                bar_set.setBorderColor(QColor("#2563eb"))
                line_series = QLineSeries()
                line_series.setName("完成率(%)")
                line_pen = line_series.pen()
                line_pen.setColor(QColor("#f59e0b"))
                line_pen.setWidthF(2.4)
                line_series.setPen(line_pen)
                for d in trend:
                    rate = round(day_done[d] / day_total[d] * 100) if day_total[d] else 0
                    bar_set.append(day_total[d])
                    line_series.append(trend.index(d), rate)
                bar_series = QBarSeries()
                bar_series.append(bar_set)
                chart = QChart()
                chart.setBackgroundVisible(False)
                chart.setTitleBrush(QColor("#0f172a"))
                chart.setMargins(QMargins(0, 0, 0, 0))
                chart.legend().setLabelColor(QColor("#64748b"))
                chart.addSeries(bar_series)
                chart.addSeries(line_series)
                axis_x = QCategoryAxis()
                axis_x.setLabelsColor(QColor("#64748b"))
                axis_x.setGridLineColor(QColor("#e2e8f0"))
                for i, d in enumerate(trend):
                    axis_x.append(d, i)
                chart.addAxis(axis_x, Qt.AlignBottom)
                bar_series.attachAxis(axis_x)
                line_series.attachAxis(axis_x)
                axis_y = QValueAxis()
                axis_y.setTitleText("新增任务")
                axis_y.setLabelsColor(QColor("#64748b"))
                axis_y.setGridLineColor(QColor("#eef2f7"))
                axis_y.setTitleBrush(QColor("#64748b"))
                chart.addAxis(axis_y, Qt.AlignLeft)
                bar_series.attachAxis(axis_y)
                axis_y2 = QValueAxis()
                axis_y2.setRange(0, 100)
                axis_y2.setTitleText("完成率(%)")
                axis_y2.setLabelsColor(QColor("#b45309"))
                axis_y2.setTitleBrush(QColor("#b45309"))
                chart.addAxis(axis_y2, Qt.AlignRight)
                line_series.attachAxis(axis_y2)
                chart.setTitle("决策落地趋势")
                view = QChartView(chart)
                view.setMinimumHeight(196)
                card = HoverCard()
                cl = QVBoxLayout(card)
                cl.setContentsMargins(8, 8, 8, 8)
                cl.addWidget(view)
                card.setMinimumHeight(212)
                self.chart_area.addWidget(card)
        except Exception as e:
            self.chart_area.addWidget(QLabel(f"趋势图不可用：{e}"))

        # 状态分组
        while self.status_area.count():
            item = self.status_area.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for status in core.STATUSES:
            box = QGroupBox(status)
            box.setMinimumWidth(200)
            outer = QVBoxLayout(box)
            outer.setContentsMargins(10, 12, 10, 10)
            outer.setSpacing(8)
            count = QLabel(f"{len(buckets[status])} 项")
            count.setObjectName("Hint")
            outer.addWidget(count)
            inner = QWidget()
            inner.setStyleSheet("background: transparent;")
            col = QVBoxLayout(inner)
            col.setContentsMargins(0, 0, 6, 0)
            col.setSpacing(8)
            for a in buckets[status]:
                col.addWidget(self._action_card(a))
            col.addStretch(1)
            # 单列可滚动：待确认动辄几十项，页面级滚动条只横向，纵向会直接被裁掉
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setStyleSheet("background: transparent;")
            scroll.viewport().setStyleSheet("background: transparent;")
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(inner)
            outer.addWidget(scroll, 1)
            self.status_area.addWidget(box)

    def _action_card(self, a) -> QFrame:
        """看板里的单张待办卡：标题 + 负责人/截止，左侧色条表示优先级。

        卡片压到 2 行：一屏要同时看 4 个状态列，行数一多每列就只剩半张卡；
        完整的部门 / 风险 / 进度放进 tooltip，鼠标停一下就能看到。
        """
        card = QFrame()
        card.setObjectName("KanbanCard")
        priority_color = {"高": "#dc2626", "中": "#d97706", "低": "#94a3b8"}.get(
            a.priority, "#94a3b8")
        card.setStyleSheet(
            f"QFrame#KanbanCard {{ border-left: 3px solid {priority_color}; }}")
        card.setToolTip(
            f"{a.content}\n负责人：{a.owner}（{a.department}）\n"
            f"优先级：{a.priority}｜风险：{a.risk_level}｜进度：{a.progress}%\n"
            f"截止：{a.deadline or '未设'}｜下次汇报：{a.next_report_at or '未设置'}")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(6)
        title = QLabel(a.content)
        title.setObjectName("KanbanTitle")
        title.setWordWrap(True)
        top.addWidget(title, 1)
        if core.can_edit():
            btn = QPushButton("×")
            btn.setObjectName("GhostIcon")
            btn.setFixedSize(22, 22)
            btn.setToolTip("删除此任务")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, aid=a.id: self._delete(aid))
            top.addWidget(btn, 0, Qt.AlignTop)
        cl.addLayout(top)

        meta = QLabel(f"{a.owner} · 截止 {a.deadline or '未设'}")
        meta.setObjectName("KanbanMeta")
        cl.addWidget(meta)
        return card

    def _delete(self, aid):
        with core.SessionLocal() as db:
            a = db.get(core.ActionItem, aid)
            if a:
                core.log_change(db, a, "人工删除", "在决策追踪看板中手动删除。")
                db.delete(a)
                db.commit()
        self.refresh()

    def activate(self):
        self.refresh()

    def deactivate(self):
        pass


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    #: 状态栏摘要由后台线程算好后经信号回传（探测含网络超时，不能阻塞 UI）
    status_ready = Signal(str)

    PAGES = [
        ("实时流式处理", RealtimePage, "realtime"),
        ("会议管理", MeetingListPage, "meetings"),
        ("会议处理", ProcessingPage, "process"),
        ("会议详情", DetailPage, "detail"),
        ("决策追踪看板", DashboardPage, "dashboard"),
        ("决策知识库", KnowledgePage, "knowledge"),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("会议纪要管家")
        self.setWindowIcon(app_icon())
        self.resize(1180, 780)
        self.setMinimumSize(960, 640)
        core.init_db()

        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件")
        logout_act = QAction("退出登录", self)
        logout_act.triggered.connect(self._logout)
        quit_act = QAction("退出", self)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(logout_act)
        file_menu.addAction(quit_act)

        settings_menu = menubar.addMenu("设置")
        cfg_act = QAction("⚙ 讯飞开放平台配置", self)
        cfg_act.triggered.connect(lambda: SettingsDialog(self).exec())
        settings_menu.addAction(cfg_act)
        settings_menu.addSeparator()

        # 调度模式快捷开关：勾选即写盘生效，无需打开对话框、更不用手改 .env
        self._mode_actions: dict[str, list[QAction]] = {"llm": [], "asr": []}
        llm_menu = settings_menu.addMenu("大模型调度")
        for label, mode in (
            ("云端 · 星火大模型", "cloud"),
            ("本地 · 离线大模型", "local"),
            ("自动 · 本地就绪则用本地", "auto"),
            ("端云协同 · 按敏感度分级路由", "hybrid"),
        ):
            act = QAction(label, self)
            act.setCheckable(True)
            act.setData(mode)
            act.triggered.connect(lambda _=False, m=mode: self._quick_mode("llm", m))
            llm_menu.addAction(act)
            self._mode_actions["llm"].append(act)

        asr_menu = settings_menu.addMenu("识别调度")
        for label, mode in (
            ("云端 · 讯飞实时转写", "cloud"),
            (f"本地 · {local_asr_engine_label()}", "local"),
            ("自动 · 本地就绪则用本地", "auto"),
        ):
            act = QAction(label, self)
            act.setCheckable(True)
            act.setData(mode)
            act.triggered.connect(lambda _=False, m=mode: self._quick_mode("asr", m))
            asr_menu.addAction(act)
            self._mode_actions["asr"].append(act)

        reload_act = QAction("重新检测本地模型", self)
        reload_act.triggered.connect(self._reload_local_probe)
        settings_menu.addAction(reload_act)

        help_menu = menubar.addMenu("帮助")
        about_act = QAction("ℹ 关于", self)
        about_act.triggered.connect(lambda: AboutDialog(self).exec())
        help_menu.addAction(about_act)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 侧边栏（品牌 + 导航 + 用户）
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(232)
        self.sidebar = sidebar
        sly = QVBoxLayout(sidebar)
        sly.setContentsMargins(0, 0, 0, 0)
        sly.setSpacing(0)

        # 品牌区：应用图标 + 名称 + 副标题
        brand = QWidget()
        brand.setStyleSheet(f"background:{COLOR['sidebar']};")
        bly = QHBoxLayout(brand)
        bly.setContentsMargins(18, 20, 18, 16)
        bly.setSpacing(12)
        logo = QLabel()
        logo.setFixedSize(38, 38)
        logo.setPixmap(app_icon().pixmap(38, 38))
        logo.setScaledContents(True)
        bly.addWidget(logo)
        btext = QVBoxLayout()
        btext.setSpacing(2)
        btitle = QLabel("会议纪要管家")
        btitle.setObjectName("Brand")
        bsub = QLabel("实时流数据 · 决策追踪")
        bsub.setObjectName("BrandSub")
        btext.addWidget(btitle)
        btext.addWidget(bsub)
        bly.addLayout(btext, 1)
        sly.addWidget(brand)

        caption = QLabel("功能导航")
        caption.setObjectName("NavCaption")
        caption.setFixedHeight(24)
        caption.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        sly.addWidget(caption)

        self.nav = QListWidget()
        self.nav.setObjectName("Nav")
        self.nav.setIconSize(QSize(20, 20))
        for name, _, icon_name in self.PAGES:
            self.nav.addItem(QListWidgetItem(asset_icon(icon_name), name))
        self.nav.currentRowChanged.connect(self._switch)
        sly.addWidget(self.nav, 1)

        # 页脚：当前用户（头像 + 账号 + 角色）+ 版本
        user = core.current_user() or {}
        role_text = {"高管": "高管 · 决策终审", "秘书": "秘书 · 录入维护"}.get(
            user.get("role"), "未登录")
        footer = QWidget()
        footer.setStyleSheet("background:#0b1220;")
        fly = QVBoxLayout(footer)
        fly.setContentsMargins(16, 14, 16, 14)
        fly.setSpacing(10)
        urow = QHBoxLayout()
        urow.setSpacing(10)
        avatar = QLabel(str(user.get("username") or "?")[:1].upper())
        avatar.setObjectName("Avatar")
        avatar.setFixedSize(32, 32)
        avatar.setAlignment(Qt.AlignCenter)
        urow.addWidget(avatar)
        utext = QVBoxLayout()
        utext.setSpacing(0)
        self.user_label = QLabel(str(user.get("username") or "未登录"))
        self.user_label.setObjectName("UserMeta")
        role_label = QLabel(role_text)
        role_label.setObjectName("UserRole")
        utext.addWidget(self.user_label)
        utext.addWidget(role_label)
        urow.addLayout(utext, 1)
        fly.addLayout(urow)
        version = QLabel(f"版本 {APP_VERSION} · 本地优先")
        version.setObjectName("Version")
        fly.addWidget(version)
        sly.addWidget(footer)

        root.addWidget(sidebar)

        self.stack = QStackedWidget()
        self.pages = []
        for _, cls, _ in self.PAGES:
            page = cls(self)
            self.pages.append(page)
            self.stack.addWidget(page)
        root.addWidget(self.stack, 1)

        self.status_ready.connect(self.statusBar().showMessage)
        version_label = QLabel(f"桌面版 v{APP_VERSION}")
        version_label.setObjectName("Hint")
        self.statusBar().addPermanentWidget(version_label)
        # 首屏先显示窗口；配置摘要涉及本地模型探测（网络超时），放到后台线程算
        QTimer.singleShot(0, self._refresh_status_async)
        self._sync_mode_actions()
        self.nav.setCurrentRow(0)
        self._switch(0)
        # 后台预热 funasr 模型：避免首次「开始会话」时卡 20+ 秒（仅当引擎为 funasr）
        QTimer.singleShot(500, self._warm_up_local_asr)
        # 启动后自检本地大模型：不可用时在状态栏明确提示（而不是让用户困惑抽取为什么没结果）
        QTimer.singleShot(3500, self._check_local_llm)

    def _warm_up_local_asr(self) -> None:
        """后台线程预热 funasr 模型（不阻塞界面）。"""
        import threading

        def _work() -> None:
            try:
                from meeting_butler.config import local_asr_engine

                if local_asr_engine() != "funasr":
                    return
                from meeting_butler.services.funasr_asr import preload

                preload()
            except Exception:  # noqa: BLE001 - 预热失败不影响正常使用
                pass

        threading.Thread(target=_work, daemon=True, name="funasr-preload").start()

    def _check_local_llm(self) -> None:
        """启动后自检本地大模型；不可用时在状态栏给出可操作提示。"""
        import threading

        def _work() -> None:
            try:
                from meeting_butler.config import llm_provider_mode
                from meeting_butler.services.demo import local_llm_ready

                ok, message = local_llm_ready()
                mode = llm_provider_mode()
            except Exception:  # noqa: BLE001
                return
            if ok or mode == "cloud":
                return
            self.status_ready.emit(
                f"本地大模型不可用（{message}）。抽取会降级为云端/规则；"
                "需要本地抽取请运行 ollama serve（设置 → 启动本地模型服务）。"
            )

        threading.Thread(target=_work, daemon=True, name="llm-selfcheck").start()

    def _refresh_status_async(self) -> None:
        """后台线程计算状态栏摘要，经信号回传（探测含网络超时，不能阻塞 UI）。"""
        import threading

        def _work() -> None:
            try:
                text = core.config_summary()
            except Exception:
                return
            if text:
                self.status_ready.emit(text)

        threading.Thread(target=_work, daemon=True, name="status-summary").start()

    def _sync_mode_actions(self) -> None:
        """按 .env 当前取值勾选菜单项（勾选状态始终反映真实生效配置）。"""
        current = {"llm": core.llm_provider_mode(), "asr": core.asr_provider_mode()}
        for kind, actions in getattr(self, "_mode_actions", {}).items():
            for act in actions:
                act.setChecked(act.data() == current.get(kind))

    def _quick_mode(self, kind: str, mode: str) -> None:
        """菜单快捷切换调度模式：直接写盘并即时生效。"""
        try:
            cfg = core.local_llm_config()
            core.save_model_config(
                llm_mode=mode if kind == "llm" else core.llm_provider_mode(),
                asr_mode=mode if kind == "asr" else core.asr_provider_mode(),
                local_base_url=cfg["base_url"],
                local_model=cfg["model"],
                asr_model=core.local_asr_config()["model"],
            )
            core.refresh_local_probe()
        except Exception as error:
            show_error(self, f"切换失败：{error}")
            self._sync_mode_actions()
            return
        self._sync_mode_actions()
        self.on_model_config_changed()
        label = "大模型调度" if kind == "llm" else "识别调度"
        self.statusBar().showMessage(f"{label}已切换为 {mode}，立即生效（已写入 .env）。")

    def _reload_local_probe(self) -> None:
        """清空本地探测缓存并重新检测。"""
        try:
            core.refresh_local_probe()
            core.local_model_summary()
        except Exception as error:
            show_error(self, f"检测失败：{error}")
            return
        self.on_model_config_changed()
        self.statusBar().showMessage("已重新检测本地模型。")

    def on_model_config_changed(self) -> None:
        """调度配置变更后的统一回调：刷新状态栏与各页面的引擎状态。"""
        try:
            self.statusBar().showMessage(core.config_summary())
        except Exception:
            pass
        for page in getattr(self, "pages", []):
            handler = getattr(page, "on_model_config_changed", None)
            if callable(handler):
                try:
                    handler()
                except Exception:
                    pass

    def _switch(self, idx):
        if 0 <= idx < len(self.pages):
            if hasattr(self.stack.currentWidget(), "deactivate"):
                self.stack.currentWidget().deactivate()
            self.stack.setCurrentIndex(idx)
            page = self.pages[idx]
            if hasattr(page, "activate"):
                page.activate()
            fade_in(page)

    def _logout(self):
        core.logout_user()
        core.reset_rt_state()
        self._relogin_requested = True
        self.close()

    def get_open_audio_path(self):
        from PySide6.QtWidgets import QFileDialog
        return QFileDialog.getOpenFileName(self, "选择音频文件", "", "音频文件 (*.mp3 *.wav *.m4a)")

    def get_save_docx_path(self, title):
        from PySide6.QtWidgets import QFileDialog
        safe = "".join(c if c.isalnum() or c in " _-" else "_" for c in title)
        return QFileDialog.getSaveFileName(self, "保存 Word 会议纪要", f"{safe}_会议纪要.docx", "Word 文件 (*.docx)")


def main():
    app = QApplication(sys.argv)
    apply_app_identity(app)
    app.setStyleSheet(STYLESHEET)
    while True:
        dlg = LoginDialog()
        if dlg.exec() != QDialog.Accepted:
            return
        window = MainWindow()
        window.show()
        exit_code = app.exec()
        if getattr(window, "_relogin_requested", False):
            window.deleteLater()
            continue
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
