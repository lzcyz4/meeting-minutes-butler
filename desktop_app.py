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
from PySide6.QtCore import QDate, QEvent, Qt, QThread, QTimer, QPropertyAnimation, QSize, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGraphicsOpacityEffect,
    QGroupBox,
    QHBoxLayout,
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
QLabel#HeaderTitle { font-size: 21px; font-weight: 700; color: #0f172a; }
QLabel#PageSubtitle { font-size: 13px; color: #64748b; line-height: 1.5; }
QLabel#Hint { color: #64748b; font-size: 12px; }
QLabel#Brand { font-size: 18px; font-weight: 800; color: #ffffff; }
QLabel#BrandSub { font-size: 11px; color: #94a3b8; }
QLabel#UserChip { font-size: 12px; color: #cbd5e1; }
QLabel#MetricTitle { font-size: 12px; color: #64748b; font-weight: 600; }
QLabel#MetricValue { font-size: 26px; font-weight: 800; color: #2563eb; }
QLabel#RowText { font-size: 13px; color: #0f172a; }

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
QLineEdit, QTextEdit, QComboBox, QDateEdit, QSpinBox {
    border: 1.5px solid #cbd5e1;
    border-radius: 9px;
    padding: 8px 12px;
    background: #ffffff;
    color: #0f172a;
    min-height: 24px;
    selection-background-color: #bfdbfe;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QDateEdit:focus, QSpinBox:focus {
    border: 1.5px solid #2563eb;
}
QLineEdit:disabled, QTextEdit:disabled, QComboBox:disabled {
    background: #f8fafc; color: #94a3b8;
}
QTextEdit { line-height: 1.5; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: top right; width: 28px; border: none; }
QComboBox QAbstractItemView {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px;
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
QListWidget#Nav { background: transparent; border: none; outline: 0; padding: 6px; }
QListWidget#Nav::item {
    color: #cbd5e1; padding: 12px 14px; border-radius: 10px; margin: 3px 8px; spacing: 10px;
}
QListWidget#Nav::item:hover { background: #1e293b; color: #ffffff; }
QListWidget#Nav::item:selected { background: #2563eb; color: #ffffff; }
QListWidget#Nav::item:selected:hover { background: #1d4ed8; }

/* ===================== 表格 ===================== */
QTableWidget {
    background: #ffffff; gridline-color: #eef2f7; border: 1px solid #e2e8f0;
    border-radius: 10px; alternate-background-color: #f8fafc;
}
QHeaderView::section { background: #f1f5f9; color: #475569; border: none; padding: 8px; font-weight: 700; }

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
QScrollArea { border: none; background: transparent; }

/* ===================== 状态栏 / 对话框 ===================== */
QStatusBar { background: #ffffff; color: #64748b; border-top: 1px solid #e2e8f0; }
QDialog { background: #ffffff; }
"""


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def std_icon(sp: QStyle.StandardPixmap) -> QIcon:
    """取 Qt 内置标准图标（离线可用，无需外部资源）。"""
    return QApplication.style().standardIcon(sp)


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
        self._sh = QGraphicsDropShadowEffect(self)
        self._sh.setBlurRadius(16)
        self._sh.setOffset(0, 4)
        self._sh.setColor(QColor(15, 23, 42, 40))
        self.setGraphicsEffect(self._sh)

    def enterEvent(self, ev: QEvent) -> None:
        self._sh.setBlurRadius(26)
        self._sh.setOffset(0, 9)
        self._sh.setColor(QColor(15, 23, 42, 75))
        super().enterEvent(ev)

    def leaveEvent(self, ev: QEvent) -> None:
        self._sh.setBlurRadius(16)
        self._sh.setOffset(0, 4)
        self._sh.setColor(QColor(15, 23, 42, 40))
        super().leaveEvent(ev)


def fade_in(widget, duration: int = 220) -> None:
    """页面切换时的淡入微动效。"""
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


def load_meetings() -> list[dict]:
    """返回 [(id, title, status, created_at_str, action_count)]。"""
    out: list[dict] = []
    with core.SessionLocal() as db:
        rows = db.execute(
            core.select(core.Meeting).order_by(core.Meeting.created_at.desc())
        ).scalars().all()
        for m in rows:
            cnt = db.scalar(
                core.select(core.ActionItem)
                .join(core.Decision, core.Decision.id == core.ActionItem.decision_id)
                .where(core.Decision.meeting_id == m.id)
            )
            out.append({
                "id": m.id,
                "title": m.title,
                "status": m.processing_status,
                "created_at": m.created_at.strftime("%Y-%m-%d %H:%M"),
                "action_count": cnt or 0,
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
        self.setModal(True)
        self.setFixedSize(420, 520)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 品牌横幅
        banner = QWidget()
        banner.setStyleSheet(f"background:{COLOR['brand']};")
        bl = QVBoxLayout(banner)
        bl.setContentsMargins(28, 22, 28, 22)
        title = QLabel("会议纪要管家")
        title.setStyleSheet("color:#ffffff;font-size:24px;font-weight:800;")
        sub = QLabel("面向企业高管的实时流数据与决策追踪系统")
        sub.setStyleSheet("color:#dbeafe;font-size:12px;")
        bl.addWidget(title)
        bl.addWidget(sub)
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

        enter_hint = QLabel("按 Enter 键也可登录")
        enter_hint.setObjectName("Hint")
        enter_hint.setAlignment(Qt.AlignCenter)
        bly.addWidget(enter_hint)

        hint = QLabel("演示账号：\n· 高管 exec（决策终审权：确认/否决决策）\n· 秘书 sec（录入维护：创建/编辑会议与任务）\n密码请向管理员索取或由系统部署文档获取。")
        hint.setObjectName("Hint")
        bly.addWidget(hint)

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
            show_error(self, "用户名或密码错误。演示账号：exec/exec123（高管），sec/sec123（秘书）。")
            return
        self.accept()


# ---------------------------------------------------------------------------
# 设置对话框（讯飞配置）
# ---------------------------------------------------------------------------

class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("讯飞开放平台配置")
        self.setMinimumWidth(460)
        cfg = core.load_config()
        layout = QFormLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)
        self.app_id = QLineEdit(cfg["app_id"])
        self.asr_key = QLineEdit(cfg["asr_key"])
        self.llm_key = QLineEdit(cfg["llm_key"])
        layout.addRow("IFLYTEK_APP_ID", self.app_id)
        layout.addRow("IFLYTEK_ASR_SECRET_KEY", self.asr_key)
        layout.addRow("IFLYTEK_API_PASSWORD", self.llm_key)
        layout.addRow(QLabel("留空则使用内置演示样例（不调用真实识别）。"))
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.save)
        btns.rejected.connect(self.reject)
        layout.addRow(btns)

    def save(self) -> None:
        core.save_config(self.app_id.text(), self.asr_key.text(), self.llm_key.text())
        show_info(self, "配置已保存到 .env，重启应用后完全生效（当前进程已同步）。")
        self.accept()


# ---------------------------------------------------------------------------
# 关于对话框
# ---------------------------------------------------------------------------

class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("关于")
        self.setFixedSize(460, 230)
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(10)
        title = QLabel("会议纪要管家")
        title.setStyleSheet("font-size:22px;font-weight:800;color:#2563eb;")
        root.addWidget(title)
        for text in [
            "面向企业高管的会议纪要、实时流数据与决策追踪系统",
            "桌面版（PySide6）· 毕业设计作品",
            "技术栈：PySide6 + SQLAlchemy + 讯飞实时语音转写 + 星火大模型",
        ]:
            lab = QLabel(text)
            lab.setObjectName("Hint")
            lab.setWordWrap(True)
            root.addWidget(lab)
        root.addStretch(1)


# ---------------------------------------------------------------------------
# 实时流式处理页
# ---------------------------------------------------------------------------

class RealtimePage(QWidget):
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
        layout.addWidget(form)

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
        if not (cfg["app_id"] and cfg["asr_key"]):
            show_error(self, "实时流式处理需要讯飞配置（IFLYTEK_APP_ID + IFLYTEK_ASR_SECRET_KEY）。请通过「设置」菜单填写。")
            return
        title = self.title_edit.text()
        src = self.source_combo.currentText()
        try:
            if src == "上传音频文件":
                if not getattr(self, "file_path", None):
                    show_error(self, "请先选择音频文件。")
                    return
                self.live_meeting_id = core.start_realtime_file(title, self.file_path, cfg["app_id"], cfg["asr_key"], cfg["llm_key"])
                self.mode = "file"
            elif src == "麦克风录音":
                if getattr(self, "mic_combo", None) is None or self.mic_combo.count() == 0:
                    show_error(self, "未检测到麦克风输入设备。")
                    return
                dev = self.mic_combo.currentData()
                self.live_meeting_id = core.start_realtime_mic(title, dev, cfg["app_id"], cfg["asr_key"], cfg["llm_key"])
                self.mode = "mic"
            else:
                if getattr(self, "int_combo", None) is None or self.int_combo.count() == 0:
                    show_error(self, "未检测到音频输入设备。")
                    return
                dev = self.int_combo.currentData()
                self.live_meeting_id = core.start_realtime_internal(title, dev, cfg["app_id"], cfg["asr_key"], cfg["llm_key"])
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
        self.transcript_edit.setMinimumHeight(260)
        bl.addWidget(self.transcript_edit)
        layout.addWidget(box)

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
        self.stop_btn.setEnabled(True)
        self.timer.stop()
        self.stack.setCurrentWidget(self.setup_widget)

    def _tick(self):
        if self.live_meeting_id is None:
            return
        live_segments, stopped = core._RT_LIVE.snapshot()
        display = live_segments
        if not display:
            with core.SessionLocal() as db:
                rows = db.scalars(
                    core.select(core.TranscriptSegment)
                    .where(core.TranscriptSegment.meeting_id == self.live_meeting_id)
                    .order_by(core.TranscriptSegment.sequence)
                ).all()
                display = [
                    {"start": r.start_time, "end": r.end_time, "text": r.text, "is_partial": bool(r.is_partial)}
                    for r in rows
                ]
        if stopped:
            display = [s for s in display if not s["is_partial"]]

        lines = []
        for seg in display:
            if seg["is_partial"]:
                lines.append(f"[{seg['start']}] {seg['text']}  (识别中…)")
            else:
                end = seg["end"] or ""
                lines.append(f"[{seg['start']}-{end}] {seg['text']}")
        self.transcript_edit.setPlainText("\n".join(lines) if lines else "正在等待首个识别结果…")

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

        dlines = []
        for i, d in enumerate(decisions, 1):
            dlines.append(f"{i}. {d.content}")
            for a in actions:
                if a.decision_id == d.id:
                    dlines.append(f"   - 任务：{a.content}（负责人：{a.owner or '未分配'}）")
        self.decisions_edit.setPlainText("\n".join(dlines) if dlines else "尚未抽取到决策/任务。")

        if status == "进行中":
            if not stopped:
                if self.mode == "mic":
                    with core._MIC_AUDIO_STATS_LOCK:
                        b = core._MIC_AUDIO_STATS["bytes"]; rms = core._MIC_AUDIO_STATS["rms_max"]; fr = core._MIC_AUDIO_STATS["frames"]
                    dur = b / 32000 if b else 0
                    self.diag_label.setText(f"[麦克风诊断] 已接收 {b} 字节（约 {dur:.1f} 秒）｜帧数 {fr}｜最大 RMS {rms:.1f}（<50 可能为静音）")
                elif self.mode == "internal":
                    with core._INTERNAL_AUDIO_STATS_LOCK:
                        b = core._INTERNAL_AUDIO_STATS["bytes"]; rms = core._INTERNAL_AUDIO_STATS["rms_max"]; fr = core._INTERNAL_AUDIO_STATS["frames"]
                    dur = b / 32000 if b else 0
                    self.diag_label.setText(f"[内部音频诊断] 已接收 {b} 字节（约 {dur:.1f} 秒）｜帧数 {fr}｜最大 RMS {rms:.1f}（<50 可能为静音）")
                self.status_label.setText("🔴 正在实时识别…（转写与决策会逐句出现）")
            else:
                self.status_label.setText("🛑 已停止录音，正在生成最终纪要…（不再采集/识别新声音）")
        else:
            self.timer.stop()
            self.stop_btn.setVisible(False)
            self.new_btn.setVisible(True)
            if error:
                self.status_label.setText(f"⚠️ 处理未能完成：{error}")
            else:
                self.status_label.setText("✅ 处理完成，可前往「决策追踪看板」或「会议详情」查看与维护。")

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

        info = QLabel(f"#{meeting['id']} · {meeting['title']}（{meeting['status']}）｜{meeting['created_at']}｜跟踪任务 {meeting['action_count']}")
        info.setObjectName("RowText")
        info.setWordWrap(True)
        layout.addWidget(info, 1)

        if core.can_edit():
            del_btn = QPushButton("删除")
            del_btn.setObjectName("StopBtn")
            del_btn.setMaximumWidth(70)
            del_btn.setIcon(std_icon(QStyle.SP_TrashIcon))
            del_btn.setToolTip("删除此会议及其转写、决策、任务和日志")
            del_btn.clicked.connect(self._confirm_delete)
            layout.addWidget(del_btn)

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
        self.transcript_edit = QTextEdit()
        self.transcript_edit.setReadOnly(True)
        self.transcript_edit.setMinimumHeight(220)
        bl.addWidget(self.transcript_edit)
        self.summary_edit = QTextEdit()
        self.summary_edit.setReadOnly(True)
        self.summary_edit.setMaximumHeight(160)
        bl.addWidget(self.summary_edit)
        root.addWidget(box)
        self.worker = None

    def refresh(self):
        self.combo.clear()
        for m in load_meetings():
            self.combo.addItem(f"#{m['id']} · {m['title']}（{m['status']}）", m["id"])
        self.cfg_label.setText(core.config_summary())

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
        self.combo.clear()
        for m in load_meetings():
            self.combo.addItem(f"#{m['id']} · {m['title']}（{m['status']}）", m["id"])
        if cur is not None:
            idx = self.combo.findData(cur)
            if idx >= 0:
                self.combo.setCurrentIndex(idx)
        self.refresh_body()

    def refresh_body(self):
        mid = self.combo.currentData()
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
            add_shadow(box)
            bl = QVBoxLayout(box)
            bl.addWidget(QLabel(m.summary or "会议尚未完成处理。"))
            layout.addWidget(box)

            box = QGroupBox("决策结论与原文依据")
            add_shadow(box)
            bl = QVBoxLayout(box)
            for d in decisions:
                row = QHBoxLayout()
                txt = QLabel(f"{d.content}\n原文：{d.source_text}")
                txt.setWordWrap(True)
                row.addWidget(txt, 1)
                if core.can_confirm():
                    btn = QPushButton("已确认 ✓" if d.confirmed else "确认决策")
                    btn.setObjectName("PrimaryBtn" if d.confirmed else "ApproveBtn")
                    btn.setIcon(std_icon(QStyle.SP_DialogApplyButton))
                    btn.clicked.connect(lambda _=False, d=d: self._toggle_decision(d.id))
                    row.addWidget(btn)
                else:
                    tag = QLabel("✅ 已确认" if d.confirmed else "🔒 待高管确认")
                    tag.setObjectName("MutedTag")
                    row.addWidget(tag)
                bl.addLayout(row)
            layout.addWidget(box)

            box = QGroupBox("待办事项")
            add_shadow(box)
            bl = QVBoxLayout(box)
            editable = core.can_edit()
            for a in actions:
                bl.addWidget(self._action_widget(a, editable))
            layout.addWidget(box)

            if editable:
                add_box = QGroupBox("新增任务")
                add_shadow(add_box)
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

            box = QGroupBox("操作历史")
            add_shadow(box)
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
            for lg in list(dlogs) + list(alogs):
                bl.addWidget(QLabel(f"{lg.created_at.strftime('%Y-%m-%d %H:%M')} · {lg.operation}：{lg.detail}"))
            layout.addWidget(box)

            export_btn = QPushButton("下载 Word 会议纪要")
            export_btn.setObjectName("PrimaryBtn")
            export_btn.setIcon(std_icon(QStyle.SP_DialogSaveButton))
            export_btn.clicked.connect(lambda _=False: self._export(mid))
            layout.addWidget(export_btn)
        layout.addStretch(1)

    def _action_widget(self, a, editable):
        box = QGroupBox(f"{core.effective_status(a)} · {a.content}")
        add_shadow(box)
        layout = QVBoxLayout(box)
        if editable:
            fl = QFormLayout()
            content = QLineEdit(a.content)
            owner = QLineEdit(a.owner)
            dept = QLineEdit(a.department)
            deadline = QDateEdit(py_to_qdate(a.deadline or date.today()))
            status_c = QComboBox()
            status_c.addItems([s for s in core.STATUSES if s != "已逾期"])
            status_c.setCurrentText(a.status if a.status in ["待确认", "进行中", "已完成"] else "进行中")
            category = QComboBox()
            category.addItems(["执行", "战略", "预算", "项目", "风险", "人事"])
            category.setCurrentText(a.category if a.category in ["执行", "战略", "预算", "项目", "风险", "人事"] else "执行")
            priority = QComboBox()
            priority.addItems(["高", "中", "低"])
            priority.setCurrentText(a.priority if a.priority in ["高", "中", "低"] else "中")
            risk = QComboBox()
            risk.addItems(["高", "中", "低"])
            risk.setCurrentText(a.risk_level if a.risk_level in ["高", "中", "低"] else "低")
            progress = QSpinBox()
            progress.setRange(0, 100)
            progress.setValue(max(0, min(100, a.progress or 0)))
            impact = QSpinBox()
            impact.setRange(0, 100000000)
            impact.setSingleStep(10000)
            impact.setValue(int(a.impact_amount or 0))
            next_report = QDateEdit(py_to_qdate(a.next_report_at or (a.deadline or date.today())))
            fl.addRow("内容", content)
            fl.addRow("负责人", owner)
            fl.addRow("部门", dept)
            fl.addRow("截止", deadline)
            fl.addRow("状态", status_c)
            fl.addRow("类型", category)
            fl.addRow("优先级", priority)
            fl.addRow("风险", risk)
            fl.addRow("进度", progress)
            fl.addRow("影响金额", impact)
            fl.addRow("下次汇报", next_report)
            layout.addLayout(fl)
            save = QPushButton("保存修改")
            save.setObjectName("PrimaryBtn")
            save.clicked.connect(lambda _=False: self._save_action(
                a.id, content.text(), owner.text(), dept.text(), deadline.date().toPython(),
                status_c.currentText(), category.currentText(), priority.currentText(),
                risk.currentText(), progress.value(), impact.value(), next_report.date().toPython()))
            layout.addWidget(save)
            delete = QPushButton("删除此任务")
            delete.setObjectName("StopBtn")
            delete.setIcon(std_icon(QStyle.SP_TrashIcon))
            delete.clicked.connect(lambda _=False: self._delete_action(a.id))
            layout.addWidget(delete)
        else:
            layout.addWidget(QLabel(f"负责人：{a.owner}（{a.department}）"))
            layout.addWidget(QLabel(f"状态：{a.status}｜优先级：{a.priority}｜风险：{a.risk_level}｜进度：{a.progress}%"))
            layout.addWidget(QLabel(f"截止：{a.deadline or '未设'}｜下次汇报：{a.next_report_at or '未设置'}"))
        return box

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
        root.addWidget(self.overview_scroll, 0)

        # 高管专属：待我确认决策（终审权）
        self.pending_group = QGroupBox("待我确认决策 · 高管终审权")
        self.pending_group.setObjectName("PendingGroup")
        add_shadow(self.pending_group)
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

    def _metric_box(self, title, value, icon_sp=None) -> HoverCard:
        card = HoverCard()
        card.setMinimumWidth(150)
        ly = QVBoxLayout(card)
        ly.setSpacing(6)
        if icon_sp is not None:
            ic = QLabel()
            ic.setPixmap(std_icon(icon_sp).pixmap(22, 22))
            ly.addWidget(ic)
        title_lab = QLabel(title)
        title_lab.setObjectName("MetricTitle")
        val_lab = QLabel(str(value))
        val_lab.setObjectName("MetricValue")
        ly.addWidget(title_lab)
        ly.addWidget(val_lab)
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
            label = QLabel("🎉 暂无待确认决策，所有决策均已由您终审。")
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
        # 概览
        while self.overview.count():
            item = self.overview.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        live = core._get_live_meeting()
        actions, decisions, meetings = [], [], []
        with core.SessionLocal() as db:
            if live is not None and live.processing_status == "进行中":
                self.warn_label.setText(f"🔴 实时处理中：{live.title}（看板同步刷新）")
            else:
                self.warn_label.setText("")
            actions = db.scalars(core.select(core.ActionItem).order_by(core.ActionItem.updated_at.desc())).all()
            decisions = db.scalars(core.select(core.Decision)).all()
            meetings = db.scalars(core.select(core.Meeting)).all()
        buckets = {s: [] for s in core.STATUSES}
        for a in actions:
            buckets[core.effective_status(a)].append(a)
        high_priority = [a for a in actions if a.priority == "高" and core.effective_status(a) != "已完成"]
        high_risk = [a for a in actions if a.risk_level == "高" and core.effective_status(a) != "已完成"]
        total_impact = sum(a.impact_amount or 0 for a in actions)
        confirmed = sum(1 for d in decisions if d.confirmed)
        pending = sum(1 for d in decisions if not d.confirmed)
        self.overview.addWidget(self._metric_box("待确认决策", pending, QStyle.SP_MessageBoxQuestion))
        self.overview.addWidget(self._metric_box("已确认决策", f"{confirmed}/{len(decisions)}", QStyle.SP_DialogApplyButton))
        self.overview.addWidget(self._metric_box("未完成高优任务", len(high_priority), QStyle.SP_ArrowUp))
        self.overview.addWidget(self._metric_box("未关闭高风险事项", len(high_risk), QStyle.SP_MessageBoxWarning))
        self.overview.addWidget(self._metric_box("关联金额", core.format_amount(total_impact) if total_impact else "未填写", QStyle.SP_DialogSaveButton))

        # 高管专属：待我确认决策（终审权）
        self._render_pending(decisions, meetings)

        # 预警
        today = date.today()
        overdue = [a for a in actions if core.effective_status(a) == "已逾期"]
        upcoming = [a for a in actions if a.deadline and a.deadline > today
                    and (a.deadline - today).days <= 3 and core.effective_status(a) != "已完成"]
        warns = []
        if overdue:
            warns.append(f"⚠️ 逾期事项（{len(overdue)} 项）：" + "；".join(dict.fromkeys(a.content for a in overdue)))
        if upcoming:
            warns.append(f"⏰ 即将到期（3 天内，{len(upcoming)} 项）：" + "；".join(dict.fromkeys(a.content for a in upcoming)))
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
                line_series = QLineSeries()
                line_series.setName("完成率(%)")
                for d in trend:
                    rate = round(day_done[d] / day_total[d] * 100) if day_total[d] else 0
                    bar_set.append(day_total[d])
                    line_series.append(trend.index(d), rate)
                bar_series = QBarSeries()
                bar_series.append(bar_set)
                chart = QChart()
                chart.addSeries(bar_series)
                chart.addSeries(line_series)
                axis_x = QCategoryAxis()
                for i, d in enumerate(trend):
                    axis_x.append(d, i)
                chart.addAxis(axis_x, Qt.AlignBottom)
                bar_series.attachAxis(axis_x)
                line_series.attachAxis(axis_x)
                axis_y = QValueAxis()
                axis_y.setTitleText("新增任务")
                chart.addAxis(axis_y, Qt.AlignLeft)
                bar_series.attachAxis(axis_y)
                axis_y2 = QValueAxis()
                axis_y2.setRange(0, 100)
                axis_y2.setTitleText("完成率(%)")
                chart.addAxis(axis_y2, Qt.AlignRight)
                line_series.attachAxis(axis_y2)
                chart.setTitle("决策落地趋势")
                view = QChartView(chart)
                view.setMinimumHeight(220)
                card = HoverCard()
                cl = QVBoxLayout(card)
                cl.setContentsMargins(8, 8, 8, 8)
                cl.addWidget(view)
                card.setMinimumHeight(240)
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
            add_shadow(box)
            box.setMinimumWidth(220)
            bl = QVBoxLayout(box)
            bl.addWidget(QLabel(str(len(buckets[status]))))
            for a in buckets[status]:
                bl.addWidget(QLabel(
                    f"{a.content}\n负责人：{a.owner}（{a.department}）｜优先级 {a.priority}｜风险 {a.risk_level}｜进度 {a.progress}%\n"
                    f"截止：{a.deadline or '未设'}｜下次汇报：{a.next_report_at or '未设置'}"))
                if core.can_edit():
                    btn = QPushButton("删除此任务")
                    btn.setObjectName("StopBtn")
                    btn.setIcon(std_icon(QStyle.SP_TrashIcon))
                    btn.clicked.connect(lambda _=False, aid=a.id: self._delete(aid))
                    bl.addWidget(btn)
            self.status_area.addWidget(box)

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
    PAGES = [
        ("实时流式处理", RealtimePage, QStyle.SP_MediaPlay),
        ("会议管理", MeetingListPage, QStyle.SP_FileDialogListView),
        ("会议处理", ProcessingPage, QStyle.SP_BrowserReload),
        ("会议详情", DetailPage, QStyle.SP_FileDialogDetailedView),
        ("决策追踪看板", DashboardPage, QStyle.SP_MessageBoxInformation),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("会议纪要管家")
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
        sidebar.setFixedWidth(220)
        self.sidebar = sidebar
        sly = QVBoxLayout(sidebar)
        sly.setContentsMargins(0, 0, 0, 0)
        sly.setSpacing(0)

        brand = QWidget()
        brand.setStyleSheet(f"background:{COLOR['sidebar']};")
        bly = QVBoxLayout(brand)
        bly.setContentsMargins(20, 22, 20, 18)
        btitle = QLabel("会议纪要管家")
        btitle.setObjectName("Brand")
        bsub = QLabel("实时流数据 · 决策追踪")
        bsub.setObjectName("BrandSub")
        bly.addWidget(btitle)
        bly.addWidget(bsub)
        sly.addWidget(brand)

        self.nav = QListWidget()
        self.nav.setObjectName("Nav")
        self.nav.setIconSize(QSize(20, 20))
        for name, _, icon_sp in self.PAGES:
            item = QListWidgetItem(std_icon(icon_sp), name)
            self.nav.addItem(item)
        self.nav.currentRowChanged.connect(self._switch)
        sly.addWidget(self.nav, 1)

        user = core.current_user() or {}
        role_text = {"exec": "高管（只读）", "sec": "秘书（可编辑）"}.get(user.get("role"), "")
        self.user_label = QLabel(f"当前用户：{user.get('username', '未登录')}\n{role_text}")
        self.user_label.setObjectName("UserChip")
        self.user_label.setStyleSheet("padding:14px 20px;background:#0b1220;")
        self.user_label.setWordWrap(True)
        sly.addWidget(self.user_label)

        root.addWidget(sidebar)

        self.stack = QStackedWidget()
        self.pages = []
        for _, cls, _ in self.PAGES:
            page = cls(self)
            self.pages.append(page)
            self.stack.addWidget(page)
        root.addWidget(self.stack, 1)

        self.statusBar().showMessage(core.config_summary())
        self.nav.setCurrentRow(0)
        self._switch(0)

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
