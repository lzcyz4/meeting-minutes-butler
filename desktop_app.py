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
from PySide6.QtCore import QDate, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import meeting_core as core


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

STYLESHEET = """
QMainWindow, QWidget { background-color: #f5f6f8; font-family: "Microsoft YaHei", "PingFang SC", sans-serif; }
QGroupBox { border: 1px solid #d0d5dd; border-radius: 6px; margin-top: 10px; padding: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #1f6feb; font-weight: bold; }
QPushButton { background-color: #1f6feb; color: white; border: none; border-radius: 5px; padding: 6px 14px; }
QPushButton:hover { background-color: #1a5fc4; }
QPushButton:disabled { background-color: #b6c2d4; }
QPushButton#StopBtn { background-color: #d64545; }
QPushButton#StopBtn:hover { background-color: #b53636; }
QLineEdit, QTextEdit, QComboBox, QDateEdit, QSpinBox { border: 1px solid #c4cbd4; border-radius: 4px; padding: 4px; background: white; }
QLabel#HeaderTitle { font-size: 18px; font-weight: bold; }
QLabel#Hint { color: #6b7280; }
QListWidget { background: white; border: 1px solid #d0d5dd; border-radius: 6px; }
QTableWidget { background: white; gridline-color: #e3e8ef; }
"""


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


# ---------------------------------------------------------------------------
# 登录对话框
# ---------------------------------------------------------------------------

class LoginDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("会议纪要管家 · 登录")
        self.setModal(True)
        self.setFixedSize(360, 220)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("面向企业高管的会议纪要、实时流数据与决策追踪系统"))
        form = QFormLayout()
        self.user_edit = QLineEdit()
        self.pass_edit = QLineEdit()
        self.pass_edit.setEchoMode(QLineEdit.Password)
        form.addRow("用户名", self.user_edit)
        form.addRow("密码", self.pass_edit)
        layout.addLayout(form)
        hint = QLabel("演示账号：\n- 高管 exec / exec123（只读查看）\n- 秘书 sec / sec123（可编辑维护）")
        hint.setObjectName("Hint")
        layout.addWidget(hint)
        btn = QPushButton("登录")
        btn.setDefault(True)
        btn.clicked.connect(self.try_login)
        layout.addWidget(btn)
        self.user_edit.returnPressed.connect(btn.click)
        self.pass_edit.returnPressed.connect(btn.click)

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
        self.setMinimumWidth(420)
        cfg = core.load_config()
        layout = QFormLayout(self)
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
        self.setFixedSize(420, 200)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("会议纪要管家"))
        layout.addWidget(QLabel("面向企业高管的会议纪要、实时流数据与决策追踪系统"))
        layout.addWidget(QLabel("桌面版（PySide6）· 毕业设计作品"))
        layout.addWidget(QLabel("技术栈：PySide6 + SQLAlchemy + 讯飞实时语音转写 + 星火大模型"))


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
        root.addWidget(self.stack)
        self.timer = QTimer(self)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self._tick)

    # ---- 设置视图 ----
    def _build_setup(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(20, 20, 20, 20)
        title = QLabel("实时流式处理")
        title.setObjectName("HeaderTitle")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            "上传音频或录音后，系统将音频以流式方式推送到讯飞实时语音转写引擎，"
            "文字随音频逐句实时出现；转写的同时系统会持续抽取决策与待办并写入数据库。"
        ))
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("例如：周度产品评审会")
        layout.addWidget(QLabel("会议标题"))
        layout.addWidget(self.title_edit)

        self.source_combo = QComboBox()
        self.source_combo.addItems(["上传音频文件", "麦克风录音", "系统内部音频（无需麦克风）"])
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        layout.addWidget(QLabel("音频来源"))
        layout.addWidget(self.source_combo)

        self.source_area = QWidget()
        self.source_area_layout = QVBoxLayout(self.source_area)
        self.source_area_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.source_area)

        self.start_btn = QPushButton("开始实时流式处理")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.clicked.connect(self._on_start)
        layout.addWidget(self.start_btn)
        layout.addStretch(1)
        self.setup_widget = w
        self._on_source_changed(self.source_combo.currentText())

    def _on_source_changed(self, text):
        # 清理动态区域
        while self.source_area_layout.count():
            item = self.source_area_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if text == "上传音频文件":
            self.file_path = None
            self.file_label = QLabel("尚未选择音频文件。")
            self.file_label.setObjectName("Hint")
            pick = QPushButton("选择音频文件（mp3/wav/m4a）")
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
        else:  # 系统内部音频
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
        layout.setContentsMargins(20, 20, 20, 20)
        self.status_label = QLabel("")
        self.status_label.setObjectName("HeaderTitle")
        layout.addWidget(self.status_label)
        self.diag_label = QLabel("")
        self.diag_label.setObjectName("Hint")
        layout.addWidget(self.diag_label)

        self.transcript_edit = QTextEdit()
        self.transcript_edit.setReadOnly(True)
        self.transcript_edit.setMinimumHeight(260)
        layout.addWidget(QLabel("实时转写内容"))
        layout.addWidget(self.transcript_edit)

        self.decisions_edit = QTextEdit()
        self.decisions_edit.setReadOnly(True)
        self.decisions_edit.setMaximumHeight(160)
        layout.addWidget(QLabel("已抽取决策/任务"))
        layout.addWidget(self.decisions_edit)

        btn_row = QHBoxLayout()
        self.stop_btn = QPushButton("停止录音")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.clicked.connect(self._on_stop)
        self.new_btn = QPushButton("开始新的实时处理")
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

        # 决策/任务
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
                self.status_label.setText(f"🔴 正在实时识别…（转写与决策会逐句出现）")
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
        self.meeting_id = meeting["id"]
        self.page = page
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(10)

        info = QLabel(f"#{meeting['id']} · {meeting['title']}（{meeting['status']}）｜{meeting['created_at']}｜跟踪任务 {meeting['action_count']}")
        info.setWordWrap(True)
        layout.addWidget(info, 1)

        if core.can_edit():
            del_btn = QPushButton("删除")
            del_btn.setObjectName("StopBtn")
            del_btn.setMaximumWidth(60)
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
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.addWidget(QLabel("会议管理"))
        layout.addWidget(QLabel("创建新会议（上传音频），或查看/删除历史记录。实时转写在「实时流式处理」发起。"))

        # 创建表单
        form = QGroupBox("创建会议")
        fl = QFormLayout(form)
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("例如：供应链协同平台上线决策会")
        self.file_label = QLabel("尚未选择音频文件。")
        pick = QPushButton("选择音频文件")
        pick.clicked.connect(self._pick)
        self.file_path = None
        fl.addRow("会议标题", self.title_edit)
        fl.addRow("会议音频", self.file_label)
        fl.addRow("", pick)
        create_btn = QPushButton("创建会议")
        create_btn.clicked.connect(self._create)
        fl.addRow("", create_btn)
        layout.addWidget(form)

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        layout.addWidget(QLabel("历史会议"))
        layout.addWidget(self.list_widget)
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
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.addWidget(QLabel("会议处理"))
        layout.addWidget(QLabel("对已创建的会议重新生成纪要（准实时批量处理）。新建并实时识别请使用「实时流式处理」。"))

        self.combo = QComboBox()
        layout.addWidget(QLabel("选择会议"))
        layout.addWidget(self.combo)

        self.cfg_label = QLabel("")
        self.cfg_label.setObjectName("Hint")
        layout.addWidget(self.cfg_label)

        self.start_btn = QPushButton("开始准实时处理")
        self.start_btn.clicked.connect(self._start)
        layout.addWidget(self.start_btn)

        self.progress_bar = QLabel("")
        layout.addWidget(self.progress_bar)
        self.transcript_edit = QTextEdit()
        self.transcript_edit.setReadOnly(True)
        self.transcript_edit.setMinimumHeight(220)
        layout.addWidget(self.transcript_edit)
        self.summary_edit = QTextEdit()
        self.summary_edit.setReadOnly(True)
        self.summary_edit.setMaximumHeight(160)
        layout.addWidget(self.summary_edit)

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
        self.progress_bar.setText("正在调用讯飞语音转写与星火大模型，请耐心等待（通常 1-5 分钟）…")
        self.worker = ProcessingWorker(mid)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, idx, total, transcript, summary):
        self.progress_bar.setText(f"已处理 {idx}/{total} 个会议片段")
        self.transcript_edit.setPlainText(transcript)
        self.summary_edit.setPlainText(summary)

    def _on_finished(self):
        self.progress_bar.setText("处理完成：纪要与决策事项已生成。可到「会议详情」进行确认和跟踪。")
        self.refresh()

    def _on_error(self, msg):
        self.progress_bar.setText(f"处理失败：{msg}")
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
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.addWidget(QLabel("会议详情"))
        layout.addWidget(QLabel("查看摘要、决策与待办，并维护负责人/截止/状态等跟踪信息（秘书可编辑）。"))
        self.combo = QComboBox()
        layout.addWidget(QLabel("选择会议"))
        layout.addWidget(self.combo)
        self.body = QScrollArea()
        self.body.setWidgetResizable(True)
        self.body_widget = QWidget()
        self.body.setWidget(self.body_widget)
        layout.addWidget(self.body)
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
        # 用全新的容器控件替换旧内容，避免旧控件残留
        old = self.body.takeWidget()
        self.body_widget = QWidget()
        self.body.setWidget(self.body_widget)
        layout = QVBoxLayout(self.body_widget)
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
            # 摘要
            box = QGroupBox("管理层摘要")
            bl = QVBoxLayout(box)
            bl.addWidget(QLabel(m.summary or "会议尚未完成处理。"))
            layout.addWidget(box)
            # 决策确认
            box = QGroupBox("决策结论与原文依据")
            bl = QVBoxLayout(box)
            for d in decisions:
                row = QHBoxLayout()
                row.addWidget(QLabel(f"{d.content}\n原文：{d.source_text}"))
                if core.can_edit():
                    btn = QPushButton("已确认" if d.confirmed else "待确认")
                    btn.clicked.connect(lambda _=False, d=d: self._toggle_decision(d.id))
                    row.addWidget(btn)
                bl.addLayout(row)
            layout.addWidget(box)
            # 待办
            box = QGroupBox("待办事项")
            bl = QVBoxLayout(box)
            editable = core.can_edit()
            for a in actions:
                bl.addWidget(self._action_widget(a, editable))
            layout.addWidget(box)
            # 新增任务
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
                add_btn.clicked.connect(lambda _=False: self._add_action(mid))
                fl.addRow("", add_btn)
                layout.addWidget(add_box)
            # 操作历史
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
            for lg in list(dlogs) + list(alogs):
                bl.addWidget(QLabel(f"{lg.created_at.strftime('%Y-%m-%d %H:%M')} · {lg.operation}：{lg.detail}"))
            layout.addWidget(box)
            # 导出
            export_btn = QPushButton("下载 Word 会议纪要")
            export_btn.clicked.connect(lambda _=False: self._export(mid))
            layout.addWidget(export_btn)
        layout.addStretch(1)

    def _action_widget(self, a, editable):
        box = QGroupBox(f"{core.effective_status(a)} · {a.content}")
        layout = QVBoxLayout(box)
        if editable:
            fl = QFormLayout()
            content = QLineEdit(a.content)
            owner = QLineEdit(a.owner)
            dept = QLineEdit(a.department)
            deadline = QDateEdit(QDate.fromPython(a.deadline or date.today()))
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
            next_report = QDateEdit(QDate.fromPython(a.next_report_at or (a.deadline or date.today())))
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
            save.clicked.connect(lambda _=False: self._save_action(
                a.id, content.text(), owner.text(), dept.text(), deadline.date().toPython(),
                status_c.currentText(), category.currentText(), priority.currentText(),
                risk.currentText(), progress.value(), impact.value(), next_report.date().toPython()))
            layout.addWidget(save)
            delete = QPushButton("删除此任务")
            delete.setObjectName("StopBtn")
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
                linked = core.Decision(meeting_id=meeting_id, content="人工补录的待办事项", source_text="会议后人工补录。", confirmed=True)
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
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.addWidget(QLabel("决策追踪看板"))
        layout.addWidget(QLabel("已逾期由系统根据截止日期自动计算；其他状态由人工确认与维护。"))

        self.overview = QHBoxLayout()
        layout.addLayout(self.overview)
        self.warn_label = QLabel("")
        layout.addWidget(self.warn_label)

        self.chart_area = QHBoxLayout()
        layout.addLayout(self.chart_area)

        self.status_area = QHBoxLayout()
        layout.addLayout(self.status_area)
        layout.addStretch(1)

    def _metric_box(self, title, value):
        box = QGroupBox(title)
        bl = QVBoxLayout(box)
        lab = QLabel(str(value))
        lab.setStyleSheet("font-size: 22px; font-weight: bold; color: #1f6feb;")
        bl.addWidget(lab)
        return box

    def refresh(self):
        # 概览
        while self.overview.count():
            item = self.overview.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        live = core._get_live_meeting()
        actions, decisions = [], []
        with core.SessionLocal() as db:
            if live is not None and live.processing_status == "进行中":
                self.warn_label.setText(f"🔴 实时处理中：{live.title}（看板同步刷新）")
            else:
                self.warn_label.setText("")
            actions = db.scalars(core.select(core.ActionItem).order_by(core.ActionItem.updated_at.desc())).all()
            decisions = db.scalars(core.select(core.Decision)).all()
        buckets = {s: [] for s in core.STATUSES}
        for a in actions:
            buckets[core.effective_status(a)].append(a)
        high_priority = [a for a in actions if a.priority == "高" and core.effective_status(a) != "已完成"]
        high_risk = [a for a in actions if a.risk_level == "高" and core.effective_status(a) != "已完成"]
        total_impact = sum(a.impact_amount or 0 for a in actions)
        confirmed = sum(1 for d in decisions if d.confirmed)
        self.overview.addWidget(self._metric_box("已确认决策", f"{confirmed}/{len(decisions)}"))
        self.overview.addWidget(self._metric_box("未完成高优任务", len(high_priority)))
        self.overview.addWidget(self._metric_box("未关闭高风险事项", len(high_risk)))
        self.overview.addWidget(self._metric_box("关联金额", core.format_amount(total_impact) if total_impact else "未填写"))

        # 预警
        today = date.today()
        overdue = [a for a in actions if core.effective_status(a) == "已逾期"]
        upcoming = [a for a in actions if a.deadline and a.deadline > today
                    and (a.deadline - today).days <= 3 and core.effective_status(a) != "已完成"]
        warns = []
        if overdue:
            warns.append(("error", f"⚠️ 逾期事项（{len(overdue)} 项）：" + "；".join(dict.fromkeys(a.content for a in overdue))))
        if upcoming:
            warns.append(("warn", f"⏰ 即将到期（3 天内，{len(upcoming)} 项）：" + "；".join(dict.fromkeys(a.content for a in upcoming))))
        self.warn_label.setText("\n".join(w[1] for w in warns))

        # 趋势图
        while self.chart_area.count():
            item = self.chart_area.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        try:
            from collections import defaultdict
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
                self.chart_area.addWidget(view)
        except Exception as e:
            self.chart_area.addWidget(QLabel(f"趋势图不可用：{e}"))

        # 状态分组
        while self.status_area.count():
            item = self.status_area.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for status in core.STATUSES:
            box = QGroupBox(status)
            bl = QVBoxLayout(box)
            bl.addWidget(QLabel(str(len(buckets[status]))))
            for a in buckets[status]:
                bl.addWidget(QLabel(
                    f"{a.content}\n负责人：{a.owner}（{a.department}）｜优先级 {a.priority}｜风险 {a.risk_level}｜进度 {a.progress}%\n"
                    f"截止：{a.deadline or '未设'}｜下次汇报：{a.next_report_at or '未设置'}"))
                if core.can_edit():
                    btn = QPushButton("删除此任务")
                    btn.setObjectName("StopBtn")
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
        ("实时流式处理", RealtimePage),
        ("会议管理", MeetingListPage),
        ("会议处理", ProcessingPage),
        ("会议详情", DetailPage),
        ("决策追踪看板", DashboardPage),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("会议纪要管家")
        self.resize(1100, 760)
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
        cfg_act = QAction("讯飞开放平台配置", self)
        cfg_act.triggered.connect(lambda: SettingsDialog(self).exec())
        settings_menu.addAction(cfg_act)

        help_menu = menubar.addMenu("帮助")
        about_act = QAction("关于", self)
        about_act.triggered.connect(lambda: AboutDialog(self).exec())
        help_menu.addAction(about_act)

        # 侧边栏 + 主区
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        self.nav = QListWidget()
        self.nav.setFixedWidth(180)
        for name, _ in self.PAGES:
            self.nav.addItem(QListWidgetItem(name))
        self.nav.currentRowChanged.connect(self._switch)
        root.addWidget(self.nav)

        self.stack = QStackedWidget()
        self.pages = []
        for _, cls in self.PAGES:
            page = cls(self)
            self.pages.append(page)
            self.stack.addWidget(page)
        root.addWidget(self.stack, 1)

        self.statusBar().showMessage(core.config_summary())
        self.nav.setCurrentRow(0)
        self._switch(0)

    def _switch(self, idx):
        if 0 <= idx < len(self.pages):
            # 离开旧页面
            if hasattr(self.stack.currentWidget(), "deactivate"):
                self.stack.currentWidget().deactivate()
            self.stack.setCurrentIndex(idx)
            page = self.pages[idx]
            if hasattr(page, "activate"):
                page.activate()

    def _logout(self):
        core.logout_user()
        core.reset_rt_state()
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
    # 登录循环
    while True:
        dlg = LoginDialog()
        if dlg.exec() == QDialog.Accepted:
            break
        else:
            # 关闭登录框则退出
            return
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
