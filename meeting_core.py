"""会议纪要管家 — 核心业务逻辑（桌面版可复用模块，无任何 Streamlit / WebRTC 依赖）。

本模块集中保存原 ``app.py`` 的全部业务功能：数据库模型、讯飞长语音/实时语音转写、
星火大模型摘要与决策抽取、实时内存缓冲区、决策/任务追踪、Word 导出、角色权限等。
桌面 GUI（desktop_app.py）与本模块解耦：GUI 仅调用这里的函数与全局状态，不触碰识别细节。

原网页版中「浏览器麦克风（streamlit-webrtc）」在桌面环境下改为 ``sounddevice`` 采集
（与「系统内部音频」共用一套采集链路），其余逻辑保持完全一致。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import queue
import re
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Generator, Protocol

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


APP_DIR = Path(__file__).parent
load_dotenv(APP_DIR / ".env")
DATA_DIR = APP_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "meeting_butler.db"
ALLOWED_SUFFIXES = {".mp3", ".wav", ".m4a"}
STATUSES = ["待确认", "进行中", "已完成", "已逾期"]


class Base(DeclarativeBase):
    pass


class Meeting(Base):
    __tablename__ = "meetings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(120))
    audio_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    processing_status: Mapped[str] = mapped_column(String(30), default="待处理")
    transcript: Mapped[str] = mapped_column(Text, default="")
    summary: Mapped[str] = mapped_column(Text, default="")
    error_message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    segments: Mapped[list["TranscriptSegment"]] = relationship(
        back_populates="meeting", cascade="all, delete-orphan"
    )
    decisions: Mapped[list["Decision"]] = relationship(
        back_populates="meeting", cascade="all, delete-orphan"
    )


class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id"))
    sequence: Mapped[int] = mapped_column(Integer)
    start_time: Mapped[str] = mapped_column(String(20))
    end_time: Mapped[str] = mapped_column(String(20))
    text: Mapped[str] = mapped_column(Text)
    segment_summary: Mapped[str] = mapped_column(Text)
    displayed: Mapped[bool] = mapped_column(Boolean, default=False)
    is_partial: Mapped[bool] = mapped_column(Boolean, default=False)
    meeting: Mapped["Meeting"] = relationship(back_populates="segments")


class Decision(Base):
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id"))
    content: Mapped[str] = mapped_column(Text)
    source_text: Mapped[str] = mapped_column(Text)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    meeting: Mapped["Meeting"] = relationship(back_populates="decisions")
    actions: Mapped[list["ActionItem"]] = relationship(
        back_populates="decision", cascade="all, delete-orphan"
    )
    logs: Mapped[list["DecisionLog"]] = relationship(
        back_populates="decision", cascade="all, delete-orphan"
    )


class ActionItem(Base):
    __tablename__ = "action_items"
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
    __tablename__ = "action_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    action_id: Mapped[int] = mapped_column(ForeignKey("action_items.id"))
    operation: Mapped[str] = mapped_column(String(60))
    detail: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    action: Mapped["ActionItem"] = relationship(back_populates="logs")


class DecisionLog(Base):
    __tablename__ = "decision_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    decision_id: Mapped[int] = mapped_column(ForeignKey("decisions.id"))
    operation: Mapped[str] = mapped_column(String(60))
    detail: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    decision: Mapped["Decision"] = relationship(back_populates="logs")


engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


@dataclass(frozen=True)
class SegmentPayload:
    start_time: str
    end_time: str
    text: str
    summary: str


@dataclass(frozen=True)
class DecisionPayload:
    content: str
    source_text: str
    task: str
    owner: str
    deadline: date | None


class SpeechService(Protocol):
    def transcribe(self, audio_path: str | None) -> list[SegmentPayload]: ...


class IntelligenceService(Protocol):
    def analyze(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload]]: ...


DEMO_SEGMENTS = [
    SegmentPayload("00:00", "00:42", "王总：今天聚焦新一代供应链协同平台的上线进度、预算和关键风险，请各负责人只汇报需要管理层决策的事项。", "明确会议范围：上线进度、预算与关键风险。"),
    SegmentPayload("00:43", "01:35", "张敏：核心订单模块已完成联调，原计划八月十五日上线。当前风险是供应商主数据还缺少华东区域两家合作方的确认。", "核心模块可按计划上线，但供应商主数据存在缺口。"),
    SegmentPayload("01:36", "02:25", "李浩：为避免影响上线，建议本周启动专项清洗，并由采购部在周五前确认两家合作方的主数据。", "建议启动数据清洗，采购部周五前完成供应商确认。"),
    SegmentPayload("02:26", "03:15", "王总：同意这个方案。采购部负责人陈琳牵头，周五下班前给我书面确认；信息部同步准备灰度发布预案。", "形成决策：陈琳负责供应商确认；信息部准备灰度发布预案。"),
    SegmentPayload("03:16", "04:05", "赵强：预算方面，专项清洗预计增加十二万元。若按灰度发布，可以控制在年度 IT 预备费以内。", "专项费用预计十二万元，可由年度 IT 预备费覆盖。"),
    SegmentPayload("04:06", "04:55", "王总：批准使用预备费，但费用使用要按周汇报。项目上线日期仍定在八月十五日，不再调整。", "批准预算并确认八月十五日上线，要求每周汇报费用。"),
]


class DemoSpeechService:
    def transcribe(self, audio_path: str | None) -> list[SegmentPayload]:
        return DEMO_SEGMENTS


class DemoIntelligenceService:
    def analyze(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload]]:
        summary = "管理层确认供应链协同平台于8月15日上线，批准12万元数据清洗专项预算。采购部负责供应商主数据确认，信息部准备灰度发布预案，并按周汇报费用。"
        decisions = [
            DecisionPayload("启动供应商主数据专项清洗，确保不影响8月15日上线。", "王总：同意这个方案。采购部负责人陈琳牵头，周五下班前给我书面确认；信息部同步准备灰度发布预案。", "确认华东区域两家合作方的供应商主数据并提交书面确认。", "陈琳", date.today() + timedelta(days=4)),
            DecisionPayload("信息部采用灰度发布方式，为8月15日上线做好预案。", "信息部同步准备灰度发布预案。", "编制并评审供应链平台灰度发布预案。", "赵强", date.today() + timedelta(days=7)),
            DecisionPayload("批准12万元专项清洗预算，从年度IT预备费列支。", "王总：批准使用预备费，但费用使用要按周汇报。", "建立专项费用周报并在每周例会上汇报。", "张敏", date.today() + timedelta(days=7)),
        ]
        return summary, decisions


def generate_xunfei_signa(app_id: str, secret_key: str, ts: str) -> str:
    """Generate HMAC-SHA1 signature required by iFlyTek ASR API."""
    md5_hex = hashlib.md5((app_id + ts).encode("utf-8")).hexdigest()
    digest = hmac.new(secret_key.encode("utf-8"), md5_hex.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("utf-8")


def format_timestamp_ms(ms: int) -> str:
    seconds = ms // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _has_meaningful_text(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text or ""))


def get_audio_duration_ms(audio_path: str) -> int:
    try:
        from mutagen import File as MutagenFile
    except ImportError:
        return _estimate_duration_ms(audio_path)
    try:
        audio = MutagenFile(audio_path)
        if audio is not None and getattr(audio.info, "length", None):
            return max(1, int(round(audio.info.length * 1000)))
    except Exception:
        return _estimate_duration_ms(audio_path)
    return _estimate_duration_ms(audio_path)


def _estimate_duration_ms(audio_path: str) -> int:
    file_size = os.path.getsize(audio_path)
    return max(1, (file_size * 8) // 128)


def _transcode_to_wav_16k_mono(src_path: str) -> str:
    try:
        import miniaudio
        import numpy as np
    except ImportError as e:
        raise RuntimeError(
            "音频转码依赖缺失（miniaudio / numpy），无法将录音转为 16kHz/16bit/单声道 PCM。"
            "请执行：pip install miniaudio numpy"
        ) from e

    try:
        wi = miniaudio.wav_get_file_info(src_path)
        if wi.sample_rate == 16000 and wi.nchannels == 1 and wi.sample_width == 2:
            return src_path
    except Exception:
        pass

    dst = Path(tempfile.gettempdir()) / f"xunfei_asr_{Path(src_path).stem}.wav"
    if dst.exists():
        return str(dst)

    info = miniaudio.get_file_info(src_path)
    src_sr = info.sample_rate
    src_nch = info.nchannels
    target_sr = 16000
    chunk_secs = 10
    chunk_frames = src_sr * chunk_secs * src_nch

    with wave.open(str(dst), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)

        for raw in miniaudio.stream_file(src_path, frames_to_read=chunk_frames):
            arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, src_nch)
            if src_nch > 1:
                arr = arr.mean(axis=1).astype(np.float64)
            else:
                arr = arr[:, 0].astype(np.float64)
            old_n = len(arr)
            new_n = int(old_n * target_sr / src_sr)
            old_idx = np.linspace(0, old_n - 1, old_n)
            new_idx = np.linspace(0, old_n - 1, new_n)
            arr = np.interp(new_idx, old_idx, arr)
            arr = np.clip(arr, -32768, 32767).astype(np.int16)
            wf.writeframes(arr.tobytes())

    return str(dst)


class XunfeiSliceIdGenerator:
    def __init__(self) -> None:
        self._chars = list("aaaaaaaaaa")

    def next_id(self) -> str:
        for i in range(len(self._chars) - 1, -1, -1):
            if self._chars[i] != "z":
                self._chars[i] = chr(ord(self._chars[i]) + 1)
                break
            self._chars[i] = "a"
        return "".join(self._chars)


def split_transcript(transcript: str) -> list[SegmentPayload]:
    sentences = [item.strip() for item in re.split(r"(?<=[。！？!?])", transcript) if item.strip()]
    if not sentences:
        sentences = [transcript.strip()]
    segments: list[SegmentPayload] = []
    for index, sentence in enumerate(sentences, start=1):
        start_seconds = (index - 1) * 20
        end_seconds = start_seconds + 20
        start = f"{start_seconds // 60:02d}:{start_seconds % 60:02d}"
        end = f"{end_seconds // 60:02d}:{end_seconds % 60:02d}"
        segments.append(SegmentPayload(start, end, sentence, "正在生成片段摘要…"))
    return segments


class XunfeiSpeechService:
    """iFlyTek long-form audio transcription service (长语音转写 API)."""

    BASE_URL = "https://raasr.xfyun.cn/api"
    SLICE_SIZE = 10 * 1024 * 1024

    def __init__(self, app_id: str, secret_key: str):
        self.app_id = app_id
        self.secret_key = secret_key

    def _params(self, ts: str, **extra) -> dict[str, str]:
        signa = generate_xunfei_signa(self.app_id, self.secret_key, ts)
        params = {"app_id": self.app_id, "signa": signa, "ts": ts}
        params.update(extra)
        return params

    @staticmethod
    def _check(resp_json: dict, action: str, request_params: dict | None = None) -> None:
        if resp_json.get("ok") != 0:
            detail = (
                resp_json.get("failed")
                or resp_json.get("err_no")
                or resp_json.get("desc")
                or resp_json.get("message")
                or "未知错误"
            )
            hint = ""
            detail_str = str(detail)
            if "appId" in detail_str or "应用信息" in detail_str:
                hint = (
                    "｜排查建议：① 确认 IFLYTEK_APP_ID 是控制台'我的应用'里的真实 APPID；"
                    "② 确认该应用已开通'长语音转写（语音转写）'服务；"
                    "③ 确认 IFLYTEK_ASR_SECRET_KEY 对应的是这个 APPID 的 ASR 密钥。"
                )
            elif "鉴权" in detail_str or "signa" in detail_str.lower() or "auth" in detail_str.lower():
                hint = "｜排查建议：检查 IFLYTEK_ASR_SECRET_KEY 是否与 APPID 匹配，以及系统时间是否准确（讯飞签名对时间敏感）。"
            elif "file_len" in detail_str.lower() or "duration" in detail_str.lower() or "26610" in detail_str:
                hint = (
                    "｜排查建议：duration 字段值不合法（讯飞要求为毫秒，且需与 fileSize 匹配）。"
                    "请确认已安装 mutagen 依赖，或先用 ffmpeg 重编码音频为 16kHz/16bit 单声道 WAV 再上传。"
                )
            debug = ""
            if request_params:
                safe = {k: ("***" if "signa" in k or "secret" in k else v) for k, v in request_params.items()}
                debug = f"｜请求参数: {safe}｜返回: {resp_json}"
            raise RuntimeError(f"讯飞{action}失败：{detail}{hint}{debug}")

    def transcribe(self, audio_path: str | None) -> list[SegmentPayload]:
        if not audio_path or not Path(audio_path).exists():
            raise RuntimeError("未找到上传的音频文件，无法进行语音识别。")
        try:
            import requests as req
        except ImportError as error:
            raise RuntimeError("缺少 requests 依赖。请执行：pip install -r requirements.txt") from error

        ts = str(int(time.time()))
        audio_path = _transcode_to_wav_16k_mono(audio_path)
        file_size = os.path.getsize(audio_path)
        file_name = Path(audio_path).name
        language = os.getenv("ASR_LANGUAGE", "zh")
        if Path(audio_path).suffix.lower() == ".wav":
            duration_ms = (file_size - 44) * 1000 // 32000
        else:
            duration_ms = get_audio_duration_ms(audio_path)

        if duration_ms < 60_000:
            raise RuntimeError(
                f"音频时长仅 {duration_ms / 1000:.1f} 秒，讯飞长语音转写要求音频时长至少 1 分钟。"
                "请上传更长的会议录音（建议 5 分钟以上）。"
            )
        estimated_bitrate_kbps = (file_size * 8) / duration_ms
        if estimated_bitrate_kbps > 512:
            raise RuntimeError(
                f"音频比特率异常（{estimated_bitrate_kbps:.0f} kbps），"
                "讯飞长语音转写不接受。建议先用 ffmpeg 重编码为 16kHz/16bit 单声道 WAV 再上传。"
            )

        slice_num = math.ceil(file_size / self.SLICE_SIZE)
        prepare_data = self._params(ts, file_len=str(file_size), file_name=file_name, slice_num=str(slice_num))
        resp = req.post(f"{self.BASE_URL}/prepare", data=prepare_data, timeout=30)
        result = resp.json()
        self._check(result, "预处理", prepare_data)
        task_id = result["data"]

        generator = XunfeiSliceIdGenerator()
        with open(audio_path, "rb") as handle:
            while True:
                chunk = handle.read(self.SLICE_SIZE)
                if not chunk:
                    break
                upload_data = self._params(ts, task_id=task_id, slice_id=generator.next_id())
                resp = req.post(
                    f"{self.BASE_URL}/upload",
                    data=upload_data,
                    files={"content": (file_name, chunk, "application/octet-stream")},
                    timeout=120,
                )
                result = resp.json()
                self._check(result, "分片上传", upload_data)

        merge_data = self._params(ts, task_id=task_id, file_name=file_name)
        resp = req.post(f"{self.BASE_URL}/merge", data=merge_data, timeout=30)
        result = resp.json()
        self._check(result, "文件合并", merge_data)

        for _ in range(120):
            time.sleep(5)
            progress_data = self._params(ts, task_id=task_id)
            resp = req.post(f"{self.BASE_URL}/getProgress", data=progress_data, timeout=30)
            result = resp.json()
            self._check(result, "查询进度", progress_data)
            raw = result.get("data", "")
            if isinstance(raw, str) and raw.startswith("{"):
                status = json.loads(raw).get("status", 0)
            else:
                status = int(raw) if raw else 0
            if status == 9:
                break
        else:
            raise RuntimeError("讯飞语音转写超时（10 分钟内未完成），请稍后重试或检查音频时长。")

        result_data = self._params(ts, task_id=task_id)
        resp = req.post(f"{self.BASE_URL}/getResult", data=result_data, timeout=60)
        result = resp.json()
        self._check(result, "获取结果", result_data)

        raw_segments = json.loads(result["data"])
        segments: list[SegmentPayload] = []
        for item in raw_segments:
            text = (item.get("onebest") or "").strip()
            if not text:
                continue
            segments.append(SegmentPayload(
                format_timestamp_ms(int(item.get("bg", 0))),
                format_timestamp_ms(int(item.get("ed", 0))),
                text,
                "正在生成片段摘要…",
            ))
        if not segments:
            raise RuntimeError("讯飞返回了空转写结果，请检查音频内容和服务状态。")
        return segments


# ---------------------------------------------------------------------------
# 实时转写共享状态（桌面端全局单例；讯飞 RTASR 同一 APPID 同时只能保持一个连接）
# ---------------------------------------------------------------------------

# 麦克风（sounddevice 采集）音频队列与停止信号
_MIC_AUDIO_QUEUE: queue.Queue[bytes | None] = queue.Queue(maxsize=2000)
_MIC_STOP_EVENT = threading.Event()
_MIC_AUDIO_STATS = {"bytes": 0, "rms_max": 0.0, "frames": 0, "sample_rate": 16000, "channels": 1}
_MIC_AUDIO_STATS_LOCK = threading.Lock()
_MIC_DEBUG_WAV: wave.Wave_write | None = None
_MIC_DEBUG_WAV_LOCK = threading.Lock()
_MIC_DEBUG_PATH: Path | None = None

# 系统内部音频（声卡回环/虚拟声卡）实时队列与统计
_INTERNAL_AUDIO_QUEUE: queue.Queue[bytes | None] = queue.Queue(maxsize=2000)
_INTERNAL_AUDIO_STOP_EVENT = threading.Event()
_INTERNAL_AUDIO_STATS = {"bytes": 0, "rms_max": 0.0, "frames": 0}
_INTERNAL_AUDIO_STATS_LOCK = threading.Lock()


class _RealtimeLiveBuffer:
    """实时转写内存共享缓冲区：解耦「界面显示」与「数据库落库」。

    后台识别线程每收到一帧识别结果就调用 ``update()``；用户点击停止时立即
    ``mark_stopped()`` 冻结缓冲区，此后即使后台仍有 in-flight 结果也不再更新显示；
    界面每秒读取 ``snapshot()`` 渲染，天然支持「逐字识别」与「识别中…」提示。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.segments: list[dict] = []
        self.stop_requested = False

    def reset(self) -> None:
        with self._lock:
            self.segments = []
            self.stop_requested = False

    def update(self, display: list) -> None:
        with self._lock:
            if self.stop_requested:
                return
            self.segments = [
                {
                    "start": s.start_time,
                    "end": s.end_time,
                    "text": s.text,
                    "is_partial": (not s.end_time) or s.text.rstrip().endswith("▍"),
                }
                for s in display
            ]

    def mark_stopped(self) -> None:
        with self._lock:
            self.stop_requested = True

    def snapshot(self) -> tuple[list[dict], bool]:
        with self._lock:
            return list(self.segments), self.stop_requested


_RT_LIVE = _RealtimeLiveBuffer()


def _pcm_rms(pcm: bytes) -> float:
    import math
    n = len(pcm) // 2
    if n == 0:
        return 0.0
    sum_sq = sum(
        int.from_bytes(pcm[i : i + 2], "little", signed=True) ** 2
        for i in range(0, len(pcm), 2)
    )
    return math.sqrt(sum_sq / n)


def _start_mic_debug_wav() -> None:
    global _MIC_DEBUG_WAV, _MIC_DEBUG_PATH
    with _MIC_DEBUG_WAV_LOCK:
        if _MIC_DEBUG_WAV is not None:
            try:
                _MIC_DEBUG_WAV.close()
            except Exception:
                pass
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        _MIC_DEBUG_PATH = UPLOAD_DIR / f"mic_debug_{uuid.uuid4().hex[:10]}.wav"
        try:
            _MIC_DEBUG_WAV = wave.open(str(_MIC_DEBUG_PATH), "wb")
            _MIC_DEBUG_WAV.setnchannels(1)
            _MIC_DEBUG_WAV.setsampwidth(2)
            _MIC_DEBUG_WAV.setframerate(16000)
        except Exception as exc:
            print(f"[MIC Processor] debug wav open error: {exc}")
            _MIC_DEBUG_WAV = None


def _write_mic_debug_pcm(pcm: bytes) -> None:
    with _MIC_DEBUG_WAV_LOCK:
        if _MIC_DEBUG_WAV is not None:
            try:
                _MIC_DEBUG_WAV.writeframes(pcm)
            except Exception as exc:
                print(f"[MIC Processor] debug wav write error: {exc}")


def _close_mic_debug_wav() -> None:
    global _MIC_DEBUG_WAV, _MIC_DEBUG_PATH
    with _MIC_DEBUG_WAV_LOCK:
        if _MIC_DEBUG_WAV is not None:
            try:
                _MIC_DEBUG_WAV.close()
            except Exception:
                pass
            _MIC_DEBUG_WAV = None
            print(f"[MIC Processor] debug wav saved: {_MIC_DEBUG_PATH}")


def _list_input_audio_devices() -> list[dict[str, object]]:
    """枚举本机可用音频输入设备（含回环/虚拟设备）。"""
    try:
        import sounddevice as sd
    except Exception as exc:
        print(f"[_list_input_audio_devices] import error: {exc}")
        return []
    try:
        devices = sd.query_devices()
        inputs: list[dict[str, object]] = []
        loopback_keywords = [
            "立体声混音", "stereo mix", "wave out", "cable output", "cable",
            "blackhole", "soundflower", "monitor", "loopback", "回环",
        ]
        for idx, dev in enumerate(devices):
            max_in = int(dev.get("max_input_channels", 0))
            if max_in > 0:
                name = str(dev.get("name", ""))
                is_loopback = any(kw in name.lower() for kw in loopback_keywords)
                inputs.append({
                    "index": idx,
                    "name": name,
                    "channels": max_in,
                    "is_loopback": is_loopback,
                })
        return inputs
    except Exception as exc:
        print(f"[_list_input_audio_devices] error: {exc}")
        return []


def _mic_audio_callback(indata: object, frames: int, time_info: object, status: object) -> None:
    """sounddevice InputStream 回调：将麦克风 16kHz 单声道 int16 PCM 推入识别队列。"""
    if _MIC_STOP_EVENT.is_set():
        return
    try:
        pcm = indata.tobytes()  # type: ignore[union-attr]
        rms = _pcm_rms(pcm)
        with _MIC_AUDIO_STATS_LOCK:
            _MIC_AUDIO_STATS["bytes"] += len(pcm)
            _MIC_AUDIO_STATS["frames"] += 1
            if rms > _MIC_AUDIO_STATS["rms_max"]:
                _MIC_AUDIO_STATS["rms_max"] = rms
        _write_mic_debug_pcm(pcm)
        while True:
            try:
                _MIC_AUDIO_QUEUE.put(pcm, timeout=0.005)
                break
            except queue.Full:
                try:
                    _MIC_AUDIO_QUEUE.get_nowait()
                except queue.Empty:
                    pass
    except Exception as exc:
        print(f"[_mic_audio_callback] error: {exc}")


def _internal_audio_callback(
    indata: object, frames: int, time_info: object, status: object
) -> None:
    """sounddevice InputStream 回调：将系统内部音频 16kHz 单声道 int16 PCM 推入识别队列。"""
    if _INTERNAL_AUDIO_STOP_EVENT.is_set():
        return
    try:
        pcm = indata.tobytes()  # type: ignore[union-attr]
        rms = _pcm_rms(pcm)
        with _INTERNAL_AUDIO_STATS_LOCK:
            _INTERNAL_AUDIO_STATS["bytes"] += len(pcm)
            _INTERNAL_AUDIO_STATS["frames"] += 1
            if rms > _INTERNAL_AUDIO_STATS["rms_max"]:
                _INTERNAL_AUDIO_STATS["rms_max"] = rms
        while True:
            try:
                _INTERNAL_AUDIO_QUEUE.put(pcm, timeout=0.005)
                break
            except queue.Full:
                try:
                    _INTERNAL_AUDIO_QUEUE.get_nowait()
                except queue.Empty:
                    pass
    except Exception as exc:
        print(f"[_internal_audio_callback] error: {exc}")


class XunfeiRealtimeSpeechService:
    """iFlyTek real-time streaming ASR service via WebSocket (实时语音转写 API)."""

    RTASR_URL = "wss://rtasr.xfyun.cn/v1/ws"
    FRAME_SIZE = 1280
    FRAME_INTERVAL = 0.04
    _connection_lock = threading.Lock()

    def __init__(self, app_id: str, api_key: str):
        self.app_id = app_id
        self.api_key = api_key

    def _build_ws_url(self) -> str:
        ts = str(int(time.time()))
        signa = generate_xunfei_signa(self.app_id, self.api_key, ts)
        from urllib.parse import urlencode
        params = urlencode({"appid": self.app_id, "ts": ts, "signa": signa})
        return f"{self.RTASR_URL}?{params}"

    @staticmethod
    def _extract_text(data_str: str) -> tuple[str, int, int, str]:
        parsed = json.loads(data_str)
        st = parsed.get("cn", {}).get("st", {})
        bg = int(st.get("bg", 0))
        ed = int(st.get("ed", 0))
        seg_type = st.get("type", "1")
        words: list[str] = []
        for rt in st.get("rt", []):
            for ws_item in rt.get("ws", []):
                for cw in ws_item.get("cw", []):
                    w = cw.get("w", "")
                    if w:
                        words.append(w)
        return "".join(words), bg, ed, seg_type

    def transcribe_stream(self, audio_path: str) -> Generator[list[SegmentPayload], None, None]:
        if not audio_path or not Path(audio_path).exists():
            raise RuntimeError("未找到音频文件，无法进行实时语音转写。")
        try:
            import websocket
        except ImportError:
            raise RuntimeError("缺少 websocket-client 依赖。请执行：pip install websocket-client")

        if not XunfeiRealtimeSpeechService._connection_lock.acquire(blocking=False):
            raise RuntimeError(
                "已有实时转写任务在运行。讯飞 RTASR 同一 APPID 同时只能保持一个连接，"
                "请等待当前任务完成，或关闭其他窗口。"
            )
        ws_app: websocket.WebSocketApp | None = None
        try:
            wav_path = _transcode_to_wav_16k_mono(audio_path)
            with wave.open(wav_path, "rb") as wf:
                pcm_data = wf.readframes(wf.getnframes())

            ws_url = self._build_ws_url()
            result_queue: queue.Queue[tuple[str, object]] = queue.Queue()
            handshake = threading.Event()

            def on_message(_ws, message: str) -> None:
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    return
                action = data.get("action")
                if action == "started" and data.get("code") == "0":
                    handshake.set()
                elif action == "result" and data.get("code") == "0":
                    result_queue.put(("result", data["data"]))
                elif action == "error":
                    result_queue.put(("error", f"{data.get('desc', '未知错误')}（code={data.get('code')}）"))

            def on_error(_ws, error: Exception) -> None:
                err_str = str(error)
                err_type = type(error).__name__
                is_close = (
                    "opcode=8" in err_str or "close" in err_str.lower()
                    or "rcode=1000" in err_str or "rcode=1001" in err_str
                    or "1000" in err_str or "ConnectionClosed" in err_type
                    or "websocket" in err_type.lower()
                )
                if is_close:
                    return
                result_queue.put(("error", err_str))

            def on_close(_ws, _status, _msg) -> None:
                result_queue.put(("done", None))

            def on_open(_ws) -> None:
                def _send() -> None:
                    handshake.wait(timeout=10)
                    if not handshake.is_set():
                        result_queue.put(("error", "WebSocket 握手超时，请检查网络或凭据。"))
                        return
                    for i in range(0, len(pcm_data), self.FRAME_SIZE):
                        chunk = pcm_data[i:i + self.FRAME_SIZE]
                        if len(chunk) < self.FRAME_SIZE:
                            chunk += b"\x00" * (self.FRAME_SIZE - len(chunk))
                        _ws.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
                        time.sleep(self.FRAME_INTERVAL)
                    _ws.send(json.dumps({"end": True}))
                threading.Thread(target=_send, daemon=True).start()

            ws_app = websocket.WebSocketApp(
                ws_url, on_open=on_open, on_message=on_message,
                on_error=on_error, on_close=on_close,
            )
            ws_thread = threading.Thread(target=ws_app.run_forever, daemon=True)
            ws_thread.start()

            segments: list[SegmentPayload] = []
            cur_text = ""
            cur_bg = 0
            last_partial_text = ""
            last_partial_bg = 0

            while True:
                try:
                    msg_type, payload = result_queue.get(timeout=120)
                except queue.Empty:
                    raise RuntimeError("实时转写超时（2 分钟无数据返回），请检查网络连接或音频内容。")

                if msg_type == "error":
                    raise RuntimeError(f"讯飞实时转写失败：{payload}")
                if msg_type == "done":
                    break
                if msg_type != "result":
                    continue

                try:
                    text, bg, ed, seg_type = self._extract_text(payload)  # type: ignore[arg-type]
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue

                if seg_type == "0":
                    if _has_meaningful_text(text):
                        segments.append(SegmentPayload(
                            format_timestamp_ms(bg), format_timestamp_ms(ed) if ed else "",
                            text, "正在生成片段摘要…",
                        ))
                    cur_text = ""
                    last_partial_text = ""
                else:
                    cur_text = text
                    cur_bg = bg
                    if _has_meaningful_text(text):
                        last_partial_text = text
                        last_partial_bg = bg

                display = segments[:]
                if _has_meaningful_text(cur_text):
                    display.append(SegmentPayload(
                        format_timestamp_ms(cur_bg), "",
                        cur_text + " ▍", "正在识别…",
                    ))
                yield display

            final_text = cur_text if _has_meaningful_text(cur_text) else last_partial_text
            final_bg = cur_bg if _has_meaningful_text(cur_text) else last_partial_bg
            if _has_meaningful_text(final_text):
                segments.append(SegmentPayload(
                    format_timestamp_ms(final_bg), "", final_text, "正在生成片段摘要…",
                ))
            if segments:
                yield segments[:]
        finally:
            if ws_app is not None:
                try:
                    ws_app.close()
                except Exception:
                    pass
            XunfeiRealtimeSpeechService._connection_lock.release()

    def transcribe_stream_from_queue(
        self,
        audio_queue: queue.Queue[bytes | None],
        stop_event: threading.Event | None = None,
    ) -> Generator[list[SegmentPayload], None, None]:
        try:
            import websocket
        except ImportError:
            raise RuntimeError("缺少 websocket-client 依赖。请执行：pip install websocket-client")

        if not XunfeiRealtimeSpeechService._connection_lock.acquire(blocking=False):
            raise RuntimeError(
                "已有实时转写任务在运行。讯飞 RTASR 同一 APPID 同时只能保持一个连接，"
                "请等待当前任务完成，或关闭其他窗口。"
            )
        ws_app: websocket.WebSocketApp | None = None
        try:
            ws_url = self._build_ws_url()
            result_queue: queue.Queue[tuple[str, object]] = queue.Queue()
            handshake = threading.Event()

            def on_message(_ws, message: str) -> None:
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    return
                action = data.get("action")
                if action == "started" and data.get("code") == "0":
                    handshake.set()
                elif action == "result" and data.get("code") == "0":
                    result_queue.put(("result", data["data"]))
                elif action == "error":
                    result_queue.put(("error", f"{data.get('desc', '未知错误')}（code={data.get('code')}）"))

            def on_error(_ws, error: Exception) -> None:
                err_str = str(error)
                err_type = type(error).__name__
                is_close = (
                    "opcode=8" in err_str or "close" in err_str.lower()
                    or "rcode=1000" in err_str or "rcode=1001" in err_str
                    or "1000" in err_str or "ConnectionClosed" in err_type
                    or "websocket" in err_type.lower()
                )
                if is_close:
                    return
                result_queue.put(("error", err_str))

            def on_close(_ws, _status, _msg) -> None:
                result_queue.put(("done", None))

            def on_open(_ws) -> None:
                def _send() -> None:
                    try:
                        handshake.wait(timeout=10)
                        if not handshake.is_set():
                            result_queue.put(("error", "WebSocket 握手超时，请检查网络或凭据。"))
                            return
                        if stop_event is not None and stop_event.is_set():
                            return
                        buffer = b""
                        empty_loops = 0
                        while True:
                            if stop_event is not None and stop_event.is_set():
                                break
                            try:
                                chunk = audio_queue.get(timeout=0.2)
                            except queue.Empty:
                                empty_loops += 1
                                if empty_loops > 10 and not buffer:
                                    break
                                continue
                            if chunk is None:
                                break
                            if stop_event is not None and stop_event.is_set():
                                break
                            empty_loops = 0
                            buffer += chunk
                            while len(buffer) >= self.FRAME_SIZE:
                                try:
                                    _ws.send(buffer[: self.FRAME_SIZE], opcode=websocket.ABNF.OPCODE_BINARY)
                                except Exception:
                                    break
                                buffer = buffer[self.FRAME_SIZE :]
                                time.sleep(self.FRAME_INTERVAL)
                        if stop_event is None or not stop_event.is_set():
                            try:
                                if buffer:
                                    if len(buffer) < self.FRAME_SIZE:
                                        buffer += b"\x00" * (self.FRAME_SIZE - len(buffer))
                                    try:
                                        _ws.send(buffer[: self.FRAME_SIZE], opcode=websocket.ABNF.OPCODE_BINARY)
                                    except Exception:
                                        pass
                                _ws.send(json.dumps({"end": True}))
                            except Exception:
                                pass
                            time.sleep(0.1)
                        try:
                            _ws.close()
                        except Exception:
                            pass
                    except Exception as exc:
                        print(f"[RTASR _send] error: {exc}")

                threading.Thread(target=_send, daemon=True).start()

            ws_app = websocket.WebSocketApp(
                ws_url, on_open=on_open, on_message=on_message,
                on_error=on_error, on_close=on_close,
            )
            ws_thread = threading.Thread(target=ws_app.run_forever, daemon=True)
            ws_thread.start()

            segments: list[SegmentPayload] = []
            cur_text = ""
            cur_bg = 0
            last_partial_text = ""
            last_partial_bg = 0
            halted_by_user = False

            overall_deadline = time.time() + 120
            while True:
                if stop_event is not None and stop_event.is_set():
                    halted_by_user = True
                    try:
                        ws_app.close()
                    except Exception:
                        pass
                    while True:
                        try:
                            result_queue.get_nowait()
                        except queue.Empty:
                            break
                    break
                try:
                    msg_type, payload = result_queue.get(timeout=0.5)
                except queue.Empty:
                    if time.time() > overall_deadline:
                        raise RuntimeError("实时转写超时（2 分钟无数据返回），请检查网络连接或音频内容。")
                    continue

                if msg_type == "error":
                    raise RuntimeError(f"讯飞实时转写失败：{payload}")
                if msg_type == "done":
                    break
                if msg_type != "result":
                    continue

                try:
                    text, bg, ed, seg_type = self._extract_text(payload)  # type: ignore[arg-type]
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue

                if seg_type == "0":
                    if _has_meaningful_text(text):
                        segments.append(SegmentPayload(
                            format_timestamp_ms(bg), format_timestamp_ms(ed) if ed else "",
                            text, "正在生成片段摘要…",
                        ))
                    cur_text = ""
                    last_partial_text = ""
                else:
                    cur_text = text
                    cur_bg = bg
                    if _has_meaningful_text(text):
                        last_partial_text = text
                        last_partial_bg = bg

                display = segments[:]
                if _has_meaningful_text(cur_text):
                    display.append(SegmentPayload(
                        format_timestamp_ms(cur_bg), "",
                        cur_text + " ▍", "正在识别…",
                    ))

                if stop_event is not None and stop_event.is_set():
                    halted_by_user = True
                    try:
                        ws_app.close()
                    except Exception:
                        pass
                    while True:
                        try:
                            result_queue.get_nowait()
                        except queue.Empty:
                            break
                    break

                yield display

            if not halted_by_user:
                final_text = cur_text if _has_meaningful_text(cur_text) else last_partial_text
                final_bg = cur_bg if _has_meaningful_text(cur_text) else last_partial_bg
                if _has_meaningful_text(final_text):
                    segments.append(SegmentPayload(
                        format_timestamp_ms(final_bg), "", final_text, "正在生成片段摘要…",
                    ))
                if segments:
                    yield segments[:]
        finally:
            if ws_app is not None:
                try:
                    ws_app.close()
                except Exception:
                    pass
            XunfeiRealtimeSpeechService._connection_lock.release()


class XunfeiIntelligenceService:
    """iFlyTek Spark (星火) LLM service for meeting summary and action extraction."""

    SPARK_URL = "https://spark-api-open.xf-yun.com/v1/chat/completions"

    def __init__(self, api_password: str):
        self.api_password = api_password

    def analyze(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload]]:
        try:
            import requests as req
        except ImportError as error:
            raise RuntimeError("缺少 requests 依赖。请执行：pip install -r requirements.txt") from error
        transcript = "\n".join(item.text for item in segments)
        prompt = f"""请根据以下中文会议转写，生成严格 JSON 对象，禁止编造。

JSON 格式：
{{
  \"summary\": \"不超过180字的高管会议摘要\",
  \"segment_summaries\": [\"按原句顺序对应的简短摘要\"],
  \"decisions\": [
    {{
      \"content\": \"明确决策结论\",
      \"source_text\": \"支持该决策的原文\",
      \"task\": \"可执行待办\",
      \"owner\": \"负责人；没有则填未指定\",
      \"deadline\": \"YYYY-MM-DD；没有明确日期则填空字符串\"
    }}
  ]
}}

规则：只提取转写中明确表达的决策和待办；未明确的负责人或日期不得猜测。若没有决策，decisions 返回空数组。

会议转写：
{transcript}"""
        payload = {
            "model": os.getenv("LLM_PROVIDER", "4.0Ultra"),
            "messages": [
                {"role": "system", "content": "你是企业会议纪要助手，必须以 JSON 格式输出。"},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
        }
        headers = {
            "Authorization": f"Bearer {self.api_password}",
            "Content-Type": "application/json",
        }
        response = req.post(self.SPARK_URL, json=payload, headers=headers, timeout=120)
        result = response.json()
        if result.get("code") != 0:
            message = result.get("message", "星火大模型请求失败")
            raise RuntimeError(f"星火纪要生成失败：{message}")
        try:
            content = result["choices"][0]["message"]["content"]
            import re
            content = re.sub(r'^[\s]*`{1,3}(?:json)?[\s]*\n?', '', content, flags=re.IGNORECASE)
            content = re.sub(r'\n?[\s]*`{1,3}[\s]*$', '', content)
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                import re as _re, ast
                fixed = content
                fixed = _re.sub(r'(?<=[,{])\s*([\u4e00-\u9fff][\u4e00-\u9fff\w]*)\s*:', r'"\1":', fixed)
                fixed = _re.sub(r',\s*(?!")([\u4e00-\u9fff][^"\]]*?)(?=\s*[,}\]])', r',"\1"', fixed)
                try:
                    data = json.loads(fixed)
                except json.JSONDecodeError:
                    parsed = ast.literal_eval(content)
                    if isinstance(parsed, list) and len(parsed) > 0:
                        parsed = parsed[0]
                    if not isinstance(parsed, dict):
                        raise ValueError("解析结果不是字典")
                    data = parsed
                if '决策' in data and 'decisions' not in data:
                    data['decisions'] = data.pop('决策')
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError, SyntaxError) as error:
            detail = result.get("choices", [{}])[0].get("message", {}).get("content", repr(result))
            raise RuntimeError(f"星火未返回可解析的 JSON 纪要结果。原始返回: {detail}") from error
        summaries = data.get("segment_summaries", [])
        for index, segment in enumerate(segments):
            if index < len(summaries) and isinstance(summaries[index], str) and summaries[index].strip():
                segments[index] = SegmentPayload(segment.start_time, segment.end_time, segment.text, summaries[index].strip())
            else:
                segments[index] = SegmentPayload(segment.start_time, segment.end_time, segment.text, "会议转写片段。")
        decisions: list[DecisionPayload] = []
        for item in data.get("decisions", []):
            if not isinstance(item, dict) or not item.get("content"):
                continue
            raw_deadline = str(item.get("deadline") or "").strip()
            try:
                deadline = date.fromisoformat(raw_deadline) if raw_deadline else None
            except ValueError:
                deadline = None
            decisions.append(DecisionPayload(
                content=str(item.get("content", "")).strip(),
                source_text=str(item.get("source_text", "未提供原文依据")).strip(),
                task=str(item.get("task", item.get("content", ""))).strip(),
                owner=str(item.get("owner", "未指定")).strip() or "未指定",
                deadline=deadline,
            ))
        summary = str(data.get("summary", "未生成摘要。") or "").strip()
        if not summary:
            preview = transcript[:120].replace("\n", " ")
            if len(transcript) > 120:
                preview += "…"
            summary = f"转写内容较短，未生成有效摘要。原文：{preview}" if preview else "未生成摘要（转写内容为空）。"
        return summary, decisions


def get_services() -> tuple[SpeechService, IntelligenceService]:
    app_id = os.getenv("IFLYTEK_APP_ID", "").strip()
    asr_key = os.getenv("IFLYTEK_ASR_SECRET_KEY", "").strip()
    llm_key = os.getenv("IFLYTEK_API_PASSWORD", "").strip()
    if app_id and asr_key and llm_key:
        if any("\u4e00" <= ch <= "\u9fff" for ch in app_id + asr_key + llm_key):
            raise RuntimeError(
                "讯飞配置格式无效：请在讯飞开放平台控制台获取真实的 APPID、ASR 密钥和星火 APIPassword，"
                "不要保留中文占位文字。"
            )
        return XunfeiSpeechService(app_id, asr_key), XunfeiIntelligenceService(llm_key)
    return DemoSpeechService(), DemoIntelligenceService()


# ---------------------------------------------------------------------------
# 数据库初始化与迁移
# ---------------------------------------------------------------------------

def init_db(seed_demo: bool = False) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    Base.metadata.create_all(engine)
    migrate_action_item_schema()
    migrate_transcript_segments_schema()
    migrate_meetings_schema()
    if seed_demo:
        with SessionLocal() as db:
            if db.scalar(select(Meeting.id).limit(1)) is None:
                seed_demo_meeting(db)


def migrate_transcript_segments_schema() -> None:
    with engine.begin() as connection:
        rows = connection.exec_driver_sql("PRAGMA table_info(transcript_segments)").fetchall()
        existing = {row[1] for row in rows}
        if "is_partial" not in existing:
            connection.exec_driver_sql(
                "ALTER TABLE transcript_segments ADD COLUMN is_partial BOOLEAN NOT NULL DEFAULT 0"
            )


def migrate_meetings_schema() -> None:
    with engine.begin() as connection:
        rows = connection.exec_driver_sql("PRAGMA table_info(meetings)").fetchall()
        existing = {row[1] for row in rows}
        if "error_message" not in existing:
            connection.exec_driver_sql(
                "ALTER TABLE meetings ADD COLUMN error_message TEXT NOT NULL DEFAULT ''"
            )


def migrate_action_item_schema() -> None:
    required_columns = {
        "category": "VARCHAR(30) NOT NULL DEFAULT '执行'",
        "priority": "VARCHAR(10) NOT NULL DEFAULT '中'",
        "risk_level": "VARCHAR(10) NOT NULL DEFAULT '低'",
        "department": "VARCHAR(60) NOT NULL DEFAULT '未指定'",
        "impact_amount": "FLOAT",
        "progress": "INTEGER NOT NULL DEFAULT 0",
        "next_report_at": "DATE",
    }
    with engine.begin() as connection:
        rows = connection.exec_driver_sql("PRAGMA table_info(action_items)").fetchall()
        existing = {row[1] for row in rows}
        for name, definition in required_columns.items():
            if name not in existing:
                connection.exec_driver_sql(f"ALTER TABLE action_items ADD COLUMN {name} {definition}")


def seed_demo_meeting(db: Session) -> None:
    speech, intelligence = DemoSpeechService(), DemoIntelligenceService()
    segments = speech.transcribe(None)
    summary, decisions = intelligence.analyze(segments)
    meeting = Meeting(title="高管项目例会：供应链协同平台上线决策", processing_status="已完成", summary=summary)
    meeting.transcript = "\n".join(f"[{item.start_time}-{item.end_time}] {item.text}" for item in segments)
    db.add(meeting)
    db.flush()
    for index, item in enumerate(segments, start=1):
        db.add(TranscriptSegment(meeting_id=meeting.id, sequence=index, start_time=item.start_time, end_time=item.end_time, text=item.text, segment_summary=item.summary, displayed=True))
    for item in decisions:
        decision = Decision(meeting_id=meeting.id, content=item.content, source_text=item.source_text, confirmed=True)
        db.add(decision)
        db.flush()
        db.add(DecisionLog(decision_id=decision.id, operation="系统初始化", detail="示例会议决策已预确认。"))
        action = ActionItem(decision_id=decision.id, content=item.task, owner=item.owner, deadline=item.deadline, status="进行中")
        db.add(action)
        db.flush()
        db.add(ActionLog(action_id=action.id, operation="系统初始化", detail="系统根据示例会议生成任务，等待人工跟踪。"))
    db.commit()


def get_meeting(db: Session, meeting_id: int) -> Meeting | None:
    return db.get(Meeting, meeting_id)


def is_overdue(action: ActionItem) -> bool:
    return action.status != "已完成" and action.deadline is not None and action.deadline < date.today()


def effective_status(action: ActionItem) -> str:
    return "已逾期" if is_overdue(action) else action.status


def create_meeting(title: str, file_path: str) -> tuple[bool, str, int | None]:
    """创建会议并保存上传的音频文件（file_path 为已落盘到 uploads 的文件路径）。"""
    title = title.strip()
    if not title:
        return False, "请输入会议标题。", None
    if not file_path or not Path(file_path).exists():
        return False, "请选择 MP3、WAV 或 M4A 音频文件。", None
    suffix = Path(file_path).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        return False, "仅支持 MP3、WAV、M4A 格式。", None
    with SessionLocal() as db:
        meeting = Meeting(title=title, audio_path=file_path, processing_status="待处理")
        db.add(meeting)
        db.commit()
        return True, "会议已创建，可开始准实时处理。", meeting.id


def delete_meeting(meeting_id: int) -> tuple[bool, str]:
    """删除会议及其级联数据（转写片段、决策、任务、日志）。如果该会议正在进行实时流式处理，先停止并清理状态。"""
    try:
        with SessionLocal() as db:
            m = db.get(Meeting, meeting_id)
            if not m:
                return False, "会议不存在。"
            # 若删除的是当前实时会议，先清理实时状态，避免后续逻辑引用已删除记录
            if RT_STATE.get("meeting_id") == meeting_id:
                reset_rt_state()
            db.delete(m)
            db.commit()
        return True, "会议已删除。"
    except Exception as exc:
        return False, f"删除失败：{exc}"


def prepare_meeting(db: Session, meeting: Meeting) -> None:
    if meeting.segments:
        return
    speech, intelligence = get_services()
    segments = speech.transcribe(meeting.audio_path)
    summary, decisions = intelligence.analyze(segments)
    meeting.summary = summary
    meeting.transcript = "\n".join(f"[{item.start_time}-{item.end_time}] {item.text}" for item in segments)
    for index, item in enumerate(segments, start=1):
        db.add(TranscriptSegment(meeting_id=meeting.id, sequence=index, start_time=item.start_time, end_time=item.end_time, text=item.text, segment_summary=item.summary, displayed=False))
    for item in decisions:
        already = db.scalar(
            select(Decision).where(
                Decision.meeting_id == meeting.id,
                Decision.content == item.content,
            )
        )
        if already:
            continue
        decision = Decision(meeting_id=meeting.id, content=item.content, source_text=item.source_text, confirmed=False)
        db.add(decision)
        db.flush()
        db.add(DecisionLog(decision_id=decision.id, operation="AI 辅助抽取", detail="系统从会议文本中抽取决策，等待人工确认。"))
        dup_action = db.scalar(
            select(ActionItem).where(
                ActionItem.decision_id == decision.id,
                ActionItem.content == item.task,
            )
        )
        if dup_action:
            continue
        action = ActionItem(decision_id=decision.id, content=item.task, owner=item.owner, deadline=item.deadline, status="待确认")
        db.add(action)
        db.flush()
        db.add(ActionLog(action_id=action.id, operation="AI 辅助抽取", detail="系统从会议文本中抽取任务，等待人工确认。"))
    meeting.processing_status = "处理中"
    db.commit()


def _persist_realtime_segments(db: Session, meeting: Meeting, segments: list[SegmentPayload]) -> tuple[int, bool]:
    existing = db.scalars(
        select(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting.id)
    ).all()
    seen: dict[tuple[str, str], TranscriptSegment] = {}
    partial_row: TranscriptSegment | None = None
    for s in existing:
        if s.is_partial:
            partial_row = s
        else:
            seen[(s.start_time, s.text[:24])] = s
    seq = len([s for s in existing if not s.is_partial])
    has_partial = False

    for seg in segments:
        raw_text = seg.text.rstrip()
        is_partial = (not seg.end_time) or raw_text.endswith("▍")
        summary = seg.summary or ("正在识别…" if is_partial else "会议转写片段。")
        if is_partial:
            has_partial = True
            if partial_row is None:
                partial_row = TranscriptSegment(
                    meeting_id=meeting.id, sequence=999_999,
                    start_time=seg.start_time or "LIVE", end_time="",
                    text=raw_text, segment_summary=summary, displayed=True, is_partial=True,
                )
                db.add(partial_row)
            else:
                partial_row.start_time = seg.start_time or partial_row.start_time
                partial_row.text = raw_text
                partial_row.segment_summary = summary
                partial_row.is_partial = True
            continue

        key = (seg.start_time, seg.text[:24])
        if key in seen:
            row = seen[key]
            if row.segment_summary != summary:
                row.segment_summary = summary
            continue
        seq += 1
        db.add(TranscriptSegment(
            meeting_id=meeting.id, sequence=seq,
            start_time=seg.start_time, end_time=seg.end_time,
            text=raw_text, segment_summary=summary, displayed=True, is_partial=False,
        ))

    if not has_partial and partial_row is not None:
        db.delete(partial_row)

    db.commit()
    return seq, has_partial


def _extract_rule_owner(text: str) -> str:
    patterns = [
        r"由([^，。！？\s]{2,4}?)负责",
        r"由([^，。！？\s]{2,4}?)牵头",
        r"([^，。！？\s]{2,4}?)负责",
        r"([^，。！？\s]{2,4}?)牵头",
        r"负责人(?:为|是)?[:：]?\s*([^，。！？\s]{2,4})",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            candidate = m.group(1).strip()
            if candidate and candidate not in {"会议", "大家", "我们", "公司", "部门", "信息部", "采购部"}:
                return candidate
    return "未指定"


def _extract_rule_deadline(text: str) -> date | None:
    today = date.today()
    weekday_map = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
    m = re.search(r"(本周|下周|下下周)?(一|二|三|四|五|六|日|天)前", text)
    if m:
        prefix, wd = m.group(1) or "本周", m.group(2)
        target = weekday_map[wd]
        delta = target - today.weekday()
        if prefix == "下周":
            delta += 7
        elif prefix == "下下周":
            delta += 14
        if delta < 0:
            delta += 7
        return today + timedelta(days=delta)
    m = re.search(r"(\d{1,2})月(\d{1,2})[日号]", text)
    if m:
        try:
            return date(today.year, int(m.group(1)), int(m.group(2)))
        except ValueError:
            pass
    m = re.search(r"(\d{1,2})天内", text)
    if m:
        return today + timedelta(days=int(m.group(1)))
    return None


def _rule_extract_decisions(segments: list[SegmentPayload]) -> list[DecisionPayload]:
    action_keywords = ["负责", "牵头", "确认", "完成", "提交", "准备", "批准", "同意", "上线",
                       "启动", "执行", "落实", "跟进", "审核", "审批", "报备", "协调", "推动"]
    decisions: list[DecisionPayload] = []
    for seg in segments:
        text = seg.text.rstrip().rstrip("▍").strip()
        if not _has_meaningful_text(text):
            continue
        if not any(kw in text for kw in action_keywords):
            continue
        owner = _extract_rule_owner(text)
        deadline = _extract_rule_deadline(text)
        decisions.append(DecisionPayload(
            content=text, source_text=text, task=text, owner=owner, deadline=deadline,
        ))
    return decisions


def _upsert_decisions(db: Session, meeting: Meeting, decisions: list[DecisionPayload], operation: str = "实时流式抽取") -> int:
    added = 0
    for item in decisions:
        if not item.content:
            continue
        if db.scalar(select(Decision).where(Decision.meeting_id == meeting.id, Decision.content == item.content)):
            continue
        decision = Decision(meeting_id=meeting.id, content=item.content,
                            source_text=item.source_text, confirmed=False)
        db.add(decision)
        db.flush()
        db.add(DecisionLog(decision_id=decision.id, operation=operation,
                           detail="实时转写过程中由系统增量抽取决策，等待人工确认。"))
        dup = db.scalar(
            select(ActionItem)
            .join(Decision, Decision.id == ActionItem.decision_id)
            .where(Decision.meeting_id == meeting.id, ActionItem.content == item.task)
        )
        if dup:
            continue
        action = ActionItem(decision_id=decision.id, content=item.task,
                            owner=item.owner, deadline=item.deadline, status="待确认")
        db.add(action)
        db.flush()
        db.add(ActionLog(action_id=action.id, operation=operation,
                         detail="实时转写过程中由系统增量生成任务，等待人工确认。"))
        added += 1
    db.commit()
    return added


def log_change(db: Session, action: ActionItem, operation: str, detail: str) -> None:
    db.add(ActionLog(action_id=action.id, operation=operation, detail=detail))


def log_decision_change(db: Session, decision: Decision, operation: str, detail: str) -> None:
    db.add(DecisionLog(decision_id=decision.id, operation=operation, detail=detail))


def format_amount(amount: float | None) -> str:
    return f"¥{amount:,.0f}" if amount is not None else "未填写"


def export_docx(meeting: Meeting, decisions: list[Decision], actions: list[ActionItem]) -> bytes:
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
    doc.add_heading("一、会议摘要", level=1)
    doc.add_paragraph(meeting.summary or "会议尚未完成处理。")
    doc.add_heading("二、决策结论", level=1)
    for index, decision in enumerate(decisions, start=1):
        doc.add_paragraph(f"{index}. {decision.content}")
        doc.add_paragraph(f"原文依据：{decision.source_text}")
    doc.add_heading("三、待办事项跟踪", level=1)
    table = doc.add_table(rows=1, cols=8)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for cell, text in zip(table.rows[0].cells, ["任务", "负责人/部门", "类型", "优先级/风险", "进度", "截止日期", "下次汇报", "状态"]):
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
    doc.add_heading("四、会议转写全文", level=1)
    doc.add_paragraph(meeting.transcript or "暂无转写内容。")
    output = APP_DIR / "data" / f"meeting_{meeting.id}_minutes.docx"
    doc.save(output)
    return output.read_bytes()


# ---------------------------------------------------------------------------
# 实时流式处理（后台线程 + 内存缓冲区 + 停止控制）
# ---------------------------------------------------------------------------

def _incremental_analyze(meeting_id: int, segments: list[SegmentPayload], llm_key: str) -> int:
    finalized = [s for s in segments if s.end_time and not s.text.rstrip().endswith("▍")]
    if not finalized:
        return 0
    if llm_key:
        try:
            llm = XunfeiIntelligenceService(llm_key)
            summary, decisions = llm.analyze(finalized)
        except Exception:
            decisions = _rule_extract_decisions(finalized)
            summary = "实时转写中（规则兜底抽取，星火大模型调用失败，已自动降级）。"
    else:
        decisions = _rule_extract_decisions(finalized)
        summary = "实时转写中（规则兜底抽取，未配置星火大模型）。"

    with SessionLocal() as db:
        m = db.get(Meeting, meeting_id)
        if m is None:
            return 0
        m.summary = summary
        m.transcript = "\n".join(f"[{s.start_time}-{s.end_time}] {s.text}" for s in finalized)
        added = _upsert_decisions(db, m, decisions, operation="实时流式抽取")
        db.commit()
    return added


def _finalize_realtime_meeting(meeting_id: int, llm_key: str, *, source: str) -> None:
    with SessionLocal() as db:
        m = db.get(Meeting, meeting_id)
        if m is None:
            return

        db.execute(
            delete(TranscriptSegment).where(
                TranscriptSegment.meeting_id == meeting_id,
                TranscriptSegment.is_partial == True,
            )
        )

        rows = db.scalars(
            select(TranscriptSegment)
            .where(TranscriptSegment.meeting_id == meeting_id, TranscriptSegment.is_partial == False)
            .order_by(TranscriptSegment.sequence)
        ).all()
        finalized_all = [
            SegmentPayload(
                start_time=r.start_time, end_time=r.end_time,
                text=r.text, summary=r.segment_summary or "会议转写片段。",
            )
            for r in rows
        ]

        if not finalized_all:
            if source == "mic":
                with _MIC_AUDIO_STATS_LOCK:
                    total_bytes = _MIC_AUDIO_STATS["bytes"]
                    rms_max = _MIC_AUDIO_STATS["rms_max"]
                if total_bytes == 0:
                    hint = "未收到麦克风音频。请确认已选择可用的麦克风输入设备并允许录音。"
                elif rms_max < 50:
                    hint = "检测到的麦克风音量过低（接近静音），未识别到有效语音。请检查麦克风是否正常工作。"
                else:
                    hint = "未识别到语音内容。请确认发音清晰、环境噪声较小、网络正常。"
            elif source == "internal":
                with _INTERNAL_AUDIO_STATS_LOCK:
                    total_bytes = _INTERNAL_AUDIO_STATS["bytes"]
                    rms_max = _INTERNAL_AUDIO_STATS["rms_max"]
                if total_bytes == 0:
                    hint = "未收到系统内部音频。请确认已选择正确的回环/虚拟音频设备。"
                elif rms_max < 50:
                    hint = "检测到的系统内部音频音量过低（接近静音），未识别到有效语音。请检查设备是否正在播放声音。"
                else:
                    hint = "未识别到语音内容。请确认所选设备有声音输出、发音清晰、网络正常。"
            else:
                hint = "未识别到语音内容。请确认音频文件包含清晰人声、格式为 mp3/wav/m4a，或改用「麦克风录音」方式重试。"
            m.summary = hint
            m.transcript = ""
            m.error_message = hint
            m.processing_status = "已完成"
            db.commit()
            return

        if llm_key:
            try:
                llm = XunfeiIntelligenceService(llm_key)
                summary, decisions = llm.analyze(finalized_all)
                operation = "实时流式抽取（定稿）"
            except Exception as exc:
                decisions = _rule_extract_decisions(finalized_all)
                summary = f"最终纪要生成未成功：{exc}。已使用规则兜底抽取待确认任务。"
                operation = "实时流式抽取（规则兜底）"
        else:
            decisions = _rule_extract_decisions(finalized_all)
            summary = "未配置星火大模型，已使用规则兜底抽取待确认任务。"
            operation = "实时流式抽取（规则兜底）"

        m.summary = summary
        m.transcript = "\n".join(f"[{s.start_time}-{s.end_time}] {s.text}" for s in finalized_all)
        _upsert_decisions(db, m, decisions, operation=operation)
        _persist_realtime_segments(db, m, finalized_all)
        m.processing_status = "已完成"
        db.commit()


def _run_realtime_processing(meeting_id: int, audio_path: str, app_id: str, asr_key: str, llm_key: str) -> None:
    try:
        service = XunfeiRealtimeSpeechService(app_id, asr_key)
        final_segments: list[SegmentPayload] = []
        last_final_count = 0
        last_analyze_ts = time.time()

        for segments in service.transcribe_stream(audio_path):
            final_segments = segments
            with SessionLocal() as db:
                m = db.get(Meeting, meeting_id)
                if m is None:
                    break
                _persist_realtime_segments(db, m, segments)
            final_count = len([s for s in segments if s.end_time and not s.text.rstrip().endswith("▍")])
            now = time.time()
            if (final_count - last_final_count >= 1 and now - last_analyze_ts >= 4) or (now - last_analyze_ts >= 15):
                _incremental_analyze(meeting_id, segments, llm_key)
                last_final_count = final_count
                last_analyze_ts = now
            time.sleep(0.001)

        with SessionLocal() as db:
            m = db.get(Meeting, meeting_id)
            if m is None:
                return
            finalized_all = [s for s in final_segments if s.end_time and not s.text.rstrip().endswith("▍")]
            if not finalized_all:
                finalized_all = final_segments
            if not finalized_all:
                hint = "未识别到语音内容。请确认音频文件包含清晰人声、格式为 mp3/wav/m4a，或改用「麦克风录音」方式重试。"
                m.summary = hint
                m.transcript = ""
                m.error_message = hint
                m.processing_status = "已完成"
                db.commit()
                return
            if llm_key:
                try:
                    llm = XunfeiIntelligenceService(llm_key)
                    summary, decisions = llm.analyze(finalized_all)
                    operation = "实时流式抽取（定稿）"
                except Exception as exc:
                    decisions = _rule_extract_decisions(finalized_all)
                    summary = f"最终纪要生成未成功：{exc}。已使用规则兜底抽取待确认任务。"
                    operation = "实时流式抽取（规则兜底）"
            else:
                decisions = _rule_extract_decisions(finalized_all)
                summary = "未配置星火大模型，已使用规则兜底抽取待确认任务。"
                operation = "实时流式抽取（规则兜底）"
            m.summary = summary
            m.transcript = "\n".join(f"[{s.start_time}-{s.end_time}] {s.text}" for s in finalized_all)
            _upsert_decisions(db, m, decisions, operation=operation)
            _persist_realtime_segments(db, m, finalized_all)
            m.processing_status = "已完成"
            db.commit()
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        with SessionLocal() as db:
            m = db.get(Meeting, meeting_id)
            if m is not None:
                m.processing_status = "已完成"
                m.error_message = err
                m.summary = f"实时处理失败：{err}（部分转写内容可能已保存，可前往会议详情查看）。"
                db.commit()


def _run_mic_realtime_processing(meeting_id: int, device_index: int | None, app_id: str, asr_key: str, llm_key: str) -> None:
    """在后台线程中执行麦克风实时流式转写与增量决策抽取（sounddevice 采集）。"""
    try:
        import sounddevice as sd

        while not _MIC_AUDIO_QUEUE.empty():
            try:
                _MIC_AUDIO_QUEUE.get_nowait()
            except queue.Empty:
                break
        _MIC_STOP_EVENT.clear()
        _RT_LIVE.reset()
        with _MIC_AUDIO_STATS_LOCK:
            _MIC_AUDIO_STATS.update({"bytes": 0, "rms_max": 0.0, "frames": 0, "sample_rate": 16000, "channels": 1})
        _start_mic_debug_wav()

        service = XunfeiRealtimeSpeechService(app_id, asr_key)
        last_final_count = 0
        last_analyze_ts = time.time()

        stream = sd.InputStream(
            samplerate=16000, channels=1, dtype="int16",
            callback=_mic_audio_callback, device=device_index, blocksize=None,
        )
        with stream:
            for segments in service.transcribe_stream_from_queue(_MIC_AUDIO_QUEUE, stop_event=_MIC_STOP_EVENT):
                if _MIC_STOP_EVENT.is_set():
                    break
                _RT_LIVE.update(segments)
                with SessionLocal() as db:
                    m = db.get(Meeting, meeting_id)
                    if m is None:
                        break
                    _persist_realtime_segments(db, m, segments)
                    db.commit()
                final_count = len([s for s in segments if s.end_time and not s.text.rstrip().endswith("▍")])
                now = time.time()
                if (final_count - last_final_count >= 1 and now - last_analyze_ts >= 4) or (now - last_analyze_ts >= 15):
                    _incremental_analyze(meeting_id, segments, llm_key)
                    last_final_count = final_count
                    last_analyze_ts = now
                time.sleep(0.001)

        if _MIC_STOP_EVENT.is_set():
            _RT_LIVE.mark_stopped()
        _finalize_realtime_meeting(meeting_id, llm_key, source="mic")
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        with SessionLocal() as db:
            m = db.get(Meeting, meeting_id)
            if m is not None:
                m.processing_status = "已完成"
                m.error_message = err
                m.summary = f"实时处理失败：{err}（部分转写内容可能已保存，可前往会议详情查看）。"
                db.commit()
    finally:
        _close_mic_debug_wav()


def _run_internal_realtime_processing(meeting_id: int, device_index: int | None, app_id: str, asr_key: str, llm_key: str) -> None:
    """在后台线程中执行系统内部音频实时流式转写与增量决策抽取（sounddevice 采集）。"""
    try:
        import sounddevice as sd

        while not _INTERNAL_AUDIO_QUEUE.empty():
            try:
                _INTERNAL_AUDIO_QUEUE.get_nowait()
            except queue.Empty:
                break
        _INTERNAL_AUDIO_STOP_EVENT.clear()
        _RT_LIVE.reset()
        with _INTERNAL_AUDIO_STATS_LOCK:
            _INTERNAL_AUDIO_STATS.update({"bytes": 0, "rms_max": 0.0, "frames": 0})

        stream = sd.InputStream(
            samplerate=16000, channels=1, dtype="int16",
            callback=_internal_audio_callback, device=device_index, blocksize=None,
        )
        with stream:
            service = XunfeiRealtimeSpeechService(app_id, asr_key)
            last_final_count = 0
            last_analyze_ts = time.time()
            for segments in service.transcribe_stream_from_queue(_INTERNAL_AUDIO_QUEUE, stop_event=_INTERNAL_AUDIO_STOP_EVENT):
                if _INTERNAL_AUDIO_STOP_EVENT.is_set():
                    break
                _RT_LIVE.update(segments)
                with SessionLocal() as db:
                    m = db.get(Meeting, meeting_id)
                    if m is None:
                        break
                    _persist_realtime_segments(db, m, segments)
                    db.commit()
                final_count = len([s for s in segments if s.end_time and not s.text.rstrip().endswith("▍")])
                now = time.time()
                if (final_count - last_final_count >= 1 and now - last_analyze_ts >= 4) or (now - last_analyze_ts >= 15):
                    _incremental_analyze(meeting_id, segments, llm_key)
                    last_final_count = final_count
                    last_analyze_ts = now
                time.sleep(0.001)

        if _INTERNAL_AUDIO_STOP_EVENT.is_set():
            _RT_LIVE.mark_stopped()
        _finalize_realtime_meeting(meeting_id, llm_key, source="internal")
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        with SessionLocal() as db:
            m = db.get(Meeting, meeting_id)
            if m is not None:
                m.processing_status = "已完成"
                m.error_message = err
                m.summary = f"实时处理失败：{err}（部分转写内容可能已保存，可前往会议详情查看）。"
                db.commit()


# ---------------------------------------------------------------------------
# 实时任务全局状态（替代原 Streamlit session_state）
# ---------------------------------------------------------------------------

RT_STATE: dict = {
    "meeting_id": None,
    "mode": None,          # "file" | "mic" | "internal"
    "mic_stopped": False,
    "internal_stopped": False,
}


def _get_live_meeting() -> Meeting | None:
    active_id = RT_STATE.get("meeting_id")
    if not active_id:
        return None
    with SessionLocal() as db:
        return db.get(Meeting, active_id)


def reset_rt_state() -> None:
    RT_STATE.update(meeting_id=None, mode=None, mic_stopped=False, internal_stopped=False)
    _RT_LIVE.reset()
    _MIC_STOP_EVENT.clear()
    _INTERNAL_AUDIO_STOP_EVENT.clear()


def _make_meeting(title: str, audio_path: str | None) -> int:
    with SessionLocal() as db:
        meeting = Meeting(
            title=title.strip() or "实时流式会议",
            audio_path=audio_path,
            processing_status="进行中",
            summary="实时转写进行中…",
            transcript="",
            error_message="",
        )
        db.add(meeting)
        db.commit()
        db.refresh(meeting)
        return meeting.id


def start_realtime_file(title: str, audio_path: str, app_id: str, asr_key: str, llm_key: str) -> int:
    meeting_id = _make_meeting(title, audio_path)
    RT_STATE.update(meeting_id=meeting_id, mode="file", mic_stopped=False, internal_stopped=False)
    _RT_LIVE.reset()
    threading.Thread(
        target=_run_realtime_processing,
        args=(meeting_id, audio_path, app_id, asr_key, llm_key),
        daemon=True,
    ).start()
    return meeting_id


def start_realtime_mic(title: str, device_index: int | None, app_id: str, asr_key: str, llm_key: str) -> int:
    meeting_id = _make_meeting(title, None)
    RT_STATE.update(meeting_id=meeting_id, mode="mic", mic_stopped=False, internal_stopped=False)
    threading.Thread(
        target=_run_mic_realtime_processing,
        args=(meeting_id, device_index, app_id, asr_key, llm_key),
        daemon=True,
    ).start()
    return meeting_id


def start_realtime_internal(title: str, device_index: int | None, app_id: str, asr_key: str, llm_key: str) -> int:
    meeting_id = _make_meeting(title, None)
    RT_STATE.update(meeting_id=meeting_id, mode="internal", mic_stopped=False, internal_stopped=False)
    threading.Thread(
        target=_run_internal_realtime_processing,
        args=(meeting_id, device_index, app_id, asr_key, llm_key),
        daemon=True,
    ).start()
    return meeting_id


def stop_realtime_mic() -> None:
    _MIC_STOP_EVENT.set()
    _RT_LIVE.mark_stopped()
    while not _MIC_AUDIO_QUEUE.empty():
        try:
            _MIC_AUDIO_QUEUE.get_nowait()
        except queue.Empty:
            break
    RT_STATE["mic_stopped"] = True


def stop_realtime_internal() -> None:
    _INTERNAL_AUDIO_STOP_EVENT.set()
    _RT_LIVE.mark_stopped()
    while not _INTERNAL_AUDIO_QUEUE.empty():
        try:
            _INTERNAL_AUDIO_QUEUE.get_nowait()
        except queue.Empty:
            break
    RT_STATE["internal_stopped"] = True


# ---------------------------------------------------------------------------
# 角色与登录（面向企业高管：高管看概览，秘书可维护）
# ---------------------------------------------------------------------------

DEMO_USERS = {
    "exec": {"password": "exec123", "role": "高管", "name": "高管用户"},
    "sec": {"password": "sec123", "role": "秘书", "name": "秘书用户"},
}

CURRENT_USER: dict | None = None


def login_user(username: str, password: str) -> dict | None:
    """校验演示账号，成功返回用户字典并写入 CURRENT_USER，失败返回 None。"""
    info = DEMO_USERS.get((username or "").strip())
    if info and info["password"] == password:
        global CURRENT_USER
        CURRENT_USER = {"username": (username or "").strip(), **info}
        return CURRENT_USER
    return None


def logout_user() -> None:
    global CURRENT_USER
    CURRENT_USER = None


def current_user() -> dict | None:
    return CURRENT_USER


def current_role() -> str:
    user = current_user()
    return user["role"] if user else ""


def can_edit() -> bool:
    """秘书：可执行录入/编辑等操作性工作（创建/编辑会议、维护任务）。"""
    return current_role() == "秘书"


def can_confirm() -> bool:
    """高管：拥有决策终审权（确认/否决决策），秘书无此权限。"""
    return current_role() == "高管"


# ---------------------------------------------------------------------------
# 配置读写（桌面端通过「设置」对话框写入 .env）
# ---------------------------------------------------------------------------

def load_config() -> dict[str, str]:
    return {
        "app_id": os.getenv("IFLYTEK_APP_ID", "").strip(),
        "asr_key": os.getenv("IFLYTEK_ASR_SECRET_KEY", "").strip(),
        "llm_key": os.getenv("IFLYTEK_API_PASSWORD", "").strip(),
    }


def save_config(app_id: str, asr_key: str, llm_key: str) -> None:
    """将讯飞配置写入 .env 并同步到当前进程环境变量。"""
    env_path = APP_DIR / ".env"
    lines = []
    if env_path.exists():
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except Exception:
            lines = []
    keys = {"IFLYTEK_APP_ID", "IFLYTEK_ASR_SECRET_KEY", "IFLYTEK_API_PASSWORD"}
    kept = [ln for ln in lines if not (ln.split("=", 1)[0].strip() in keys)]
    kept.append(f"IFLYTEK_APP_ID={app_id.strip()}")
    kept.append(f"IFLYTEK_ASR_SECRET_KEY={asr_key.strip()}")
    kept.append(f"IFLYTEK_API_PASSWORD={llm_key.strip()}")
    env_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    os.environ["IFLYTEK_APP_ID"] = app_id.strip()
    os.environ["IFLYTEK_ASR_SECRET_KEY"] = asr_key.strip()
    os.environ["IFLYTEK_API_PASSWORD"] = llm_key.strip()


def config_summary() -> str:
    """返回当前配置状态的人类可读描述（供界面提示）。"""
    cfg = load_config()
    app_id, asr_key, llm_key = cfg["app_id"], cfg["asr_key"], cfg["llm_key"]
    has_chinese = bool(app_id) and any("\u4e00" <= ch <= "\u9fff" for ch in app_id + asr_key + llm_key)
    if app_id and asr_key and llm_key and not has_chinese:
        return "已检测到讯飞开放平台配置：将调用讯飞语音转写与星火大模型生成真实会议纪要。"
    if has_chinese:
        return "讯飞配置格式无效：请填写真实的 APPID、ASR 密钥和星火 APIPassword，不要填中文占位文字。"
    return "未检测到讯飞配置：当前为演示模式，系统会使用内置会议样例，而不会识别上传音频。"
