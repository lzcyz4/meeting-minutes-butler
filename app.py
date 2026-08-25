"""会议纪要管家：本地 Streamlit 演示版。

首版使用内置会议样例模拟 ASR 与大模型服务；替换服务实现即可接入真实云 API。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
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

import streamlit as st
from streamlit_autorefresh import st_autorefresh

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase, RTCConfiguration
    import av

    _STREAMLIT_WEBRTC_OK = True
except Exception as _webrtc_import_err:  # 浏览器实时麦克风组件可选；失败时回退到文件上传+明确提示
    webrtc_streamer = WebRtcMode = AudioProcessorBase = RTCConfiguration = None  # type: ignore[misc,assignment]
    av = None  # type: ignore[assignment]
    _STREAMLIT_WEBRTC_OK = False

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from dotenv import load_dotenv
from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, delete, select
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
    segments: Mapped[list[TranscriptSegment]] = relationship(back_populates="meeting", cascade="all, delete-orphan")
    decisions: Mapped[list[Decision]] = relationship(back_populates="meeting", cascade="all, delete-orphan")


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
    meeting: Mapped[Meeting] = relationship(back_populates="segments")


class Decision(Base):
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id"))
    content: Mapped[str] = mapped_column(Text)
    source_text: Mapped[str] = mapped_column(Text)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    meeting: Mapped[Meeting] = relationship(back_populates="decisions")
    actions: Mapped[list[ActionItem]] = relationship(back_populates="decision", cascade="all, delete-orphan")
    logs: Mapped[list[DecisionLog]] = relationship(back_populates="decision", cascade="all, delete-orphan")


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
    decision: Mapped[Decision | None] = relationship(back_populates="actions")
    logs: Mapped[list[ActionLog]] = relationship(back_populates="action", cascade="all, delete-orphan")


class ActionLog(Base):
    __tablename__ = "action_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    action_id: Mapped[int] = mapped_column(ForeignKey("action_items.id"))
    operation: Mapped[str] = mapped_column(String(60))
    detail: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    action: Mapped[ActionItem] = relationship(back_populates="logs")


class DecisionLog(Base):
    __tablename__ = "decision_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    decision_id: Mapped[int] = mapped_column(ForeignKey("decisions.id"))
    operation: Mapped[str] = mapped_column(String(60))
    detail: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    decision: Mapped[Decision] = relationship(back_populates="logs")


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
    """Generate HMAC-SHA1 signature required by iFlyTek ASR API.

    Algorithm: base64(hmac_sha1(secret_key, md5(app_id + ts)))
    """
    md5_hex = hashlib.md5((app_id + ts).encode("utf-8")).hexdigest()
    digest = hmac.new(secret_key.encode("utf-8"), md5_hex.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("utf-8")


def format_timestamp_ms(ms: int) -> str:
    """Convert milliseconds to MM:SS display format."""
    seconds = ms // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _has_meaningful_text(text: str) -> bool:
    """判断文本是否包含实质内容（中英文、数字），排除纯标点/空串。

    RTASR 的 partial 末尾常带标点（如"。"），用 ``str.strip()`` 判断会误认为
    有内容，导致空 final 覆盖已识别的完整句子。
    """
    import re
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text or ""))


def get_audio_duration_ms(audio_path: str) -> int:
    """Get actual audio duration in milliseconds for the iFlyTek prepare API.

    The long-form ASR API requires ``duration`` in **milliseconds** and rejects
    requests where the value is implausible relative to the file size.
    Estimating from file size alone is unreliable (MP3 bitrate varies,
    WAV header bytes differ, etc.), so we read the real duration from the
    file's metadata via ``mutagen`` and fall back to a 128 kbps MP3 estimate
    if mutagen is unavailable or fails to parse the file.
    """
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
    """Rough fallback: assume 128 kbps MP3 when mutagen cannot read the file."""
    file_size = os.path.getsize(audio_path)
    return max(1, (file_size * 8) // 128)  # 128 kbps → 16000 bytes/s


def _transcode_to_wav_16k_mono(src_path: str) -> str:
    """Transcode audio to 16 kHz / 16-bit / mono WAV for iFlyTek ASR upload.

    The iFlyTek long-form ASR API strictly validates that ``duration`` and
    ``fileSize`` are consistent.  For MP3/VBR input the server-side check can
    disagree with the client-side duration read by mutagen, resulting in
    ``file_len_illegal``.  Transcoding upfront to WAV makes the relationship
    between file size and duration deterministic (32000 bytes per second) and
    eliminates this class of error.

    Returns the path to the WAV file (cached in ``tempfile.gettempdir()``);
    if the source is already a 16k / mono / s16 WAV it is returned as-is.
    """
    try:
        import miniaudio
        import numpy as np
    except ImportError as e:
        # Do NOT silently fall back to the source path — sending a webm/opus
        # blob as raw PCM to iFlyTek RTASR produces garbled partials then a
        # server-side close (opcide=8 / data=b'\x03\xe8'). Fail loudly instead.
        raise RuntimeError(
            "音频转码依赖缺失（miniaudio / numpy），无法将录音转为 16kHz/16bit/单声道 PCM。"
            "请执行：pip install miniaudio numpy"
        ) from e

    # Quick check: already target format?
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
            # linear resample to target_sr
            old_n = len(arr)
            new_n = int(old_n * target_sr / src_sr)
            old_idx = np.linspace(0, old_n - 1, old_n)
            new_idx = np.linspace(0, old_n - 1, new_n)
            arr = np.interp(new_idx, old_idx, arr)
            arr = np.clip(arr, -32768, 32767).astype(np.int16)
            wf.writeframes(arr.tobytes())

    return str(dst)


class XunfeiSliceIdGenerator:
    """Generate sequential slice IDs for iFlyTek audio chunk upload.

    Initial ID is ``aaaaaaaaaa``; each call advances by one character position,
    wrapping ``z`` back to ``a`` with carry — same scheme the official SDK uses.
    """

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
    """Create displayable pseudo-time segments from the real ASR transcript."""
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
    """iFlyTek long-form audio transcription service (长语音转写 API).

    Flow: prepare → upload (chunked) → merge → poll progress → get result.
    Returns real timestamped segments, no pseudo-time splitting needed.
    """

    BASE_URL = "https://raasr.xfyun.cn/api"
    SLICE_SIZE = 10 * 1024 * 1024  # 10 MB per chunk (recommended by docs)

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
                    "｜排查建议：① 确认 IFLYTEK_APP_ID 是控制台'我的应用'里的真实 APPID，"
                    "不是占位文字或抄错的字符串；"
                    "② 确认该应用已开通'长语音转写（语音转写）'服务；"
                    "③ 确认 IFLYTEK_ASR_SECRET_KEY 对应的是这个 APPID 的 ASR 密钥。"
                )
            elif "鉴权" in detail_str or "signa" in detail_str.lower() or "auth" in detail_str.lower():
                hint = "｜排查建议：检查 IFLYTEK_ASR_SECRET_KEY 是否与 APPID 匹配，以及系统时间是否准确（讯飞签名对时间敏感）。"
            elif "file_len" in detail_str.lower() or "duration" in detail_str.lower() or "26610" in detail_str:
                hint = (
                    "｜排查建议：duration 字段值不合法（讯飞要求为毫秒，且需与 fileSize 匹配）。"
                    "请确认已安装 mutagen 依赖（pip install -r requirements.txt），"
                    "以便正确读取音频实际时长。若仍失败，可尝试先用 ffmpeg 重编码音频为 16kHz/16bit 单声道 WAV 再上传。"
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

        # 自动转码为 16kHz/16bit/单声道 WAV，确保讯飞 API 的 duration 校验通过
        audio_path = _transcode_to_wav_16k_mono(audio_path)

        file_size = os.path.getsize(audio_path)
        file_name = Path(audio_path).name
        language = os.getenv("ASR_LANGUAGE", "zh")
        # WAV 格式（16kHz/16bit/单声道 = 32000 bytes/s）下精确反算 duration。
        # 讯飞内部会解析 WAV header 中的 data chunk 大小来计算，因此必须从
        # PCM 数据长度（fileSize - WAV header）出发，而非总文件大小。
        # 考虑到取整方向不确定（floor vs round），留 ±2ms 试探空间。
        if Path(audio_path).suffix.lower() == ".wav":
            duration_ms = (file_size - 44) * 1000 // 32000  # floor，基于 PCM data chunk
        else:
            duration_ms = get_audio_duration_ms(audio_path)

        # Pre-flight validation: iFlyTek long-form ASR rejects files that are
        # too short, have implausible bitrate, or don't match the expected
        # sample-rate/bit-depth. Surface a clear error before the API call
        # so the user knows what to do instead of getting an opaque err_no.
        if duration_ms < 60_000:
            raise RuntimeError(
                f"音频时长仅 {duration_ms / 1000:.1f} 秒，讯飞长语音转写要求音频时长至少 1 分钟。"
                "请上传更长的会议录音（建议 5 分钟以上）；"
                "若需识别短视频，请改用讯飞'语音听写'服务（短音频 ASR）。"
            )
        estimated_bitrate_kbps = (file_size * 8) / duration_ms
        if estimated_bitrate_kbps > 512:
            raise RuntimeError(
                f"音频比特率异常（{estimated_bitrate_kbps:.0f} kbps，"
                f"6.5MB 文件却只有 {duration_ms / 1000:.0f} 秒），"
                "讯飞长语音转写不接受。常见原因：① 文件是 M4A/AAC 改后缀成 .mp3；"
                "② 文件是 VBR 编码且头部信息错误；"
                "③ 实际是 5+ 分钟的音频但被压缩到 6.5MB（不可能）。"
                "建议先用 ffmpeg 重编码为 16kHz/16bit 单声道 WAV 再上传，"
                "或上传一个完整的会议录音（推荐 5-30 分钟）。"
            )

        # 1. prepare — register the transcription task
        import math
        slice_num = math.ceil(file_size / self.SLICE_SIZE)
        prepare_data = self._params(
            ts, file_len=str(file_size), file_name=file_name,
            slice_num=str(slice_num),
        )
        resp = req.post(f"{self.BASE_URL}/prepare", data=prepare_data, timeout=30)
        result = resp.json()
        self._check(result, "预处理", prepare_data)
        task_id = result["data"]

        # 2. upload — send audio in 10 MB slices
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

        # 3. merge — signal that all slices are uploaded
        merge_data = self._params(ts, task_id=task_id, file_name=file_name)
        resp = req.post(f"{self.BASE_URL}/merge", data=merge_data, timeout=30)
        result = resp.json()
        self._check(result, "文件合并", merge_data)

        # 4. poll progress — wait until status == 9 (result ready)
        for _ in range(120):  # 120 × 5 s = 10 min max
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

        # 5. get result — retrieve the transcribed segments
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


# WebRTC 实时麦克风音频队列（RTASR 同一 APPID 同时只能保持一个连接，因此单例即可）
_WEBRTC_AUDIO_QUEUE: queue.Queue[bytes | None] = queue.Queue(maxsize=2000)

# WebRTC 停止信号：用户点击 STOP 时设置，强制 RTASR 发送线程立即退出
_WEBRTC_STOP_EVENT = threading.Event()

# WebRTC 音频输入统计：回调线程写入，后台识别线程读取，用于判断是否有麦克风输入/静音
_WEBRTC_AUDIO_STATS = {"bytes": 0, "rms_max": 0.0, "frames": 0, "sample_rate": 0, "channels": 0}
_WEBRTC_AUDIO_STATS_LOCK = threading.Lock()

# 调试：把麦克风采集到的音频写入本地 WAV，便于用户/开发者验证麦克风是否真的收到了声音。
_WEBRTC_DEBUG_WAV: wave.Wave_write | None = None
_WEBRTC_DEBUG_WAV_LOCK = threading.Lock()
_WEBRTC_DEBUG_PATH: Path | None = None


# ---------------------------------------------------------------------------
# 实时转写内存共享缓冲区：解耦「前端显示」与「数据库落库」，从根本上消除
# 「点击停止后仍继续出现新内容」的竞态。
# 后台识别线程每收到一帧识别结果就调用 update()；用户点击停止时立即
# mark_stopped() 冻结缓冲区，此后即使后台仍有 in-flight 结果也不再更新显示；
# 前端每秒读取 snapshot() 渲染，天然支持「逐字识别」与「识别中…」提示。
# （同进程单例即可：讯飞 RTASR 同一 APPID 同时只能保持一个连接。）
# ---------------------------------------------------------------------------
class _RealtimeLiveBuffer:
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
    """计算 16-bit 小端 PCM 的 RMS 能量。"""
    import math

    n = len(pcm) // 2
    if n == 0:
        return 0.0
    sum_sq = sum(
        int.from_bytes(pcm[i : i + 2], "little", signed=True) ** 2
        for i in range(0, len(pcm), 2)
    )
    return math.sqrt(sum_sq / n)


def _start_webrtc_debug_wav() -> None:
    """开启麦克风采集调试 WAV 写入。"""
    global _WEBRTC_DEBUG_WAV, _WEBRTC_DEBUG_PATH
    with _WEBRTC_DEBUG_WAV_LOCK:
        if _WEBRTC_DEBUG_WAV is not None:
            try:
                _WEBRTC_DEBUG_WAV.close()
            except Exception:
                pass
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        _WEBRTC_DEBUG_PATH = UPLOAD_DIR / f"webrtc_debug_{uuid.uuid4().hex[:10]}.wav"
        try:
            _WEBRTC_DEBUG_WAV = wave.open(str(_WEBRTC_DEBUG_PATH), "wb")
            _WEBRTC_DEBUG_WAV.setnchannels(1)
            _WEBRTC_DEBUG_WAV.setsampwidth(2)
            _WEBRTC_DEBUG_WAV.setframerate(16000)
        except Exception as exc:
            print(f"[WebRTC Processor] debug wav open error: {exc}")
            _WEBRTC_DEBUG_WAV = None


def _write_webrtc_debug_pcm(pcm: bytes) -> None:
    with _WEBRTC_DEBUG_WAV_LOCK:
        if _WEBRTC_DEBUG_WAV is not None:
            try:
                _WEBRTC_DEBUG_WAV.writeframes(pcm)
            except Exception as exc:
                print(f"[WebRTC Processor] debug wav write error: {exc}")


def _close_webrtc_debug_wav() -> None:
    global _WEBRTC_DEBUG_WAV, _WEBRTC_DEBUG_PATH
    with _WEBRTC_DEBUG_WAV_LOCK:
        if _WEBRTC_DEBUG_WAV is not None:
            try:
                _WEBRTC_DEBUG_WAV.close()
            except Exception:
                pass
            _WEBRTC_DEBUG_WAV = None
            print(f"[WebRTC Processor] debug wav saved: {_WEBRTC_DEBUG_PATH}")


class WebRTCAudioProcessor(AudioProcessorBase):
    """streamlit-webrtc 音频处理器：把浏览器麦克风音频重采样为 16kHz 单声道 PCM。

    处理后的 PCM 数据写入全局队列，由后台线程实时推送到讯飞 RTASR，
    从而实现「边录音边吐字」。
    """

    def __init__(self) -> None:
        self._resampler: av.audio.resampler.AudioResampler | None = None

    def set_status(self, status: bool) -> None:
        """streamlit-webrtc 会在组件状态变化时调用；开始播放时开启调试录音。"""
        if status:
            _start_webrtc_debug_wav()
        else:
            _close_webrtc_debug_wav()

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        """每收到一帧音频就进行重采样并入队。

        使用 av.AudioResampler 将浏览器麦克风常见格式（通常为 48kHz 立体声）
        统一转码为 16kHz/16bit/单声道 PCM 数据。所有重采样输出帧都会入队，避免
        PyAV 内部缓存导致音频延迟或丢失。
        """
        try:
            # 已点击停止：立即停止采集与入队，确保点击停止后绝不再继续识别
            if _WEBRTC_STOP_EVENT.is_set():
                return frame
            if av is None:
                return frame
            # 第一次收到音频帧时，若调试录音尚未开启则自动开启
            if _WEBRTC_DEBUG_WAV is None:
                _start_webrtc_debug_wav()
            if self._resampler is None:
                self._resampler = av.audio.resampler.AudioResampler(
                    format="s16", layout="mono", rate=16000
                )
            resampled = self._resampler.resample(frame)
            # 一次可能输出多帧，全部入队
            out_frames = list(resampled) if resampled else []
            if not out_frames:
                # 缓冲不足时保留状态，返回原始帧
                return frame
            for out_frame in out_frames:
                pcm = out_frame.to_ndarray().tobytes()
                if not pcm:
                    continue
                # 队列满时丢弃最旧数据，避免阻塞 WebRTC 回调
                while True:
                    try:
                        _WEBRTC_AUDIO_QUEUE.put(pcm, timeout=0.005)
                        break
                    except queue.Full:
                        try:
                            _WEBRTC_AUDIO_QUEUE.get_nowait()
                        except queue.Empty:
                            pass
                _write_webrtc_debug_pcm(pcm)
                # 统计麦克风输入能量，用于判断是否有麦克风/是否静音
                rms = _pcm_rms(pcm)
                with _WEBRTC_AUDIO_STATS_LOCK:
                    _WEBRTC_AUDIO_STATS["bytes"] += len(pcm)
                    _WEBRTC_AUDIO_STATS["frames"] += 1
                    if rms > _WEBRTC_AUDIO_STATS["rms_max"]:
                        _WEBRTC_AUDIO_STATS["rms_max"] = rms
            # 记录原始帧格式，便于前端诊断
            with _WEBRTC_AUDIO_STATS_LOCK:
                _WEBRTC_AUDIO_STATS["sample_rate"] = frame.sample_rate
                _WEBRTC_AUDIO_STATS["channels"] = len(frame.layout.channels) if frame.layout else 0
        except Exception as exc:
            # 不要中断 WebRTC 媒体流；错误会在前端通过 meeting.error_message 展示
            print(f"[WebRTC Processor] error: {exc}")
        return frame


# 系统内部音频（声卡回环/虚拟声卡）实时队列与统计
_INTERNAL_AUDIO_QUEUE: queue.Queue[bytes | None] = queue.Queue(maxsize=2000)
_INTERNAL_AUDIO_STOP_EVENT = threading.Event()
_INTERNAL_AUDIO_STATS = {"bytes": 0, "rms_max": 0.0, "frames": 0}
_INTERNAL_AUDIO_STATS_LOCK = threading.Lock()


def _list_input_audio_devices() -> list[dict[str, object]]:
    """枚举本机可用音频输入设备（含回环/虚拟设备）。

    返回列表项：{"index": int, "name": str, "channels": int, "is_loopback": bool}
    """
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


def _internal_audio_callback(
    indata: object, frames: int, time_info: object, status: object
) -> None:
    """sounddevice InputStream 回调：将 16kHz 单声道 int16 PCM 推入识别队列。"""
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
    """iFlyTek real-time streaming ASR service via WebSocket (实时语音转写 API).

    Connects to ``wss://rtasr.xfyun.cn/v1/ws`` and streams audio in 1280-byte
    PCM frames (40 ms each), receiving transcription results in real-time.

    Unlike the batch ``XunfeiSpeechService``, this service processes audio as a
    **continuous stream** — text appears on screen while the audio is being sent,
    not after the entire file is uploaded.  This is the "实时流数据" mode required
    by the project specification.

    Usage::

        service = XunfeiRealtimeSpeechService(app_id, api_key)
        for segments in service.transcribe_stream("meeting.wav"):
            # segments is the full list up to this point, updated in real-time
            update_display(segments)
    """

    RTASR_URL = "wss://rtasr.xfyun.cn/v1/ws"
    FRAME_SIZE = 1280       # 16 kHz × 16 bit × 1 ch × 0.04 s = 1280 bytes
    FRAME_INTERVAL = 0.04   # 40 ms per frame (real-time pace)
    _connection_lock = threading.Lock()  # RTASR 同一 APPID 并发=1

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
        """Parse one RTASR result frame.

        Returns ``(text, bg_ms, ed_ms, seg_type)`` where *seg_type* is ``"1"``
        for partial (may be revised) or ``"0"`` for final (definitive result).
        Per iFlyTek docs, ``bg``/``ed`` are in **milliseconds** and ``type`` is
        ``"0"`` = final result, ``"1"`` = intermediate result.
        """
        parsed = json.loads(data_str)
        st = parsed.get("cn", {}).get("st", {})
        bg = int(st.get("bg", 0))        # ms (docs: 单位毫秒, 勿再乘 10)
        ed = int(st.get("ed", 0))        # ms
        seg_type = st.get("type", "1")   # "0"=最终结果, "1"=中间结果
        words: list[str] = []
        for rt in st.get("rt", []):
            for ws_item in rt.get("ws", []):
                for cw in ws_item.get("cw", []):
                    w = cw.get("w", "")
                    if w:
                        words.append(w)
        return "".join(words), bg, ed, seg_type

    def transcribe_stream(self, audio_path: str) -> Generator[list[SegmentPayload], None, None]:
        """Stream *audio_path* to RTASR and yield segment lists in real-time.

        Each yield gives the **complete** list of segments up to that moment,
        with the last entry being the in-progress partial (suffix ``▍``).
        When the stream ends the final yield has no partial marker.
        """
        if not audio_path or not Path(audio_path).exists():
            raise RuntimeError("未找到音频文件，无法进行实时语音转写。")
        try:
            import websocket
        except ImportError:
            raise RuntimeError("缺少 websocket-client 依赖。请执行：pip install websocket-client")

        # iFlyTek RTASR allows only ONE concurrent WebSocket connection per APPID.
        # Multiple browser tabs / rapid re-clicks lead to error 10800. Use a class
        # level lock and close the socket eagerly to release the quota.
        if not XunfeiRealtimeSpeechService._connection_lock.acquire(blocking=False):
            raise RuntimeError(
                "已有实时转写任务在运行。讯飞 RTASR 同一 APPID 同时只能保持一个连接，"
                "请等待当前任务完成，或关闭其他浏览器标签/窗口。"
            )
        ws_app: websocket.WebSocketApp | None = None
        try:
            # Convert to 16 kHz / 16-bit / mono WAV, then read raw PCM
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
                # websocket-client 把服务端正常 close 也通过 on_error 抛出
                # ConnectionClosed。字符串形如 "fin=1 opcode=8 data=b'\\x03\\xe8'"，
                # opcode=8 = close frame, 0x03e8 = code 1000 Normal Closure。
                # 这是讯飞处理完音频后的正常结束，应走 on_close 的 done 路径，
                # 不当 error，否则会导致转写明明成功却报"实时转写失败"。
                is_close_code = (
                    "opcode=8" in err_str
                    or "close" in err_str.lower()
                    or "rcode=1000" in err_str
                    or "rcode=1001" in err_str  # going away
                    or "1000" in err_str
                )
                is_close_type = "ConnectionClosed" in err_type or "websocket" in err_type.lower()
                if is_close_code or is_close_type:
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
            # 讯飞 RTASR 结果帧：type="0" 是最终结果（一句话定稿，直接锁定为段落），
            # type="1" 是中间结果（逐字更新当前句）。旧代码误用 seg_type == "2"
            # 判断最终结果，导致所有 type="0" 帧都被忽略、内容丢失。
            # 这里记录最近一次有实质内容的中间结果，作为收尾兜底。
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
                    # Final — 定稿一句，直接锁定为段落
                    if _has_meaningful_text(text):
                        segments.append(SegmentPayload(
                            format_timestamp_ms(bg), format_timestamp_ms(ed) if ed else "",
                            text, "正在生成片段摘要…",
                        ))
                    # 定稿后清理中间状态；空 final（如只有标点"。"）不产生段落
                    cur_text = ""
                    last_partial_text = ""
                else:
                    # Partial — update in-progress text
                    cur_text = text
                    cur_bg = bg
                    if _has_meaningful_text(text):
                        last_partial_text = text
                        last_partial_bg = bg

                # Yield current state: locked segments + live partial
                display = segments[:]
                if _has_meaningful_text(cur_text):
                    display.append(SegmentPayload(
                        format_timestamp_ms(cur_bg), "",
                        cur_text + " ▍", "正在识别…",
                    ))
                yield display

            # Flush last segment
            # 若最后一句只收到中间结果（无 type="0" 定稿），用最近一次有实质内容的结果兜底
            final_text = cur_text if _has_meaningful_text(cur_text) else last_partial_text
            final_bg = cur_bg if _has_meaningful_text(cur_text) else last_partial_bg
            if _has_meaningful_text(final_text):
                segments.append(SegmentPayload(
                    format_timestamp_ms(final_bg), "", final_text, "正在生成片段摘要…",
                ))
            if segments:
                yield segments[:]
            # 空结果不再抛异常；调用方根据是否有音频输入给出友好提示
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
        """从实时音频队列读取 PCM 数据并推送到 RTASR，边录音边返回识别结果。

        队列中的 ``None`` 表示音频流结束。``stop_event`` 供外部调用方在用户点击
        停止时立即中断发送线程，避免空音频或长静音时卡住。每个 yield 返回截至当前
        的所有片段，最后一条为正在识别的中间结果（末尾带 ``▍``）。
        """
        try:
            import websocket
        except ImportError:
            raise RuntimeError("缺少 websocket-client 依赖。请执行：pip install websocket-client")

        if not XunfeiRealtimeSpeechService._connection_lock.acquire(blocking=False):
            raise RuntimeError(
                "已有实时转写任务在运行。讯飞 RTASR 同一 APPID 同时只能保持一个连接，"
                "请等待当前任务完成，或关闭其他浏览器标签/窗口。"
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
                    "opcode=8" in err_str
                    or "close" in err_str.lower()
                    or "rcode=1000" in err_str
                    or "rcode=1001" in err_str
                    or "1000" in err_str
                    or "ConnectionClosed" in err_type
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
                        # 握手完成后若用户已点击停止，直接退出，不发送任何音频
                        if stop_event is not None and stop_event.is_set():
                            return
                        buffer = b""
                        empty_loops = 0
                        while True:
                            # 外部点击停止时立即中断：不再发送剩余音频，直接结束
                            if stop_event is not None and stop_event.is_set():
                                break
                            try:
                                chunk = audio_queue.get(timeout=0.2)
                            except queue.Empty:
                                empty_loops += 1
                                # 连续 2 秒没音频且缓冲区为空，认为用户已停止说话
                                if empty_loops > 10 and not buffer:
                                    break
                                continue
                            if chunk is None:
                                break
                            # 停止信号优先：拿到音频帧后若已停止，立即丢弃并结束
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
                        # 正常结束才发送 end 帧；被停止时直接关闭连接，避免服务端继续返回结果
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
                        # 发送线程异常不应影响主流程；主流程会依据 stop_event / done 退出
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

            overall_deadline = time.time() + 120  # 硬性上限，防止连接异常导致永久挂起
            while True:
                # 用户点击停止：立即停止识别，关闭 WebSocket，丢弃已排队结果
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

                # 如果外部已停止，不再产生新的显示状态，避免停止后继续输出文字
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

            # 正常结束才输出最后一段；被用户停止时不再追加任何内容，避免停止后继续显示文字
            if not halted_by_user:
                final_text = cur_text if _has_meaningful_text(cur_text) else last_partial_text
                final_bg = cur_bg if _has_meaningful_text(cur_text) else last_partial_bg
                if _has_meaningful_text(final_text):
                    segments.append(SegmentPayload(
                        format_timestamp_ms(final_bg), "", final_text, "正在生成片段摘要…",
                    ))
                if segments:
                    yield segments[:]
            # 空结果不再抛异常；调用方根据是否有音频输入给出友好提示
        finally:
            if ws_app is not None:
                try:
                    ws_app.close()
                except Exception:
                    pass
            XunfeiRealtimeSpeechService._connection_lock.release()


class XunfeiIntelligenceService:
    """iFlyTek Spark (星火) LLM service for meeting summary and action extraction.

    Uses the OpenAI-compatible HTTP endpoint at spark-api-open.xf-yun.com.
    Authentication is a single Bearer token (APIPassword from the console).
    """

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
            # 预处理：剥掉星火可能包裹的 Markdown 代码块标记
            # 支持: `json...`  /  ```json...```  /  ```...```
            import re
            content = re.sub(r'^[\s]*`{1,3}(?:json)?[\s]*\n?', '', content, flags=re.IGNORECASE)
            content = re.sub(r'\n?[\s]*`{1,3}[\s]*$', '', content)
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                # 星火返回内容存在格式缺陷：数组元素缺引号 / 中文键未加引号
                import re, ast
                fixed = content
                # 1. 修复未加引号的中文键：决策: → "决策":
                fixed = re.sub(r'(?<=[,{])\s*([\u4e00-\u9fff][\u4e00-\u9fff\w]*)\s*:', r'"\1":', fixed)
                # 2. 修复数组中缺失开头引号的元素：,中文..., → ,"中文...",
                fixed = re.sub(r',\s*(?!")([\u4e00-\u9fff][^"\]]*?)(?=\s*[,}\]])', r',"\1"', fixed)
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
            # 兜底：LLM 返回空摘要时，用转写前 120 字作为摘要提示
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


def init_db() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    Base.metadata.create_all(engine)
    migrate_action_item_schema()
    migrate_transcript_segments_schema()
    migrate_meetings_schema()
    with SessionLocal() as db:
        if db.scalar(select(Meeting.id).limit(1)) is None:
            seed_demo_meeting(db)


def migrate_transcript_segments_schema() -> None:
    """为已有数据库的 transcript_segments 表增加 is_partial 列。"""
    with engine.begin() as connection:
        rows = connection.exec_driver_sql("PRAGMA table_info(transcript_segments)").fetchall()
        existing = {row[1] for row in rows}
        if "is_partial" not in existing:
            connection.exec_driver_sql(
                "ALTER TABLE transcript_segments ADD COLUMN is_partial BOOLEAN NOT NULL DEFAULT 0"
            )


def migrate_meetings_schema() -> None:
    """为已有数据库的 meetings 表增加 error_message 列（用于回传后台处理错误）。"""
    with engine.begin() as connection:
        rows = connection.exec_driver_sql("PRAGMA table_info(meetings)").fetchall()
        existing = {row[1] for row in rows}
        if "error_message" not in existing:
            connection.exec_driver_sql(
                "ALTER TABLE meetings ADD COLUMN error_message TEXT NOT NULL DEFAULT ''"
            )


def migrate_action_item_schema() -> None:
    """Add executive tracking columns to existing SQLite databases safely."""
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
    # The built-in starter meeting must remain available even when a real API key is configured.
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


def create_meeting(title: str, upload) -> tuple[bool, str, int | None]:
    title = title.strip()
    if not title:
        return False, "请输入会议标题。", None
    if upload is None:
        return False, "请上传 MP3、WAV 或 M4A 音频文件。", None
    suffix = Path(upload.name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        return False, "仅支持 MP3、WAV、M4A 格式。", None
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    # Keep only ASCII in stored filenames; this also prevents multipart upload
    # header failures in some Windows HTTP clients used by cloud SDKs.
    safe_name = f"{timestamp}_{uuid.uuid4().hex[:10]}{suffix}"
    destination = UPLOAD_DIR / safe_name
    with destination.open("wb") as handle:
        handle.write(upload.getbuffer())
    with SessionLocal() as db:
        meeting = Meeting(title=title, audio_path=str(destination), processing_status="待处理")
        db.add(meeting)
        db.commit()
        return True, "会议已创建，可开始准实时处理。", meeting.id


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
        # 去重：同一会议里若已存在相同内容的决策，跳过（避免重复抽取产生重复任务）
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
        # 去重：同一决策下若已存在相同内容的任务，跳过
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
    """增量落库：把 final 和 partial 转写段落都写入/更新数据库。

    - final 段落按时间顺序追加，已存在则更新摘要。
    - partial 段落只保留最新一条（sequence=999999），本帧无 partial 时清理旧记录。
    - 返回 (当前 final 段落数, 是否有 partial)。

    这样即使切到「决策追踪看板」再回来，仍能看到最新识别进度；
    转写中断时也不会丢失已识别内容。
    """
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

        # final 段落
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

    # 本帧已无中间结果时，清理数据库中的 partial 占位行
    if not has_partial and partial_row is not None:
        db.delete(partial_row)

    db.commit()
    return seq, has_partial


def _extract_rule_owner(text: str) -> str:
    """从句子中简单提取负责人姓名（规则兜底，不完美但够用）。"""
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
    """从句子中简单提取截止日期（规则兜底）。"""
    today = date.today()
    # 相对时间：本周五、下周五、下周一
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
    # 绝对日期：X月X日 / X月X号
    m = re.search(r"(\d{1,2})月(\d{1,2})[日号]", text)
    if m:
        try:
            return date(today.year, int(m.group(1)), int(m.group(2)))
        except ValueError:
            pass
    # 数字天数：3天内、五天内
    m = re.search(r"(\d{1,2})天内", text)
    if m:
        return today + timedelta(days=int(m.group(1)))
    return None


def _rule_extract_decisions(segments: list[SegmentPayload]) -> list[DecisionPayload]:
    """LLM 不可用时，使用规则从 final 段落中抽取潜在决策/任务。

    只提取包含动作关键词且有一定实质内容的句子，作为「待确认」任务进入决策看板，
    避免实时转写过程中看板始终为空。
    """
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
            content=text,
            source_text=text,
            task=text,
            owner=owner,
            deadline=deadline,
        ))
    return decisions


def _upsert_decisions(db: Session, meeting: Meeting, decisions: list[DecisionPayload], operation: str = "实时流式抽取") -> int:
    """增量抽取决策与任务并去重入库。返回本次新增决策数。

    同一会议下相同内容的决策、同一决策下相同内容的任务都会被跳过，
    避免实时转写过程中多次增量抽取产生重复。
    """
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


def run_stream(meeting_id: int) -> None:
    with SessionLocal() as db:
        meeting = get_meeting(db, meeting_id)
        if not meeting:
            st.error("未找到会议。")
            return
        prepare_meeting(db, meeting)
        segments = db.scalars(select(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting_id).order_by(TranscriptSegment.sequence)).all()
        transcript_box = st.empty()
        summary_box = st.empty()
        progress = st.progress(0, text="正在初始化流式处理…")
        revealed: list[TranscriptSegment] = []
        for index, segment in enumerate(segments, start=1):
            segment.displayed = True
            db.commit()
            revealed.append(segment)
            transcript_box.markdown("\n\n".join(f"**[{item.start_time}-{item.end_time}]** {item.text}" for item in revealed))
            summary_box.markdown("\n\n".join(f"- {item.segment_summary}" for item in revealed))
            progress.progress(index / len(segments), text=f"已处理 {index}/{len(segments)} 个会议片段")
            time.sleep(0.8)
        meeting.processing_status = "已完成"
        db.commit()
        progress.progress(1.0, text="处理完成：纪要与决策事项已生成。")
        st.success("准实时处理完成，请到“会议详情”进行人工确认和跟踪。")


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


def meeting_selector(meetings: list[Meeting]) -> int | None:
    if not meetings:
        return None
    labels = {item.id: f"#{item.id} · {item.title}（{item.processing_status}）" for item in meetings}
    ids = list(labels)
    current = st.session_state.get("meeting_id", ids[0])
    index = ids.index(current) if current in ids else 0
    chosen = st.selectbox("选择会议", ids, index=index, format_func=lambda item: labels[item])
    st.session_state.meeting_id = chosen
    return chosen


def render_meeting_list() -> None:
    st.header("会议管理")
    st.caption(
        "这里是全部会议的历史档案（含实时处理的会议）。可在此创建新会议、查看/删除历史记录；"
        "实时转写请在「实时流式处理」发起，纪要与决策跟踪请在「会议处理 / 会议详情 / 决策追踪看板」操作。"
    )

    # 若后台有正在进行的实时任务，给出醒目提示，说明各页面的关系，避免“意义不明”。
    live = _get_live_meeting()
    if live is not None and live.processing_status == "进行中":
        st.warning(
            f"🔴 当前有一个实时处理任务正在进行：**{live.title}**。\n"
            "可在「实时流式处理」页面观看逐句识别，或在「决策追踪看板」查看实时抽取的决策/任务；"
            "本页为历史档案，刷新可见该会议已处于「进行中」。"
        )
        if st.button("前往实时流式处理页面", key="goto_rt"):
            st.session_state.rt_jump_page = "实时流式处理"
            st.rerun()

    with st.form("new_meeting", clear_on_submit=True):
        title = st.text_input("会议标题", placeholder="例如：供应链协同平台上线决策会")
        upload = st.file_uploader("会议音频", type=["mp3", "wav", "m4a"])
        submitted = st.form_submit_button("创建会议")
    if submitted:
        ok, message, meeting_id = create_meeting(title, upload)
        if ok:
            st.session_state.meeting_id = meeting_id
            st.success(message)
        else:
            st.error(message)
    with SessionLocal() as db:
        meetings = db.scalars(select(Meeting).order_by(Meeting.created_at.desc())).all()
        if not meetings:
            st.info("还没有会议记录。")
            return
        st.subheader("历史会议")
        for item in meetings:
            count = db.scalar(select(ActionItem).join(Decision).where(Decision.meeting_id == item.id)) or 0
            col_title, col_actions = st.columns([5, 1])
            with col_title:
                st.markdown(f"**{item.title}**  ")
                st.caption(f"状态：{item.processing_status} · 创建于：{item.created_at.strftime('%Y-%m-%d %H:%M')} · 跟踪任务：{count} 条")
            with col_actions:
                if can_edit() and st.button("删除", key=f"meet_del_{item.id}", type="secondary", help="删除此会议及其转写、决策、任务记录（不可恢复）"):
                    # Meeting 模型声明了 cascade="all, delete-orphan"，
                    # 会级联删除 transcript_segments / decisions（含 action_items、各类日志）
                    st.session_state[f"confirm_del_{item.id}"] = True
            if st.session_state.get(f"confirm_del_{item.id}"):
                with col_actions:
                    st.caption("⚠️ 确认删除？")
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("确认", key=f"meet_del_ok_{item.id}", type="primary"):
                            db.delete(item)
                            db.commit()
                            st.session_state.pop(f"confirm_del_{item.id}", None)
                            st.toast(f"已删除会议：{item.title}", icon="🗑️")
                            st.rerun()
                    with c2:
                        if st.button("取消", key=f"meet_del_no_{item.id}"):
                            st.session_state.pop(f"confirm_del_{item.id}", None)
                            st.rerun()


def render_processing_page() -> None:
    st.header("会议处理")
    st.caption("对「会议管理」中已创建的会议重新生成纪要（准实时批量处理）。新建并实时识别请使用「实时流式处理」。")
    with SessionLocal() as db:
        meetings = db.scalars(select(Meeting).order_by(Meeting.created_at.desc())).all()
        meeting_id = meeting_selector(meetings)
        meeting = get_meeting(db, meeting_id) if meeting_id else None
        if not meeting:
            st.info("请先创建一场会议。")
            return
        st.write(f"**{meeting.title}**")
        app_id = os.getenv("IFLYTEK_APP_ID", "").strip()
        asr_key = os.getenv("IFLYTEK_ASR_SECRET_KEY", "").strip()
        llm_key = os.getenv("IFLYTEK_API_PASSWORD", "").strip()
        has_chinese = bool(app_id) and any("\u4e00" <= ch <= "\u9fff" for ch in app_id + asr_key + llm_key)
        is_live = bool(app_id and asr_key and llm_key) and not has_chinese
        if is_live:
            st.success("已检测到讯飞开放平台配置：本次会调用讯飞语音转写识别上传音频，并使用星火大模型生成真实会议纪要。")
        elif has_chinese:
            st.error("讯飞配置格式无效：请在讯飞开放平台控制台获取真实的 APPID、ASR 密钥和星火 APIPassword，不要填中文占位文字。")
        else:
            st.warning("未检测到讯飞配置（IFLYTEK_APP_ID / IFLYTEK_ASR_SECRET_KEY / IFLYTEK_API_PASSWORD）：当前为演示模式，系统会使用内置会议样例，而不会识别上传音频。")
        existing = db.scalars(select(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting.id).order_by(TranscriptSegment.sequence)).all()
        if meeting.processing_status == "已完成":
            st.success("此会议已处理完成。你可以重新播放演示，或前往会议详情维护任务。")
        if st.button("开始准实时处理", type="primary"):
            if meeting.processing_status == "已完成":
                for item in existing:
                    item.displayed = False
                meeting.processing_status = "待处理"
                db.commit()
            with st.spinner("正在调用讯飞语音转写与星火大模型，请耐心等待（通常 1-5 分钟）…"):
                run_stream(meeting.id)


def render_detail_page() -> None:
    st.header("会议详情")
    st.caption("查看已完成会议的摘要、决策与待办，并维护负责人/截止/状态等跟踪信息（秘书可编辑）。")
    with SessionLocal() as db:
        meetings = db.scalars(select(Meeting).order_by(Meeting.created_at.desc())).all()
        meeting_id = meeting_selector(meetings)
        meeting = get_meeting(db, meeting_id) if meeting_id else None
        if not meeting:
            st.info("请先创建会议。")
            return
        if meeting.processing_status != "已完成":
            st.warning("会议尚未完成处理。请先在“会议处理”中启动准实时处理。")
            return
        decisions = db.scalars(select(Decision).where(Decision.meeting_id == meeting.id)).all()
        actions = db.scalars(select(ActionItem).join(Decision).where(Decision.meeting_id == meeting.id)).all()
        st.subheader("管理层摘要")
        st.info(meeting.summary)
        st.subheader("决策结论与原文依据")
        for decision in decisions:
            left, right = st.columns([5, 1])
            left.markdown(f"**{decision.content}**\n\n原文依据：{decision.source_text}")
            label = "已确认" if decision.confirmed else "待确认"
            if can_edit() and right.button(label, key=f"decision_{decision.id}"):
                decision.confirmed = not decision.confirmed
                state = "人工确认" if decision.confirmed else "取消确认"
                log_decision_change(db, decision, state, f"决策状态变更为：{'已确认' if decision.confirmed else '待确认'}。")
                db.commit()
                st.rerun()
        st.subheader("待办事项")
        editable = can_edit()
        for action in actions:
            with st.expander(f"{effective_status(action)} · {action.content}", expanded=effective_status(action) != "已完成"):
                if editable:
                    with st.form(f"action_{action.id}"):
                        content = st.text_area("任务内容", value=action.content, key=f"content_{action.id}")
                        owner = st.text_input("负责人", value=action.owner, key=f"owner_{action.id}")
                        department = st.text_input("责任部门", value=action.department, key=f"department_{action.id}")
                        deadline = st.date_input("截止日期", value=action.deadline or date.today(), key=f"deadline_{action.id}")
                        status = st.selectbox("状态", [item for item in STATUSES if item != "已逾期"], index=["待确认", "进行中", "已完成"].index(action.status if action.status in ["待确认", "进行中", "已完成"] else "进行中"), key=f"status_{action.id}")
                        executive_left, executive_right = st.columns(2)
                        with executive_left:
                            category = st.selectbox("决策类型", ["执行", "战略", "预算", "项目", "风险", "人事"], index=["执行", "战略", "预算", "项目", "风险", "人事"].index(action.category if action.category in ["执行", "战略", "预算", "项目", "风险", "人事"] else "执行"), key=f"category_{action.id}")
                            priority = st.selectbox("优先级", ["高", "中", "低"], index=["高", "中", "低"].index(action.priority if action.priority in ["高", "中", "低"] else "中"), key=f"priority_{action.id}")
                            risk_level = st.selectbox("风险等级", ["高", "中", "低"], index=["高", "中", "低"].index(action.risk_level if action.risk_level in ["高", "中", "低"] else "低"), key=f"risk_{action.id}")
                        with executive_right:
                            progress_value = st.slider("完成进度", min_value=0, max_value=100, value=max(0, min(100, action.progress or 0)), format="%d%%", key=f"progress_{action.id}")
                            impact_amount = st.number_input("影响金额（元，选填）", min_value=0.0, value=float(action.impact_amount or 0), step=10000.0, key=f"amount_{action.id}")
                            next_report = st.date_input("下次汇报日期", value=action.next_report_at or deadline, key=f"report_{action.id}")
                        saved = st.form_submit_button("保存修改")
                    if saved:
                        before = f"负责人={action.owner}；部门={action.department}；截止={action.deadline}；状态={action.status}；优先级={action.priority}；进度={action.progress}%"
                        action.content = content.strip()
                        action.owner = owner.strip() or "未指定"
                        action.department = department.strip() or "未指定"
                        action.deadline, action.status = deadline, status
                        action.category, action.priority, action.risk_level = category, priority, risk_level
                        action.progress = progress_value
                        action.impact_amount = impact_amount or None
                        action.next_report_at = next_report
                        log_change(db, action, "人工更新", f"修改前：{before}。修改后：负责人={action.owner}；部门={action.department}；截止={action.deadline}；状态={action.status}；优先级={action.priority}；进度={action.progress}%")
                        db.commit()
                        st.success("已保存并记录操作历史。")
                    if st.button("删除此任务", key=f"delete_{action.id}"):
                        db.delete(action)
                        db.commit()
                        st.rerun()
                else:
                    st.markdown(f"**负责人**：{action.owner}（{action.department}）  ")
                    st.markdown(f"**状态**：{action.status}｜**优先级**：{action.priority}｜**风险**：{action.risk_level}｜**进度**：{action.progress}%  ")
                    st.markdown(f"**截止**：{action.deadline or '未设'}｜**下次汇报**：{action.next_report_at or '未设置'}")
        if editable:
            with st.form("new_action"):
                st.markdown("**新增任务**")
                content = st.text_input("新任务内容")
                owner = st.text_input("新任务负责人")
                department = st.text_input("责任部门")
                deadline = st.date_input("新任务截止日期", value=date.today() + timedelta(days=7))
                category = st.selectbox("决策类型", ["执行", "战略", "预算", "项目", "风险", "人事"], key="new_category")
                priority = st.selectbox("优先级", ["高", "中", "低"], index=1, key="new_priority")
                risk_level = st.selectbox("风险等级", ["高", "中", "低"], index=2, key="new_risk")
                created = st.form_submit_button("新增任务")
            if created:
                if not content.strip():
                    st.error("新任务内容不能为空。")
                else:
                    linked_decision = decisions[0] if decisions else None
                    if linked_decision is None:
                        linked_decision = Decision(
                            meeting_id=meeting.id,
                            content="人工补录的待办事项",
                            source_text="会议后人工补录。",
                            confirmed=True,
                        )
                        db.add(linked_decision)
                        db.flush()
                        log_decision_change(db, linked_decision, "人工新增", "为人工补录任务创建关联决策。")
                    action = ActionItem(
                        decision_id=linked_decision.id,
                        content=content.strip(), owner=owner.strip() or "未指定",
                        department=department.strip() or "未指定", deadline=deadline,
                        next_report_at=deadline, category=category, priority=priority,
                        risk_level=risk_level, status="待确认",
                    )
                    db.add(action)
                    db.flush()
                    log_change(db, action, "人工新增", "用户手动新增了一条待办任务。")
                    db.commit()
                    st.success("新任务已创建。")
        else:
            st.caption("当前为只读视图（高管账号）。如需新增/编辑任务，请使用秘书账号登录。")
        st.subheader("操作历史")
        decision_logs = db.scalars(select(DecisionLog).join(Decision).where(Decision.meeting_id == meeting.id).order_by(DecisionLog.created_at.desc())).all()
        for log in decision_logs:
            st.caption(f"{log.created_at.strftime('%Y-%m-%d %H:%M')} · 决策{log.operation}：{log.detail}")
        logs = db.scalars(select(ActionLog).join(ActionItem).join(Decision).where(Decision.meeting_id == meeting.id).order_by(ActionLog.created_at.desc())).all()
        for log in logs:
            st.caption(f"{log.created_at.strftime('%Y-%m-%d %H:%M')} · {log.operation}：{log.detail}")
        document = export_docx(meeting, decisions, actions)
        st.download_button("下载 Word 会议纪要", data=document, file_name=f"{meeting.title}_会议纪要.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


def render_dashboard() -> None:
    st.header("决策追踪看板")
    st.caption("已逾期由系统根据截止日期自动计算；其他状态由人工确认与维护。")

    # 若后台有正在进行的实时任务，看板自动刷新，无需等待语音结束即可看到新内容。
    live = _get_live_meeting()
    if live is not None and live.processing_status == "进行中":
        _live_watch_dashboard(live.id)
        return

    if not can_edit():
        st.info("当前为只读视图（高管账号）：可查看管理层概览、预警与趋势；编辑/删除请使用秘书账号登录。")
    with SessionLocal() as db:
        actions = db.scalars(select(ActionItem).order_by(ActionItem.updated_at.desc())).all()
        decisions = db.scalars(select(Decision)).all()
        buckets = {status: [] for status in STATUSES}
        for action in actions:
            buckets[effective_status(action)].append(action)
        high_priority = [item for item in actions if item.priority == "高" and effective_status(item) != "已完成"]
        high_risk = [item for item in actions if item.risk_level == "高" and effective_status(item) != "已完成"]
        total_impact = sum(item.impact_amount or 0 for item in actions)
        confirmed = sum(1 for item in decisions if item.confirmed)
        st.subheader("管理层概览")
        overview = st.columns(4)
        overview[0].metric("已确认决策", f"{confirmed}/{len(decisions)}")
        overview[1].metric("未完成高优任务", len(high_priority))
        overview[2].metric("未关闭高风险事项", len(high_risk))
        overview[3].metric("关联金额", format_amount(total_impact) if total_impact else "未填写")
        if high_priority or high_risk:
            st.warning("需管理层关注：" + "；".join(dict.fromkeys([item.content for item in high_priority + high_risk])))

        # --- 预警：逾期 / 即将到期（体现"追踪"的主动性）---
        today = date.today()
        overdue = [a for a in actions if effective_status(a) == "已逾期"]
        upcoming = [
            a for a in actions
            if a.deadline and a.deadline > today and (a.deadline - today).days <= 3
            and effective_status(a) != "已完成"
        ]
        if overdue:
            st.error("⚠️ 逾期事项（" + str(len(overdue)) + " 项）：" +
                     "；".join(dict.fromkeys(a.content for a in overdue)))
        if upcoming:
            st.warning("⏰ 即将到期（3 天内，" + str(len(upcoming)) + " 项）：" +
                       "；".join(dict.fromkeys(a.content for a in upcoming)))

        # --- 趋势：每日新增任务数 / 完成率走势（决策落地时间线）---
        from collections import defaultdict
        day_total = defaultdict(int)
        day_done = defaultdict(int)
        for a in actions:
            d = a.updated_at.date().isoformat()
            day_total[d] += 1
            if a.status == "已完成":
                day_done[d] += 1
        trend = [
            {"日期": d, "新增任务": day_total[d],
             "完成率(%)": round(day_done[d] / day_total[d] * 100) if day_total[d] else 0}
            for d in sorted(day_total.keys())
        ]
        if trend:
            st.subheader("决策落地趋势")
            st.caption("按最近更新日期统计每日新增任务数与完成率，反映决策落地节奏。")
            st.vega_lite_chart({
                "mark": "bar",
                "data": {"values": [{"日期": r["日期"], "新增任务": r["新增任务"]} for r in trend]},
                "encoding": {
                    "x": {"field": "日期", "type": "nominal", "sort": None},
                    "y": {"field": "新增任务", "type": "quantitative"},
                },
                "width": "container",
            }, use_container_width=True)
            st.vega_lite_chart({
                "mark": "line",
                "data": {"values": [{"日期": r["日期"], "完成率(%)": r["完成率(%)"]} for r in trend]},
                "encoding": {
                    "x": {"field": "日期", "type": "nominal", "sort": None},
                    "y": {"field": "完成率(%)", "type": "quantitative", "scale": {"domain": [0, 100]}},
                },
                "width": "container",
            }, use_container_width=True)
        st.subheader("任务状态")
        columns = st.columns(4)
        for column, status in zip(columns, STATUSES):
            with column:
                st.metric(status, len(buckets[status]))
                for action in buckets[status]:
                    deadline = action.deadline.isoformat() if action.deadline else "未设截止日"
                    st.markdown(
                        f"**{action.content}**\n\n"
                        f"负责人：{action.owner}（{action.department}）  \n"
                        f"优先级：{action.priority}｜风险：{action.risk_level}｜进度：{action.progress}%  \n"
                        f"截止：{deadline}｜下次汇报：{action.next_report_at or '未设置'}"
                    )
                    # 看板上的逐条删除入口（秘书可操作；高管为只读）
                    if can_edit() and st.button("删除此任务", key=f"dash_del_{action.id}", type="secondary"):
                        log_change(db, action, "人工删除", "在决策追踪看板中手动删除。")
                        db.delete(action)
                        db.commit()
                        st.toast(f"已删除：{action.content[:20]}…", icon="🗑️")
                        st.rerun()


def _init_rt_session_state() -> None:
    """初始化实时流式处理页面所需的 session_state 键。"""
    defaults = {
        "rt_title": "",
        "rt_audio_path": None,
        "rt_meeting_id": None,
        "rt_processing": False,
        "rt_error": None,
        "rt_started": False,
        "rt_source": "上传音频文件",
        "rt_webrtc_mode": False,
        "rt_internal_mode": False,
        "rt_webrtc_stopped": False,
        "rt_internal_stopped": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _incremental_analyze(meeting_id: int, segments: list[SegmentPayload], llm_key: str) -> int:
    """对当前已定稿段落做增量摘要/决策抽取并落库，返回新增决策数。"""
    finalized = [s for s in segments if s.end_time and not s.text.rstrip().endswith("▍")]
    if not finalized:
        return 0

    # 优先使用星火大模型；未配置或调用失败时，用规则兜底抽取，确保看板不为空。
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
    """从数据库已保存的 final 段落生成最终纪要并结束会议。

    实时识别被用户停止或自然结束后调用。该函数会：
    1. 清理所有 partial 占位行，避免停止后仍显示「识别中…」。
    2. 以数据库中已确认的 final 段落为准生成摘要与决策。
    3. 将 meeting 状态置为「已完成」。

    source 用于在无识别内容时生成对应的友好提示（webrtc/internal/file）。
    """
    with SessionLocal() as db:
        m = db.get(Meeting, meeting_id)
        if m is None:
            return

        # 先清理所有 partial 占位行
        db.execute(
            delete(TranscriptSegment).where(
                TranscriptSegment.meeting_id == meeting_id,
                TranscriptSegment.is_partial == True,
            )
        )

        # 读取已保存的 final 段落
        rows = db.scalars(
            select(TranscriptSegment)
            .where(TranscriptSegment.meeting_id == meeting_id, TranscriptSegment.is_partial == False)
            .order_by(TranscriptSegment.sequence)
        ).all()
        finalized_all = [
            SegmentPayload(
                start_time=r.start_time,
                end_time=r.end_time,
                text=r.text,
                summary=r.segment_summary or "会议转写片段。",
            )
            for r in rows
        ]

        # 没有识别到任何语音：根据来源给出友好提示
        if not finalized_all:
            if source == "webrtc":
                with _WEBRTC_AUDIO_STATS_LOCK:
                    total_bytes = _WEBRTC_AUDIO_STATS["bytes"]
                    rms_max = _WEBRTC_AUDIO_STATS["rms_max"]
                if total_bytes == 0:
                    hint = "未收到麦克风音频。当前浏览器/设备可能未检测到麦克风、麦克风被禁用，或用户未授权。请改用「上传音频文件」方式。"
                elif rms_max < 50:
                    hint = "检测到的麦克风音量过低（接近静音），未识别到有效语音。请检查麦克风是否正常工作，或改用「上传音频文件」方式。"
                else:
                    hint = "未识别到语音内容。请确认发音清晰、环境噪声较小、网络正常，或改用「上传音频文件」方式。"
            elif source == "internal":
                with _INTERNAL_AUDIO_STATS_LOCK:
                    total_bytes = _INTERNAL_AUDIO_STATS["bytes"]
                    rms_max = _INTERNAL_AUDIO_STATS["rms_max"]
                if total_bytes == 0:
                    hint = "未收到系统内部音频。请确认已选择正确的回环/虚拟音频设备，或改用「上传音频文件」方式。"
                elif rms_max < 50:
                    hint = "检测到的系统内部音频音量过低（接近静音），未识别到有效语音。请检查设备是否正在播放声音，或改用「上传音频文件」方式。"
                else:
                    hint = "未识别到语音内容。请确认所选设备有声音输出、发音清晰、网络正常，或改用「上传音频文件」方式。"
            else:
                hint = "未识别到语音内容。请确认音频文件包含清晰人声、格式为 mp3/wav/m4a，或改用「麦克风录音」方式重试。"
            m.summary = hint
            m.transcript = ""
            m.error_message = hint
            m.processing_status = "已完成"
            db.commit()
            return

        # 生成最终摘要与决策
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
        # 用 final 段落重新同步 segments，确保摘要一致且不存在 partial
        _persist_realtime_segments(db, m, finalized_all)
        m.processing_status = "已完成"
        db.commit()


def _run_realtime_processing(
    meeting_id: int,
    audio_path: str,
    app_id: str,
    asr_key: str,
    llm_key: str,
) -> None:
    """在后台线程中执行实时流式转写与增量决策抽取。

    所有中间结果与最终结果均写入数据库，因此页面切换后仍能恢复进度；
    任何异常都会写回 meeting.error_message，供前端展示，不再被静默吞掉。
    """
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
            # 更积极地在转写过程中抽取决策：每出现一条新定稿且间隔>=4s，或距上次>=15s 即抽取一次，
            # 这样决策追踪看板能在语音尚未结束时就开始出现内容。
            if (final_count - last_final_count >= 1 and now - last_analyze_ts >= 4) or (now - last_analyze_ts >= 15):
                _incremental_analyze(meeting_id, segments, llm_key)
                last_final_count = final_count
                last_analyze_ts = now

            # 每一帧都短暂让出时间片，避免后台线程长时间占用 GIL 影响前端响应。
            time.sleep(0.001)

        # 最终定稿
        with SessionLocal() as db:
            m = db.get(Meeting, meeting_id)
            if m is None:
                return
            finalized_all = [s for s in final_segments if s.end_time and not s.text.rstrip().endswith("▍")]
            if not finalized_all:
                finalized_all = final_segments

            # 没有识别到任何语音：给出友好提示，不再显示 RuntimeError
            if not finalized_all:
                hint = "未识别到语音内容。请确认音频文件包含清晰人声、格式为 mp3/wav/m4a，或改用「麦克风录音」方式重试。"
                m.summary = hint
                m.transcript = ""
                m.error_message = hint
                m.processing_status = "已完成"
                db.commit()
                return

            # 优先星火大模型；未配置或失败时规则兜底，确保决策看板一定有任务。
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


def _run_webrtc_realtime_processing(
    meeting_id: int,
    app_id: str,
    asr_key: str,
    llm_key: str,
) -> None:
    """在后台线程中执行 WebRTC 麦克风实时流式转写与增量决策抽取。

    音频来自浏览器麦克风，通过全局队列 _WEBRTC_AUDIO_QUEUE 实时送入讯飞 RTASR；
    前端可边录音边看到识别文字与决策。异常会写回 meeting.error_message。
    """
    try:
        # 清空残留音频，避免把上次的静音/噪声推入新识别任务；同时重置输入统计与停止信号
        while not _WEBRTC_AUDIO_QUEUE.empty():
            try:
                _WEBRTC_AUDIO_QUEUE.get_nowait()
            except queue.Empty:
                break
        _WEBRTC_STOP_EVENT.clear()
        _RT_LIVE.reset()
        with _WEBRTC_AUDIO_STATS_LOCK:
            _WEBRTC_AUDIO_STATS.update({"bytes": 0, "rms_max": 0.0, "frames": 0, "sample_rate": 0, "channels": 0})
        _start_webrtc_debug_wav()

        service = XunfeiRealtimeSpeechService(app_id, asr_key)
        last_final_count = 0
        last_analyze_ts = time.time()

        for segments in service.transcribe_stream_from_queue(_WEBRTC_AUDIO_QUEUE, stop_event=_WEBRTC_STOP_EVENT):
            # 用户已点击停止：立即停止，后续由最终定稿收尾（不再更新内存缓冲区）
            if _WEBRTC_STOP_EVENT.is_set():
                break

            # 实时更新内存缓冲区，供前端逐字显示（在落库前更新，保证显示与识别同步）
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

        # 用户停止则冻结缓冲区（前端不再出现新内容）；自然结束则保持
        if _WEBRTC_STOP_EVENT.is_set():
            _RT_LIVE.mark_stopped()
        # 最终定稿：以数据库里已保存的 final 段落为准
        _finalize_realtime_meeting(meeting_id, llm_key, source="webrtc")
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
        _close_webrtc_debug_wav()


def _get_live_meeting() -> Meeting | None:
    """返回当前实时任务对应的 Meeting（若 session 中记录了进行中/刚完成的任务）。"""
    active_id = st.session_state.get("rt_meeting_id")
    if not active_id:
        return None
    with SessionLocal() as db:
        return db.get(Meeting, active_id)


def _render_realtime_result(meeting: Meeting, llm_key: str) -> None:
    """渲染已完成（或失败）的实时流式会议结果（静态，可交互）。"""
    if meeting.error_message:
        st.error(f"实时处理未能完成：{meeting.error_message}")

    with SessionLocal() as db:
        segments = db.scalars(
            select(TranscriptSegment)
            .where(TranscriptSegment.meeting_id == meeting.id)
            .order_by(TranscriptSegment.sequence)
        ).all()
        decisions = db.scalars(select(Decision).where(Decision.meeting_id == meeting.id)).all()
        actions = db.scalars(
            select(ActionItem)
            .join(Decision, Decision.id == ActionItem.decision_id)
            .where(Decision.meeting_id == meeting.id)
        ).all()

    final_count = len([s for s in segments if not s.is_partial])
    if final_count == 0:
        st.warning(f"会议「{meeting.title}」处理完成，但未识别到有效语音片段。{meeting.error_message or '请检查音频来源或改用其他录音方式。'}")
    else:
        st.success(f"会议「{meeting.title}」处理完成，共识别 {final_count} 个片段。可前往「决策追踪看板」或「会议详情」查看与维护。")

    if segments:
        st.subheader("实时转写内容")
        parts = []
        for seg in segments:
            if seg.is_partial:
                parts.append(f"**[{seg.start_time}]** *{seg.text}*  \n_(识别中…)_")
            else:
                end = seg.end_time or ""
                parts.append(f"**[{seg.start_time}-{end}]** {seg.text}")
        st.markdown("\n\n".join(parts))
    else:
        st.info("本次未保存到转写内容（可能音频无有效语音或处理中断）。")

    if decisions:
        st.subheader(f"已抽取决策/任务（{len(decisions)} 条）")
        for idx, decision in enumerate(decisions, start=1):
            st.markdown(f"**{idx}.** {decision.content}")
            related = [a for a in actions if a.decision_id == decision.id]
            for action in related:
                st.markdown(f"   - 任务：{action.content}（负责人：{action.owner or '未分配'}）")
    else:
        st.info("未抽取到明确的决策/任务。可在「会议详情」中手动补录。")

    if st.button("开始新的实时处理", type="primary", key="rt_new"):
        st.session_state.rt_meeting_id = None
        st.session_state.rt_processing = False
        st.session_state.rt_audio_path = None
        st.session_state.rt_title = ""
        st.session_state.rt_started = False
        st.session_state.rt_webrtc_mode = False
        st.session_state.rt_internal_mode = False
        st.session_state.rt_webrtc_stopped = False
        st.session_state.rt_internal_stopped = False
        st.session_state.rt_stopped_at = None
        st.rerun()


def _render_webrtc_controls() -> object | None:
    """渲染 streamlit-webrtc 麦克风组件，返回其上下文对象。"""
    if not _STREAMLIT_WEBRTC_OK:
        st.error("streamlit-webrtc 未正确加载，无法使用麦克风实时录音。请改用「上传音频文件」或检查依赖安装。")
        return None
    try:
        ctx = webrtc_streamer(
            key="rt-webrtc-mic",
            mode=WebRtcMode.SENDONLY,
            audio_processor_factory=WebRTCAudioProcessor,
            rtc_configuration=RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            ),
            media_stream_constraints={"audio": True, "video": False},
        )
        return ctx
    except Exception as exc:
        st.error(f"初始化麦克风组件失败：{exc}")
        return None


def _live_watch_realtime(
    meeting_id: int, llm_key: str, *, webrtc_mode: bool = False, internal_mode: bool = False
) -> None:
    """在「实时流式处理」页上进行「边识别边看」的实时刷新（已修复停止逻辑）。

    后台线程持续把转写/决策写入数据库；本函数每 ~1.5 秒通过 streamlit-autorefresh
    触发一次页面重绘，因此无需等待整段语音结束即可看到部分转写与已抽取的决策。
    使用 autorefresh 取代 while+time.sleep+st.empty，并用 st.text/st.write 等简单元素
    替代复杂 Markdown，可显著降低 React removeChild 报错概率。
    WebRTC 模式下会在顶部持续渲染麦克风组件，保证音频流不中断。
    系统内部音频模式下显示停止按钮。
    切换到其他页面会中断本页刷新（但后台处理继续），在目标页面同样会实时刷新。
    """
    # 内存实时缓冲区快照：前端显示的数据源，与数据库解耦，从根本上避免
    # 「点击停止后仍继续出现新内容」的竞态（停止时缓冲区已被冻结）。
    live_segments, live_stopped = _RT_LIVE.snapshot()
    session_stopped = (webrtc_mode and st.session_state.get("rt_webrtc_stopped")) or (
        internal_mode and st.session_state.get("rt_internal_stopped")
    )
    stopped = session_stopped or live_stopped

    # 未停止时渲染采集控件 / 停止按钮；停止后不再渲染麦克风组件，避免继续采集
    if not stopped:
        if webrtc_mode:
            ctx = _render_webrtc_controls()
            # 显式「停止麦克风录音」按钮：点击即立即停止识别，不依赖 webrtc_streamer 内部状态
            if st.button("⏹ 停止麦克风录音", key="rt_webrtc_stop_btn", type="primary"):
                _WEBRTC_STOP_EVENT.set()
                _RT_LIVE.mark_stopped()  # 立即冻结显示，停止后绝不再出现新文字
                # 丢弃队列中尚未识别的音频，避免用户点击停止后仍继续识别已采集的声音
                while not _WEBRTC_AUDIO_QUEUE.empty():
                    try:
                        _WEBRTC_AUDIO_QUEUE.get_nowait()
                    except queue.Empty:
                        break
                st.session_state.rt_webrtc_stopped = True
                st.session_state.rt_stopped_at = time.time()
                st.rerun()
            # 兜底：检测到 webrtc_streamer 自带的 STOP 导致不 playing 时也停止
            if ctx is not None and not ctx.state.playing and st.session_state.get("rt_started"):
                _WEBRTC_STOP_EVENT.set()
                _RT_LIVE.mark_stopped()
                while not _WEBRTC_AUDIO_QUEUE.empty():
                    try:
                        _WEBRTC_AUDIO_QUEUE.get_nowait()
                    except queue.Empty:
                        break
                st.session_state.rt_webrtc_stopped = True
                st.session_state.rt_stopped_at = time.time()
        elif internal_mode:
            st.info("🔴 正在采集系统内部音频…识别结果会逐句出现在下方。")
            if st.button("停止内部录音", key="rt_internal_stop_live"):
                _INTERNAL_AUDIO_STOP_EVENT.set()
                _RT_LIVE.mark_stopped()
                # 丢弃队列中尚未识别的音频
                while not _INTERNAL_AUDIO_QUEUE.empty():
                    try:
                        _INTERNAL_AUDIO_QUEUE.get_nowait()
                    except queue.Empty:
                        break
                st.session_state.rt_internal_stopped = True
                st.session_state.rt_stopped_at = time.time()
                st.rerun()

    with SessionLocal() as db:
        m = db.get(Meeting, meeting_id)
        if m is None:
            st.error("未找到对应的实时会议记录。")
            return
        status = m.processing_status
        error = m.error_message
        # 决策/任务来自数据库（后台抽取，不要求逐字刷新）
        decisions = db.scalars(select(Decision).where(Decision.meeting_id == meeting_id)).all()
        actions = db.scalars(
            select(ActionItem)
            .join(Decision, Decision.id == ActionItem.decision_id)
            .where(Decision.meeting_id == meeting_id)
        ).all()

    st.markdown("---")
    if error:
        st.error(f"实时处理出错：{error}")
    elif status == "进行中":
        if stopped:
            # 用户已点击停止：明确告知不再采集/识别新声音，避免与「正在实时识别」同时出现
            st.info("🛑 已停止录音，正在生成最终纪要…（不再采集/识别新声音）")
        else:
            if internal_mode:
                hint = "点击上方「停止内部录音」结束采集"
                stats = _INTERNAL_AUDIO_STATS
                stats_lock = _INTERNAL_AUDIO_STATS_LOCK
                label = "系统内部音频"
            elif webrtc_mode:
                hint = "点击上方「⏹ 停止麦克风录音」结束"
                stats = _WEBRTC_AUDIO_STATS
                stats_lock = _WEBRTC_AUDIO_STATS_LOCK
                label = "麦克风"
            else:
                hint = "可切换到其他页面，后台继续识别"
                stats = None
                stats_lock = None
                label = "文件"
            st.info(f"🔴 正在实时识别「{m.title}」…（{hint}；转写与决策会逐句出现）")
            # 实时音频诊断：帮助用户判断麦克风/内部音频是否真的收到了声音
            if stats_lock is not None:
                with stats_lock:
                    total_bytes = stats["bytes"]
                    frames = stats["frames"]
                    rms_max = stats["rms_max"]
                    sample_rate = stats.get("sample_rate", 0)
                    channels = stats.get("channels", 0)
                duration = total_bytes / 32000 if total_bytes else 0  # 16kHz mono 16bit = 32000 bytes/s
                st.caption(
                    f"[{label}诊断] 已接收音频：{total_bytes} 字节（约 {duration:.1f} 秒）｜"
                    f"帧数：{frames}｜原始采样率：{sample_rate} Hz｜原始声道：{channels}｜"
                    f"最大 RMS：{rms_max:.1f}（低于 50 通常表示静音/未授权）"
                )
                if _WEBRTC_DEBUG_PATH and webrtc_mode:
                    st.caption(f"调试录音文件：{_WEBRTC_DEBUG_PATH}")
    else:
        st.success(f"✅ 会议「{m.title}」处理完成")

    # 转写内容：优先读内存实时缓冲区（逐字/识别中），停止后缓冲区已冻结故不再新增；
    # 缓冲区为空时回退到数据库（早期或文件模式）。
    st.subheader("实时转写内容")
    display_segments = live_segments
    if not display_segments:
        with SessionLocal() as db:
            rows = db.scalars(
                select(TranscriptSegment)
                .where(TranscriptSegment.meeting_id == meeting_id)
                .order_by(TranscriptSegment.sequence)
            ).all()
            display_segments = [
                {"start": r.start_time, "end": r.end_time, "text": r.text, "is_partial": bool(r.is_partial)}
                for r in rows
            ]
    # 停止后只展示已定稿片段，避免残留「识别中…」的 partial 继续显示
    if stopped:
        display_segments = [s for s in display_segments if not s["is_partial"]]

    if not display_segments:
        st.caption("正在等待首个识别结果…" if not stopped else "未产生转写内容。")
    else:
        lines = []
        for seg in display_segments:
            if seg["is_partial"]:
                lines.append(f"[{seg['start']}] {seg['text']}  (识别中…)")
            else:
                end = seg["end"] or ""
                lines.append(f"[{seg['start']}-{end}] {seg['text']}")
        st.text("\n".join(lines))

    # 决策/任务：用简单列表展示
    st.subheader("已抽取决策/任务")
    if not decisions:
        st.caption("尚未抽取到决策/任务，继续识别中…" if not stopped else "未抽取到决策/任务。")
    else:
        for idx, decision in enumerate(decisions, start=1):
            st.write(f"{idx}. {decision.content}")
            for action in actions:
                if action.decision_id == decision.id:
                    st.write(f"   - 任务：{action.content}（负责人：{action.owner or '未分配'}）")

    if status == "进行中":
        # 用户已点击停止：缩短刷新间隔，尽快切换到完成视图；否则保持常规间隔
        if stopped:
            st_autorefresh(interval=800, limit=None, key="rt_autorefresh_halt")
        else:
            st_autorefresh(interval=1500, limit=None, key="rt_autorefresh")
    else:
        # 处理完成/失败后，自动切到结果视图（下一次 rerun 时 _get_live_meeting 会进入 _render_realtime_result）
        st.rerun()


def _live_watch_dashboard(meeting_id: int) -> None:
    """在「决策追踪看板」上对进行中的实时任务做自动刷新，让看板在语音未结束时就有内容。

    改用 streamlit-autorefresh 替代 while+time.sleep+st.empty，并用简单文本元素避免 React 报错。
    """
    with SessionLocal() as db:
        m = db.get(Meeting, meeting_id)
        status = m.processing_status if m else "已完成"
        segments = db.scalars(
            select(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting_id)
        ).all()
        decisions = db.scalars(select(Decision).where(Decision.meeting_id == meeting_id)).all()
        actions = db.scalars(
            select(ActionItem)
            .join(Decision, Decision.id == ActionItem.decision_id)
            .where(Decision.meeting_id == meeting_id)
        ).all()

    n_final = len([s for s in segments if not s.is_partial])
    n_partial = len([s for s in segments if s.is_partial])
    st.info(
        f"🔴 实时处理中：已识别 {n_final} 个片段（{n_partial} 句识别中），"
        f"已抽取 {len(decisions)} 条决策 / {len(actions)} 条任务。"
    )
    st.caption("看板每 1.5 秒自动刷新；切换页面可前往其他界面查看，处理完成后看板自动更新为完整视图。")

    if decisions:
        st.write("实时抽取的决策/任务：")
        for idx, d in enumerate(decisions, start=1):
            st.write(f"{idx}. {d.content}")

    if status == "进行中":
        st_autorefresh(interval=1500, limit=None, key="dash_autorefresh")
    else:
        st.rerun()


def _start_realtime_processing(app_id: str, asr_key: str, llm_key: str) -> None:
    """启动文件/录音实时流式识别后台线程，并把当前 meeting 切到 live 视图。"""
    audio_path = st.session_state.rt_audio_path
    title = st.session_state.get("rt_title", "")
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

    st.session_state.rt_meeting_id = meeting.id
    st.session_state.rt_processing = True
    st.session_state.rt_error = None
    st.session_state.rt_started = True
    st.session_state.rt_webrtc_mode = False
    st.session_state.rt_internal_mode = False
    st.session_state.rt_webrtc_stopped = False
    st.session_state.rt_internal_stopped = False
    st.session_state.rt_stopped_at = None
    _RT_LIVE.reset()  # 清空实时缓冲区，避免沿用上一次任务的内容

    thread = threading.Thread(
        target=_run_realtime_processing,
        args=(meeting.id, audio_path, app_id, asr_key, llm_key),
        daemon=True,
    )
    thread.start()


def _start_webrtc_realtime_processing(app_id: str, asr_key: str, llm_key: str) -> None:
    """启动 WebRTC 麦克风实时流式识别后台线程。"""
    title = st.session_state.get("rt_title", "")
    with SessionLocal() as db:
        meeting = Meeting(
            title=title.strip() or "实时麦克风会议",
            audio_path=None,
            processing_status="进行中",
            summary="实时麦克风转写进行中…",
            transcript="",
            error_message="",
        )
        db.add(meeting)
        db.commit()
        db.refresh(meeting)

    st.session_state.rt_meeting_id = meeting.id
    st.session_state.rt_processing = True
    st.session_state.rt_error = None
    st.session_state.rt_started = True
    st.session_state.rt_webrtc_mode = True
    st.session_state.rt_internal_mode = False
    st.session_state.rt_webrtc_stopped = False
    st.session_state.rt_internal_stopped = False
    st.session_state.rt_stopped_at = None

    # 提前开启本地调试录音，确保从麦克风收到的第一帧就能被记录
    _start_webrtc_debug_wav()

    thread = threading.Thread(
        target=_run_webrtc_realtime_processing,
        args=(meeting.id, app_id, asr_key, llm_key),
        daemon=True,
    )
    thread.start()


def _run_internal_realtime_processing(
    meeting_id: int,
    device_index: int,
    app_id: str,
    asr_key: str,
    llm_key: str,
) -> None:
    """在后台线程中执行系统内部音频实时流式转写与增量决策抽取。

    音频来自本机声卡回环/虚拟音频设备（通过 sounddevice 采集），
    以 16kHz 单声道 int16 PCM 推入 _INTERNAL_AUDIO_QUEUE，由讯飞 RTASR 实时识别。
    异常会写回 meeting.error_message。
    """
    try:
        import sounddevice as sd

        # 清空残留音频，避免把上次的静音/噪声推入新识别任务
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
            samplerate=16000,
            channels=1,
            dtype="int16",
            callback=_internal_audio_callback,
            device=device_index,
            blocksize=None,  # 让 PortAudio 自动选择合适块大小，避免某些设备不支持 640 样本
        )

        with stream:
            service = XunfeiRealtimeSpeechService(app_id, asr_key)
            last_final_count = 0
            last_analyze_ts = time.time()

            for segments in service.transcribe_stream_from_queue(_INTERNAL_AUDIO_QUEUE, stop_event=_INTERNAL_AUDIO_STOP_EVENT):
                # 用户已点击停止：立即停止，后续由最终定稿收尾（不再更新内存缓冲区）
                if _INTERNAL_AUDIO_STOP_EVENT.is_set():
                    break

                # 实时更新内存缓冲区，供前端逐字显示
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

        # 用户停止则冻结缓冲区；自然结束则保持
        if _INTERNAL_AUDIO_STOP_EVENT.is_set():
            _RT_LIVE.mark_stopped()
        # 最终定稿：以数据库里已保存的 final 段落为准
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


def _start_internal_realtime_processing(device_index: int, app_id: str, asr_key: str, llm_key: str) -> None:
    """启动系统内部音频实时流式识别后台线程。"""
    title = st.session_state.get("rt_title", "")
    with SessionLocal() as db:
        meeting = Meeting(
            title=title.strip() or "实时内部音频会议",
            audio_path=None,
            processing_status="进行中",
            summary="实时内部音频转写进行中…",
            transcript="",
            error_message="",
        )
        db.add(meeting)
        db.commit()
        db.refresh(meeting)

    st.session_state.rt_meeting_id = meeting.id
    st.session_state.rt_processing = True
    st.session_state.rt_error = None
    st.session_state.rt_started = True
    st.session_state.rt_webrtc_mode = False
    st.session_state.rt_internal_mode = True
    st.session_state.rt_webrtc_stopped = False
    st.session_state.rt_internal_stopped = False
    st.session_state.rt_stopped_at = None

    thread = threading.Thread(
        target=_run_internal_realtime_processing,
        args=(meeting.id, device_index, app_id, asr_key, llm_key),
        daemon=True,
    )
    thread.start()


def _handle_rt_file_input() -> None:
    """处理音频文件上传，并将文件路径持久化到 session_state。"""
    if st.session_state.rt_audio_path:
        st.info(f"已选择音频：{Path(st.session_state.rt_audio_path).name}")
        if st.button("重新选择"):
            st.session_state.rt_audio_path = None
            st.session_state.rt_started = False
            st.session_state.rt_webrtc_mode = False
            st.session_state.rt_internal_mode = False
            st.rerun()
    else:
        upload = st.file_uploader("选择音频文件", type=["mp3", "wav", "m4a"], key="rt_upload")
        if upload:
            suffix = Path(upload.name).suffix
            dest = UPLOAD_DIR / f"rt_{uuid.uuid4().hex[:10]}{suffix}"
            dest.write_bytes(upload.getbuffer())
            st.session_state.rt_audio_path = str(dest)
            st.session_state.rt_started = False
            st.session_state.rt_webrtc_mode = False
            st.session_state.rt_internal_mode = False
            st.rerun()


def _render_webrtc_input(app_id: str, asr_key: str, llm_key: str) -> None:
    """渲染 WebRTC 麦克风输入：用户点击 START 后，边录音边启动实时识别。

    若 streamlit-webrtc 未安装、浏览器无麦克风或用户拒绝授权，均给出明确提示。
    """
    if not _STREAMLIT_WEBRTC_OK:
        st.warning(
            "麦克风实时录音组件未就绪（streamlit-webrtc 未安装或初始化失败）。"
            "请改用「上传音频文件」方式，或执行：pip install streamlit-webrtc"
        )
        return

    ctx = _render_webrtc_controls()
    if ctx is None:
        st.warning("麦克风组件初始化失败。请检查设备麦克风，或改用「上传音频文件」。")
        return

    # 用户已点击 START 开始采集：启动识别后台线程
    if ctx.state.playing:
        if not st.session_state.get("rt_started"):
            _start_webrtc_realtime_processing(app_id, asr_key, llm_key)
            st.rerun()
        else:
            st.info("🎙️ 麦克风采集中…识别结果会逐句出现在下方。")
    else:
        st.info("请点击上方「START」开启麦克风，即可边说话边出文字；说完后点击「STOP」结束。")
        st.caption(
            "提示：若上方未出现 START 按钮，或提示「无法访问麦克风」，"
            "说明当前浏览器/设备未检测到麦克风或已被禁用。请改用「上传音频文件」方式。"
        )


def _render_internal_audio_input(app_id: str, asr_key: str, llm_key: str) -> None:
    """渲染系统内部音频（声卡回环/虚拟声卡）输入：无需实体麦克风即可录音识别。

    使用 sounddevice 在服务端直接采集本机音频输入设备，把 16kHz 单声道 int16 PCM
    推入 _INTERNAL_AUDIO_QUEUE，由讯飞 RTASR 实时识别。
    """
    try:
        import sounddevice as sd
    except Exception:
        st.warning(
            "系统内部音频录制组件未就绪（sounddevice 未安装或初始化失败）。"
            "请改用「上传音频文件」方式，或执行：pip install sounddevice"
        )
        return

    devices = _list_input_audio_devices()
    if not devices:
        st.warning(
            "未检测到任何音频输入设备，无法使用系统内部音频录制。"
            "请改用「上传音频文件」方式，或在系统中启用/安装虚拟声卡（如 VB-CABLE、BlackHole、立体声混音）。"
        )
        return

    loopback_candidates = [d for d in devices if d.get("is_loopback")]
    default_device = loopback_candidates[0] if loopback_candidates else devices[0]
    default_index = int(default_device["index"])
    option_labels = {f"{d['name']} (设备 {d['index']})": int(d["index"]) for d in devices}
    label_list = list(option_labels.keys())
    default_label = next(
        (lab for lab, idx in option_labels.items() if idx == default_index),
        label_list[0],
    )
    selected_label = st.selectbox(
        "选择音频采集设备",
        label_list,
        index=label_list.index(default_label),
        key="rt_internal_device",
    )
    selected_index = option_labels[selected_label]

    if loopback_candidates and selected_index == default_index:
        st.caption(f"已自动选择疑似回环/内部音频设备：{selected_label}")
    else:
        st.caption(
            "提示：若要选择系统内部音频（如立体声混音/Stereo Mix），请从列表中挑选对应设备；"
            "若无该设备，可先安装虚拟声卡（如 VB-CABLE / BlackHole）并重启浏览器。"
        )

    if st.button("开始内部录音", type="primary", key="rt_internal_start"):
        _start_internal_realtime_processing(selected_index, app_id, asr_key, llm_key)
        st.rerun()


def render_realtime_page() -> None:
    st.header("实时流式处理")
    st.caption(
        "上传音频或录音后，系统将音频以流式方式推送到讯飞实时语音转写引擎，"
        "文字随音频**逐句实时出现（无需等待整段结束）**；转写的同时系统会持续抽取决策与待办并写入数据库，"
        "可在本页或「决策追踪看板」同步查看。处理过程中可自由切换页面，后台任务不会中断。"
    )

    app_id = os.getenv("IFLYTEK_APP_ID", "").strip()
    asr_key = os.getenv("IFLYTEK_ASR_SECRET_KEY", "").strip()
    llm_key = os.getenv("IFLYTEK_API_PASSWORD", "").strip()

    if not (app_id and asr_key):
        st.error("实时流式处理需要讯飞配置（IFLYTEK_APP_ID + IFLYTEK_ASR_SECRET_KEY）。请在控制台开通「实时语音转写」服务后设置环境变量。")
        return

    _init_rt_session_state()

    st.text_input("会议标题", placeholder="例如：周度产品评审会", key="rt_title")
    source = st.radio(
        "音频来源",
        ["上传音频文件", "麦克风录音", "系统内部音频（无需麦克风）"],
        horizontal=True,
        key="rt_source",
    )

    # 若存在实时任务（进行中或刚完成），优先展示其进度/结果，避免页面切换后丢失上下文。
    live = _get_live_meeting()
    if live is not None:
        webrtc_mode = st.session_state.get("rt_webrtc_mode", False)
        internal_mode = st.session_state.get("rt_internal_mode", False)
        if live.processing_status == "进行中":
            _live_watch_realtime(live.id, llm_key, webrtc_mode=webrtc_mode, internal_mode=internal_mode)
        else:
            _render_realtime_result(live, llm_key)
        return

    if source == "麦克风录音":
        _render_webrtc_input(app_id, asr_key, llm_key)
        return

    if source == "系统内部音频（无需麦克风）":
        _render_internal_audio_input(app_id, asr_key, llm_key)
        return

    _handle_rt_file_input()

    if not st.session_state.get("rt_audio_path"):
        st.info("请选择音频文件，然后点击下方按钮开始处理。")
        return

    # 上传音频文件：保留手动确认按钮。
    if st.button("开始实时流式处理", type="primary", key="rt_start"):
        _start_realtime_processing(app_id, asr_key, llm_key)
        _live_watch_realtime(st.session_state.rt_meeting_id, llm_key, webrtc_mode=False)
        return


# --- 角色与登录（面向企业高管：高管看概览，秘书可维护）---
DEMO_USERS = {
    "exec": {"password": "exec123", "role": "高管", "name": "高管用户"},
    "sec": {"password": "sec123", "role": "秘书", "name": "秘书用户"},
}


def current_user() -> dict | None:
    """返回当前登录用户字典 {"username","password","role","name"} 或 None。"""
    return st.session_state.get("auth_user")


def current_role() -> str:
    user = current_user()
    return user["role"] if user else ""


def can_edit() -> bool:
    """秘书拥有编辑/维护权限；高管为只读查看。"""
    return current_role() == "秘书"


def require_login() -> dict:
    """未登录则展示登录页并停止；已登录返回用户字典。

    演示账号：高管 exec/exec123，秘书 sec/sec123。
    """
    user = current_user()
    if user:
        return user
    st.title("会议纪要管家 · 登录")
    st.caption("面向企业高管的会议纪要、实时流数据与决策追踪系统")
    with st.form("login_form"):
        username = st.text_input("用户名")
        password = st.text_input("密码", type="password")
        submitted = st.form_submit_button("登录", type="primary")
    if submitted:
        info = DEMO_USERS.get((username or "").strip())
        if info and info["password"] == password:
            st.session_state.auth_user = {"username": (username or "").strip(), **info}
            st.rerun()
        else:
            st.error("用户名或密码错误。演示账号：exec/exec123（高管），sec/sec123（秘书）。")
    st.info("演示账号：\n- 高管 exec / exec123：查看管理层概览与决策追踪\n- 秘书 sec / sec123：可编辑、维护任务与决策")
    st.stop()
    return {}


def main() -> None:
    init_db()
    st.set_page_config(page_title="会议纪要管家", page_icon="🗂️", layout="wide")
    user = require_login()
    st.title("会议纪要管家")
    st.caption("面向企业高管的会议纪要、实时流数据与决策追踪系统")

    st.sidebar.markdown(f"👤 **{user.get('name', '')}**（{user.get('role', '')}）")
    if st.sidebar.button("退出登录"):
        del st.session_state.auth_user
        st.rerun()

    PAGES = ["实时流式处理", "会议管理", "会议处理", "会议详情", "决策追踪看板"]
    jump = st.session_state.pop("rt_jump_page", None)
    index = PAGES.index(jump) if jump in PAGES else 0
    page = st.sidebar.radio("功能导航", PAGES, index=index)
    if page == "实时流式处理":
        render_realtime_page()
    elif page == "会议管理":
        render_meeting_list()
    elif page == "会议处理":
        render_processing_page()
    elif page == "会议详情":
        render_detail_page()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
