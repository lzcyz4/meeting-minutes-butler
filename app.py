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
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from dotenv import load_dotenv
from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, select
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
            else:
                raise RuntimeError("讯飞实时转写返回了空结果，请检查音频内容是否包含有效语音。")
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
    with SessionLocal() as db:
        if db.scalar(select(Meeting.id).limit(1)) is None:
            seed_demo_meeting(db)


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
    st.caption("创建会议、上传音频，并在处理完成后查看纪要与决策进度。")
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
                if st.button("删除", key=f"meet_del_{item.id}", type="secondary", help="删除此会议及其转写、决策、任务记录（不可恢复）"):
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
            if right.button(label, key=f"decision_{decision.id}"):
                decision.confirmed = not decision.confirmed
                state = "人工确认" if decision.confirmed else "取消确认"
                log_decision_change(db, decision, state, f"决策状态变更为：{'已确认' if decision.confirmed else '待确认'}。")
                db.commit()
                st.rerun()
        st.subheader("待办事项")
        for action in actions:
            with st.expander(f"{effective_status(action)} · {action.content}", expanded=effective_status(action) != "已完成"):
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
                    # 看板上的逐条删除入口（之前只能去「会议详情」逐条删）
                    if st.button("删除此任务", key=f"dash_del_{action.id}", type="secondary"):
                        log_change(db, action, "人工删除", "在决策追踪看板中手动删除。")
                        db.delete(action)
                        db.commit()
                        st.toast(f"已删除：{action.content[:20]}…", icon="🗑️")
                        st.rerun()


def render_realtime_page() -> None:
    st.header("实时流式处理")
    st.caption("音频以流式方式推送到讯飞实时语音转写引擎，文字随音频实时返回并显示在屏幕上。")

    app_id = os.getenv("IFLYTEK_APP_ID", "").strip()
    asr_key = os.getenv("IFLYTEK_ASR_SECRET_KEY", "").strip()
    llm_key = os.getenv("IFLYTEK_API_PASSWORD", "").strip()

    if not (app_id and asr_key):
        st.error("实时流式处理需要讯飞配置（IFLYTEK_APP_ID + IFLYTEK_ASR_SECRET_KEY）。请在控制台开通「实时语音转写」服务后设置环境变量。")
        return

    title = st.text_input("会议标题", placeholder="例如：周度产品评审会", key="rt_title")
    source = st.radio("音频来源", ["上传音频文件", "麦克风录音"], horizontal=True)

    audio_path: str | None = None
    if source == "上传音频文件":
        upload = st.file_uploader("选择音频文件", type=["mp3", "wav", "m4a"], key="rt_upload")
        if upload:
            suffix = Path(upload.name).suffix
            dest = UPLOAD_DIR / f"rt_{uuid.uuid4().hex[:10]}{suffix}"
            dest.write_bytes(upload.getbuffer())
            audio_path = str(dest)
    else:
        audio_val = st.audio_input("点击录音", key="rt_mic")
        if audio_val:
            dest = UPLOAD_DIR / f"rt_{uuid.uuid4().hex[:10]}.wav"
            dest.write_bytes(audio_val.getbuffer())
            audio_path = str(dest)

    if not audio_path:
        st.info("请选择音频文件或录制音频后点击下方按钮开始处理。")
        return

    if not st.button("开始实时流式处理", type="primary"):
        return

    # --- Real-time streaming ASR ---
    service = XunfeiRealtimeSpeechService(app_id, asr_key)
    transcript_box = st.empty()
    status_box = st.empty()
    progress = st.progress(0, text="正在连接讯飞实时语音转写服务…")

    final_segments: list[SegmentPayload] = []
    try:
        for segments in service.transcribe_stream(audio_path):
            final_segments = segments
            transcript_box.markdown(
                "\n\n".join(f"**[{s.start_time}]** {s.text}" for s in segments)
            )
            status_box.info(f"正在实时识别… 已完成 {len(segments)} 个段落")
    except RuntimeError as exc:
        st.error(str(exc))
        return

    progress.progress(0.9, text="实时转写完成，正在生成会议纪要…")
    status_box.success(f"实时转写完成，共 {len(final_segments)} 个段落。")

    # --- LLM summary ---
    if not llm_key:
        st.warning("未配置 IFLYTEK_API_PASSWORD，跳过大模型纪要生成。转写全文已保存。")
        transcript_text = "\n".join(s.text for s in final_segments)
        with SessionLocal() as db:
            meeting = Meeting(
                title=title.strip() or "实时流式会议",
                audio_path=audio_path,
                processing_status="已完成",
                summary="未生成摘要（未配置星火大模型）。",
                transcript=transcript_text,
            )
            db.add(meeting)
            db.flush()
            for i, s in enumerate(final_segments, 1):
                db.add(TranscriptSegment(
                    meeting_id=meeting.id, sequence=i,
                    start_time=s.start_time, end_time=s.end_time,
                    text=s.text, segment_summary="会议转写片段。", displayed=True,
                ))
            db.commit()
            st.session_state.meeting_id = meeting.id
        progress.progress(1.0, text="处理完成。")
        st.success("转写结果已保存，可前往「会议详情」查看。")
        return

    try:
        llm = XunfeiIntelligenceService(llm_key)
        summary, decisions = llm.analyze(final_segments)
    except RuntimeError as exc:
        st.error(str(exc))
        return

    transcript_text = "\n".join(f"[{s.start_time}-{s.end_time}] {s.text}" for s in final_segments)
    with SessionLocal() as db:
        meeting = Meeting(
            title=title.strip() or "实时流式会议",
            audio_path=audio_path,
            processing_status="已完成",
            summary=summary,
            transcript=transcript_text,
        )
        db.add(meeting)
        db.flush()
        for i, s in enumerate(final_segments, 1):
            db.add(TranscriptSegment(
                meeting_id=meeting.id, sequence=i,
                start_time=s.start_time, end_time=s.end_time,
                text=s.text, segment_summary=s.summary, displayed=True,
            ))
        for d in decisions:
            decision = Decision(meeting_id=meeting.id, content=d.content, source_text=d.source_text, confirmed=False)
            db.add(decision)
            db.flush()
            db.add(DecisionLog(decision_id=decision.id, operation="AI 辅助抽取", detail="实时转写完成后由系统抽取决策，等待人工确认。"))
            action = ActionItem(
                decision_id=decision.id, content=d.task, owner=d.owner,
                deadline=d.deadline, status="待确认",
            )
            db.add(action)
            db.flush()
            db.add(ActionLog(action_id=action.id, operation="AI 辅助抽取", detail="实时转写完成后由系统生成任务，等待人工确认。"))
        db.commit()
        st.session_state.meeting_id = meeting.id

    progress.progress(1.0, text="处理完成：实时转写 + 纪要生成。")
    st.subheader("会议摘要")
    if summary and summary.strip():
        st.info(summary)
    else:
        st.warning("大模型未返回摘要，可能是转写内容过短。下方显示原始转写内容：")
        st.text(transcript_text)

    if decisions:
        st.subheader("决策与待办")
        for d in decisions:
            st.markdown(f"- **{d.content}**（{d.owner}）")
    else:
        st.caption("未识别到明确决策或待办事项。")
    st.success("处理完成，可前往「会议详情」维护任务或下载 Word 纪要。")


def main() -> None:
    init_db()
    st.set_page_config(page_title="会议纪要管家", page_icon="🗂️", layout="wide")
    st.title("会议纪要管家")
    st.caption("面向企业高管的会议纪要、实时流数据与决策追踪系统")
    page = st.sidebar.radio("功能导航", ["实时流式处理", "会议管理", "会议处理", "会议详情", "决策追踪看板"])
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
