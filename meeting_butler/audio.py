"""接入层 — 多源音频采集与归一化。

对应开题报告「音频采集层」：把上传音频 / 桌面麦克风 / 系统内部音频三类来源
统一为 **16kHz / 16bit / 单声道 PCM**，并提供设备枚举、音量统计、采集回写
与转码工具。本模块只处理"音频"，不涉及识别与业务逻辑。

多线程约定：采集回调运行于 sounddevice 的音频线程，只做「统计 + 入队」，
不做任何耗时操作，保证实时流不被阻塞。
"""
from __future__ import annotations

import math
import queue
import tempfile
import threading
import uuid
import wave
from pathlib import Path

from .config import UPLOAD_DIR

# 目标音频规格（讯飞 RTASR 要求 16kHz / 16bit / 单声道）
TARGET_SAMPLE_RATE = 16000
TARGET_SAMPLE_WIDTH = 2
TARGET_CHANNELS = 1

# 帧参数：每 40ms 推送 1280 字节 PCM
FRAME_SIZE = 1280
FRAME_INTERVAL = 0.04

# 回环/虚拟音频设备识别关键字（系统内部音频来源）
LOOPBACK_KEYWORDS = [
    "立体声混音", "stereo mix", "wave out", "cable output", "cable",
    "blackhole", "soundflower", "monitor", "loopback", "回环",
]


# ---------------------------------------------------------------------------
# 采集队列 / 统计（麦克风与系统内部音频各一套，互不干扰）
# ---------------------------------------------------------------------------

def make_audio_queue(maxsize: int = 2000) -> queue.Queue:
    return queue.Queue(maxsize=maxsize)


MIC_AUDIO_QUEUE: queue.Queue = make_audio_queue()
MIC_STOP_EVENT = threading.Event()
MIC_AUDIO_STATS = {"bytes": 0, "rms_max": 0.0, "frames": 0, "sample_rate": TARGET_SAMPLE_RATE, "channels": TARGET_CHANNELS}
MIC_AUDIO_STATS_LOCK = threading.Lock()

INTERNAL_AUDIO_QUEUE: queue.Queue = make_audio_queue()
INTERNAL_AUDIO_STOP_EVENT = threading.Event()
INTERNAL_AUDIO_STATS = {"bytes": 0, "rms_max": 0.0, "frames": 0}
INTERNAL_AUDIO_STATS_LOCK = threading.Lock()

# 麦克风调试录音（便于排查"收不到音频"问题）
_MIC_DEBUG_WAV: wave.Wave_write | None = None
_MIC_DEBUG_WAV_LOCK = threading.Lock()
_MIC_DEBUG_PATH: Path | None = None


def pcm_rms(pcm: bytes) -> float:
    """计算 16bit 小端 PCM 的均方根音量，用于静音判定。"""
    n = len(pcm) // 2
    if n == 0:
        return 0.0
    sum_sq = sum(
        int.from_bytes(pcm[i:i + 2], "little", signed=True) ** 2
        for i in range(0, len(pcm), 2)
    )
    return math.sqrt(sum_sq / n)


# ---------------------------------------------------------------------------
# 设备枚举
# ---------------------------------------------------------------------------

def list_input_audio_devices() -> list[dict[str, object]]:
    """枚举本机可用音频输入设备（含回环/虚拟设备），供界面下拉选择。"""
    try:
        import sounddevice as sd
    except Exception as exc:  # pragma: no cover - 依赖缺失时降级
        print(f"[list_input_audio_devices] import error: {exc}")
        return []
    try:
        devices = sd.query_devices()
        inputs: list[dict[str, object]] = []
        for idx, dev in enumerate(devices):
            max_in = int(dev.get("max_input_channels", 0))
            if max_in > 0:
                name = str(dev.get("name", ""))
                is_loopback = any(kw in name.lower() for kw in LOOPBACK_KEYWORDS)
                inputs.append({
                    "index": idx,
                    "name": name,
                    "channels": max_in,
                    "is_loopback": is_loopback,
                })
        return inputs
    except Exception as exc:  # pragma: no cover
        print(f"[list_input_audio_devices] error: {exc}")
        return []


# ---------------------------------------------------------------------------
# 调试录音（麦克风）
# ---------------------------------------------------------------------------

def start_mic_debug_wav() -> None:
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
            _MIC_DEBUG_WAV.setnchannels(TARGET_CHANNELS)
            _MIC_DEBUG_WAV.setsampwidth(TARGET_SAMPLE_WIDTH)
            _MIC_DEBUG_WAV.setframerate(TARGET_SAMPLE_RATE)
        except Exception as exc:
            print(f"[mic] debug wav open error: {exc}")
            _MIC_DEBUG_WAV = None


def write_mic_debug_pcm(pcm: bytes) -> None:
    with _MIC_DEBUG_WAV_LOCK:
        if _MIC_DEBUG_WAV is not None:
            try:
                _MIC_DEBUG_WAV.writeframes(pcm)
            except Exception as exc:
                print(f"[mic] debug wav write error: {exc}")


def close_mic_debug_wav() -> None:
    global _MIC_DEBUG_WAV, _MIC_DEBUG_PATH
    with _MIC_DEBUG_WAV_LOCK:
        if _MIC_DEBUG_WAV is not None:
            try:
                _MIC_DEBUG_WAV.close()
            except Exception:
                pass
            _MIC_DEBUG_WAV = None
            print(f"[mic] debug wav saved: {_MIC_DEBUG_PATH}")


# ---------------------------------------------------------------------------
# sounddevice 回调：统计 + 入队
# ---------------------------------------------------------------------------

def _drain(audio_queue: queue.Queue) -> None:
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break


def _enqueue(audio_queue: queue.Queue, pcm: bytes) -> None:
    try:
        audio_queue.put(pcm, timeout=0.005)
    except queue.Full:
        try:
            audio_queue.get_nowait()
            audio_queue.put_nowait(pcm)
        except Exception:
            pass


def mic_audio_callback(indata, frames: int, time_info, status) -> None:
    """麦克风采集回调：统计音量 + 入队 + 调试录音。"""
    try:
        if MIC_STOP_EVENT.is_set():
            return
        pcm = bytes(indata)
        rms = pcm_rms(pcm)
        with MIC_AUDIO_STATS_LOCK:
            MIC_AUDIO_STATS["bytes"] += len(pcm)
            MIC_AUDIO_STATS["frames"] += 1
            if rms > MIC_AUDIO_STATS["rms_max"]:
                MIC_AUDIO_STATS["rms_max"] = rms
        _enqueue(MIC_AUDIO_QUEUE, pcm)
        write_mic_debug_pcm(pcm)
    except Exception as exc:
        print(f"[mic_audio_callback] error: {exc}")


def internal_audio_callback(indata, frames: int, time_info, status) -> None:
    """系统内部音频（回环/虚拟声卡）采集回调。"""
    try:
        if INTERNAL_AUDIO_STOP_EVENT.is_set():
            return
        pcm = bytes(indata)
        rms = pcm_rms(pcm)
        with INTERNAL_AUDIO_STATS_LOCK:
            INTERNAL_AUDIO_STATS["bytes"] += len(pcm)
            INTERNAL_AUDIO_STATS["frames"] += 1
            if rms > INTERNAL_AUDIO_STATS["rms_max"]:
                INTERNAL_AUDIO_STATS["rms_max"] = rms
        _enqueue(INTERNAL_AUDIO_QUEUE, pcm)
    except Exception as exc:
        print(f"[internal_audio_callback] error: {exc}")


def reset_mic_state() -> None:
    MIC_STOP_EVENT.clear()
    _drain(MIC_AUDIO_QUEUE)
    with MIC_AUDIO_STATS_LOCK:
        MIC_AUDIO_STATS.update({"bytes": 0, "rms_max": 0.0, "frames": 0})


def reset_internal_state() -> None:
    INTERNAL_AUDIO_STOP_EVENT.clear()
    _drain(INTERNAL_AUDIO_QUEUE)
    with INTERNAL_AUDIO_STATS_LOCK:
        INTERNAL_AUDIO_STATS.update({"bytes": 0, "rms_max": 0.0, "frames": 0})


def stop_mic_capture() -> None:
    MIC_STOP_EVENT.set()
    _drain(MIC_AUDIO_QUEUE)


def stop_internal_capture() -> None:
    INTERNAL_AUDIO_STOP_EVENT.set()
    _drain(INTERNAL_AUDIO_QUEUE)


# ---------------------------------------------------------------------------
# 音频时长与转码
# ---------------------------------------------------------------------------

def estimate_duration_ms(audio_path: str) -> int:
    file_size = Path(audio_path).stat().st_size
    return max(1, (file_size * 8) // 128)


def get_audio_duration_ms(audio_path: str) -> int:
    """获取音频时长（毫秒）；优先 mutagen，缺失时按码率估算。"""
    try:
        from mutagen import File as MutagenFile
    except ImportError:
        return estimate_duration_ms(audio_path)
    try:
        audio = MutagenFile(audio_path)
        if audio is not None and getattr(audio.info, "length", None):
            return max(1, int(round(audio.info.length * 1000)))
    except Exception:
        return estimate_duration_ms(audio_path)
    return estimate_duration_ms(audio_path)


def transcode_to_wav_16k_mono(src_path: str) -> str:
    """将任意音频转码为 16kHz/16bit/单声道 WAV，返回临时文件路径。

    仅依赖 ``miniaudio``，无需本地 ffmpeg（与开题报告技术栈一致）。
    已符合目标规格的文件直接原样返回，避免无谓转码。
    """
    try:
        import miniaudio
    except ImportError as e:
        raise RuntimeError(
            "音频转码依赖缺失（miniaudio），无法将录音转为 16kHz/16bit/单声道 PCM。"
            "请执行：pip install miniaudio numpy"
        ) from e

    try:
        wi = miniaudio.wav_get_file_info(src_path)
        if (wi.sample_rate == TARGET_SAMPLE_RATE
                and wi.nchannels == TARGET_CHANNELS
                and wi.sample_width == TARGET_SAMPLE_WIDTH):
            return src_path
    except Exception:
        pass

    source = Path(src_path)
    stat = source.stat()
    # 缓存键带上文件大小与修改时间，避免同名不同内容复用旧临时文件
    dst = Path(tempfile.gettempdir()) / (
        f"asr_{source.stem}_{stat.st_size}_{int(stat.st_mtime)}_{TARGET_SAMPLE_RATE}.wav"
    )
    if dst.exists():
        return str(dst)

    # 显式指定输出格式/声道/采样率：miniaudio 默认把流重采样到设备采样率（常为 44.1k），
    # 若再按文件原始采样率算比例，时长会错（实测 13.9s 的 mp3 被放大成 51s，VAD 后识别为空）。
    with wave.open(str(dst), "w") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(TARGET_SAMPLE_WIDTH)
        wf.setframerate(TARGET_SAMPLE_RATE)
        for raw in miniaudio.stream_file(
            src_path,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=TARGET_CHANNELS,
            sample_rate=TARGET_SAMPLE_RATE,
            frames_to_read=TARGET_SAMPLE_RATE * 10,
        ):
            wf.writeframes(raw)

    return str(dst)


def read_pcm_from_file(audio_path: str) -> bytes:
    """读取音频文件并转为目标规格 PCM 字节流（文件来源的流式推送用）。"""
    wav_path = transcode_to_wav_16k_mono(audio_path)
    with wave.open(wav_path, "rb") as wf:
        return wf.readframes(wf.getnframes())


# ---------------------------------------------------------------------------
# 实时会话音频落盘（供会议结束后的离线重聚类）
# ---------------------------------------------------------------------------

#: 单场会话最多落盘多少音频（32 KB/s × 3 小时 ≈ 345 MB；超过后停止写入并告警一次）
REALTIME_RECORDING_MAX_BYTES = 32 * 1024 * 3 * 3600


def realtime_recording_path(meeting_id: int) -> Path:
    """实时会话的 PCM 落盘路径。

    用「会议 id」直接推导文件名，而不是靠跨模块传状态：会话结束时
    ``pipeline.finalize_realtime_meeting`` 只需按 id 就能找回录音。
    """
    return Path(UPLOAD_DIR) / f"rt_meeting_{int(meeting_id)}.pcm"


class PcmRecorder:
    """把推流的 16 kHz / 16 bit / 单声道 PCM 边写边落盘。

    为什么需要：实时链路只能边收边判（在线贪心聚类），而实测离线重聚类能把 DER 从
    51.21% 降到 31.49%。要享受这个结果，就必须把会话期间的完整音频留下来——在线
    ``AudioTimeline`` 只保留最近一小段（滚动缓冲），不足以做全局重聚类。

    失败不抛异常（磁盘满等情况只告警一次），因为录音只是后处理的输入，不该拖垮识别。
    """

    def __init__(self, path: Path | str, *, max_bytes: int = REALTIME_RECORDING_MAX_BYTES):
        self.path = Path(path)
        self.max_bytes = max_bytes
        self._handle = None
        self._written = 0
        self._warned = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("wb")
        except Exception:
            self._handle = None

    @property
    def bytes_written(self) -> int:
        return self._written

    @property
    def active(self) -> bool:
        return self._handle is not None

    def append(self, chunk: bytes) -> None:
        """追加一帧 PCM；达到上限或句柄不可用时静默跳过。"""
        if not chunk or self._handle is None:
            return
        if self._written + len(chunk) > self.max_bytes:
            if not self._warned:
                self._warned = True
                print(f"[PcmRecorder] 录音已达上限 {self.max_bytes} 字节，停止写入")
            return
        try:
            self._handle.write(chunk)
            self._written += len(chunk)
        except Exception:
            self._handle = None

    def close(self) -> Path | None:
        """关闭并返回文件路径；一个字都没写时删掉空文件并返回 ``None``。"""
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
        if self._written <= 0:
            self.discard()
            return None
        return self.path

    def discard(self) -> None:
        """删除录音文件（收尾处理后调用，避免磁盘膨胀）。"""
        self.close_handle()
        try:
            self.path.unlink(missing_ok=True)
        except Exception:
            pass

    def close_handle(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
