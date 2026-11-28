"""流式识别引擎（可选增强）— FunASR Paraformer 真流式。

**为什么加它**：原有本地实时链路是「VAD 每 2 秒切一段 → 逐段送 Whisper」
（``LocalRealtimeSpeechService``），实测两个硬伤：

1. **跟不上实时**：5 分钟会议音频耗时 617 s（RTF≈2.06），队列越积越多，
   界面表现为「延迟极大」；
2. **转写漂移**：2 秒短片段缺乏上下文、且实时路径 ``beam_size=1, vad_filter=False``，
   中文输出会混入繁体字与幻觉串（如「小豆腐」「牛肉不懂以上的」），
   即用户反馈的「意义不明文字」。

换成 FunASR 的 ``paraformer-zh-streaming``（非自回归流式 Paraformer）后实测
（同一段 5 分钟真实会议，RTX 3050 Laptop 4GB / Ryzen 7 6800H，**纯 CPU 推理**）：

    首字延迟 427 ms｜单块 224 ms（块步长 600 ms）｜RTF 0.37｜输出简体、无幻觉串

与云端 RTASR 的契约完全一致（``text`` 累积、``▍`` 标记 partial、``speaker_for``
做分离回填），因此上层 ``pipeline`` / 界面无需改动，只换这一个服务。

**开关**：``LOCAL_ASR_ENGINE=funasr``（默认仍是 ``whisper``，保证可回滚）。
**模型目录**：``LOCAL_ASR_MODEL_DIR``，默认 ``data/models/paraformer-zh-streaming``。
"""
from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Generator, Iterable
from pathlib import Path

from ..domain import SegmentPayload
from .local import SpeakerTracker, extract_speaker_name

#: FunASR 官方流式配置：[0, 10, 5] → 块步长 600 ms
CHUNK_SIZE = [0, 10, 5]
#: 每块采样数（16 kHz × 10 帧 × 60 ms/帧 = 9600 采样 = 600 ms）
STRIDE_SAMPLES = CHUNK_SIZE[1] * 960
#: 16 kHz / 16 bit 单声道 = 32 字节/毫秒
BYTES_PER_MS = 32
#: 编码器/解码器回看块数（官方推荐值，越大越准但越慢）
ENCODER_CHUNK_LOOK_BACK = 4
DECODER_CHUNK_LOOK_BACK = 1
#: 每多少块收一个 final 片段（5 × 600 ms = 3 s，与 RTASR 的句感接近）
FINAL_EVERY_CHUNKS = 5

_MODEL_LOCK = threading.Lock()
#: 进程内共享的模型实例（按模型目录）；避免每次开始会话都重新加载 848 MB 权重
_MODEL_CACHE: dict[str, object] = {}


def preload(model_dir: str | Path | None = None) -> bool:
    """后台预热模型（供界面启动时调用，避免首次开始会话卡 20+ 秒）。"""
    try:
        service = FunAsrStreamingSpeechService(model_dir=model_dir, pace=False)
        service._load()  # noqa: SLF001 - 预热即加载
        return True
    except Exception:  # noqa: BLE001
        return False


def default_model_dir() -> Path:
    """模型目录：``LOCAL_ASR_MODEL_DIR`` 优先，否则仓库内 ``data/models/paraformer-zh-streaming``。"""
    env = os.getenv("LOCAL_ASR_MODEL_DIR", "").strip()
    if env:
        return Path(env)
    root = Path(__file__).resolve().parents[2]
    return root / "data" / "models" / "paraformer-zh-streaming"


class FunAsrStreamingSpeechService:
    """用 FunASR 流式 Paraformer 替换本地实时转写（契约与 RTASR 一致）。"""

    def __init__(
        self,
        *,
        diarization=None,
        model_dir: str | Path | None = None,
        final_every: int = FINAL_EVERY_CHUNKS,
        pace: bool | None = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        self.diarization = diarization
        self.tracker = SpeakerTracker()
        self.final_every = max(1, int(final_every))
        #: 是否按实时速度推进（文件演示时为 True 才像「边开会边出字」；
        #: ``LOCAL_ASR_PACE=0`` 可关闭以便测试跑得更快）
        if pace is None:
            pace = os.getenv("LOCAL_ASR_PACE", "1").strip().lower() not in ("0", "false", "no", "off")
        self.pace = pace
        self._model = None
        self._load_error = ""

    # -- 模型 --

    def _load(self):
        """惰性加载模型（进程内共享；首次约 10–23 s，之后所有会话复用）。"""
        key = str(self.model_dir.resolve())
        if key in _MODEL_CACHE:
            self._model = _MODEL_CACHE[key]
            return self._model
        with _MODEL_LOCK:
            if key in _MODEL_CACHE:
                self._model = _MODEL_CACHE[key]
                return self._model
            if not self.model_dir.exists():
                raise RuntimeError(f"未找到流式识别模型：{self.model_dir}")
            import logging
            import warnings

            warnings.filterwarnings("ignore")
            logging.getLogger("funasr").setLevel(logging.ERROR)
            try:
                from funasr import AutoModel

                model = AutoModel(
                    model=str(self.model_dir), disable_update=True, device="cpu",
                )
            except Exception as exc:  # noqa: BLE001
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(f"流式识别模型加载失败：{self._load_error}") from exc
            _MODEL_CACHE[key] = model
            self._model = model
        return self._model

    def is_available(self) -> tuple[bool, str]:
        if not self.model_dir.exists():
            return False, f"未找到模型目录：{self.model_dir}"
        try:
            self._load()
        except Exception as exc:  # noqa: BLE001
            return False, f"{exc}"
        return True, ""

    # -- 契约实现 --

    def transcribe_stream(self, audio_path: str) -> Generator[list[SegmentPayload], None, None]:
        """文件来源：整段读入 PCM，按 600 ms 块模拟实时推送。"""
        from ..audio import read_pcm_from_file

        if not audio_path or not Path(audio_path).exists():
            raise RuntimeError("未找到音频文件，无法进行流式转写。")
        pcm = read_pcm_from_file(audio_path)
        stride_bytes = int(STRIDE_SAMPLES * 2)

        def _frames() -> Iterable[bytes]:
            for index in range(0, len(pcm), stride_bytes):
                started = time.perf_counter()
                yield pcm[index:index + stride_bytes]
                if self.pace:
                    # 只补足「本块音频对应的真实时长 - 推理耗时」，
                    # 否则固定 sleep 会与推理时间叠加，使模拟推送整体慢于实时。
                    elapsed = time.perf_counter() - started
                    time.sleep(max(0.0, STRIDE_SAMPLES / 16000.0 - elapsed))

        yield from self._consume(_frames(), None)

    def transcribe_stream_from_queue(
        self,
        audio_queue: "queue.Queue",
        stop_event: "threading.Event | None" = None,
    ) -> Generator[list[SegmentPayload], None, None]:
        """设备来源：从采集队列边取边识别，支持随时停止。"""
        yield from self._consume(self._queue_frames(audio_queue, stop_event), stop_event)

    # -- 内部 --

    def _queue_frames(self, audio_queue, stop_event) -> Iterable[bytes]:
        stride_bytes = int(STRIDE_SAMPLES * 2)
        buffer = b""
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                chunk = audio_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if chunk is None:
                break
            buffer += chunk
            while len(buffer) >= stride_bytes:
                yield buffer[:stride_bytes]
                buffer = buffer[stride_bytes:]
        if buffer:
            yield buffer

    def _consume(self, frames: Iterable[bytes], stop_event) -> Generator[list[SegmentPayload], None, None]:
        """逐块推理：partial 实时刷新，每 ``final_every`` 块收一个 final。"""
        model = self._load()
        segments: list[SegmentPayload] = []
        cache: dict = {}
        buffer_text = ""
        buffer_start_ms = 0.0
        consumed_ms = 0.0
        chunks_since_final = 0
        last_label = ""

        def _speaker(start_ms: float, end_ms: float, text: str) -> str:
            nonlocal last_label
            if self.diarization is None:
                return self.tracker.update(text)
            result = self.diarization.speaker_for(start_ms, end_ms, text=text)
            label = result.label
            if label:
                name = extract_speaker_name(text)
                if name:
                    self.diarization.diarizer.rename(label, name)
                last_label = self.diarization.resolve(label)
            return last_label

        for frame in frames:
            if stop_event is not None and stop_event.is_set():
                break
            if not frame:
                continue
            if self.diarization is not None:
                self.diarization.feed(frame)
            consumed_ms += len(frame) / BYTES_PER_MS
            if len(frame) < STRIDE_SAMPLES * 2 * 0.5:   # 尾部残块也识别，但不算整块
                pass

            import numpy as np

            samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
            try:
                result = model.generate(
                    input=samples, cache=cache, is_final=False,
                    chunk_size=CHUNK_SIZE,
                    encoder_chunk_look_back=ENCODER_CHUNK_LOOK_BACK,
                    decoder_chunk_look_back=DECODER_CHUNK_LOOK_BACK,
                )
            except Exception:  # noqa: BLE001 - 单块失败不中断整场
                continue
            text = result[0].get("text", "") if result else ""
            if text:
                if not buffer_text:
                    buffer_start_ms = consumed_ms - len(frame) / BYTES_PER_MS
                buffer_text += text
            chunks_since_final += 1

            if buffer_text and chunks_since_final < self.final_every:
                yield segments[:] + [SegmentPayload(
                    _fmt(buffer_start_ms), "", buffer_text + "▍", "正在识别…",
                    _speaker(buffer_start_ms, consumed_ms, buffer_text),
                )]
                continue

            if buffer_text:
                speaker = _speaker(buffer_start_ms, consumed_ms, buffer_text)
                segments.append(SegmentPayload(
                    _fmt(buffer_start_ms), _fmt(consumed_ms), buffer_text,
                    "会议转写片段。", speaker,
                ))
                buffer_text = ""
                chunks_since_final = 0
                yield segments[:]

        # 收尾：最后不足一个 final 周期的文本补进结果
        if buffer_text:
            speaker = _speaker(buffer_start_ms, consumed_ms, buffer_text)
            segments.append(SegmentPayload(
                _fmt(buffer_start_ms), _fmt(consumed_ms), buffer_text,
                "会议转写片段。", speaker,
            ))
        if segments:
            yield segments[:]


def _fmt(milliseconds: float) -> str:
    seconds = max(int(milliseconds / 1000.0), 0)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
