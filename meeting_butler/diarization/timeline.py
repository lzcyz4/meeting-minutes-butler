"""流式处理层 — 音频时间轴缓冲（声学证据保留）。

这是说话人分离能落地的前提。原来实时链路把 PCM 发出后即丢弃，而识别结果
（``bg`` / ``ed`` 毫秒时间戳）是在音频推出去之后才回来的——没有历史音频，
就无法把「这句话是谁说的」与「这段声音是什么音色」对应起来，说话人分离
只能退化成按文本猜人名。

本类以「已追加的样本总数」为唯一时钟，把 PCM 追加进缓冲，并支持按毫秒区间
切片。时间原点与讯飞 RTASR 的 ``bg`` / ``ed`` 一致——都是从**本次会话音频
的第一帧**开始计，因此两边的时间轴天然对齐，无需额外做时间戳换算。

内存：16kHz / 16bit / 单声道下 120 秒约 3.8 MB，按 ``keep_ms`` 滚动裁掉旧
音频即可长期运行。裁剪只影响「过早的音频」，而 RTASR 的 final 结果延迟通常
在 1–3 秒内，120 秒的保留窗口留有充分余量。

线程安全：识别结果由消费者线程读取，音频由推送线程写入（本地链路中两者
甚至可能是同一线程的不同阶段），故所有读写都在同一把锁内完成。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from .features import BYTES_PER_MS, SAMPLE_RATE


@dataclass(frozen=True)
class TimelineSegment:
    """时间轴上的一个语音区间标注（``speaker`` 可为匿名标签或姓名）。

    说话人分离的参考标注（评测用）与系统输出（假设）共用这一结构，
    两者都挂在同一毫秒时间轴上，保证 DER 计算时无坐标系换算误差。
    """

    start_ms: int
    end_ms: int
    speaker: str

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


class AudioTimeline:
    """按时间轴保留最近一段 PCM，供说话人分离按识别时间戳取音。"""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        keep_ms: int = 120_000,
    ):
        self.sample_rate = sample_rate
        self.keep_ms = max(int(keep_ms), 1000)
        self._lock = threading.Lock()
        self._buffer = bytearray()
        #: 缓冲区首字节对应的样本下标（全局时间轴上的位置）
        self._start_sample = 0
        #: 已追加的总样本数
        self._total_samples = 0

    # -- 写入 --

    def append(self, pcm: bytes) -> None:
        """追加一帧 PCM 并滚动裁剪超期数据。"""
        if not pcm:
            return
        with self._lock:
            self._buffer.extend(pcm)
            self._total_samples += len(pcm) // 2
            self._trim_locked()

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._start_sample = 0
            self._total_samples = 0

    # -- 读取 --

    @property
    def total_ms(self) -> float:
        """已追加音频的总时长（毫秒）。"""
        with self._lock:
            return self._samples_to_ms(self._total_samples)

    @property
    def retained_ms(self) -> float:
        """当前缓冲区仍保留的时长（毫秒）。"""
        with self._lock:
            return self._samples_to_ms(len(self._buffer) // 2)

    def slice_ms(self, start_ms: float, end_ms: float) -> bytes:
        """取 ``[start_ms, end_ms)`` 区间的 PCM；越界自动裁剪到可用范围。

        返回空字节表示该区间已不在保留窗口内，调用方应沿用上一位说话人。
        """
        with self._lock:
            if end_ms <= start_ms:
                return b""
            first = self._ms_to_samples(start_ms)
            last = self._ms_to_samples(end_ms)
            available = len(self._buffer) // 2
            low = max(0, first - self._start_sample)
            high = min(available, last - self._start_sample)
            if high <= low:
                return b""
            return bytes(self._buffer[low * 2: high * 2])

    def is_available(self, start_ms: float, end_ms: float) -> bool:
        """该区间是否完整落在保留窗口内。"""
        with self._lock:
            first = self._ms_to_samples(start_ms)
            last = self._ms_to_samples(end_ms)
            return (
                first >= self._start_sample
                and last <= self._start_sample + len(self._buffer) // 2
                and last > first
            )

    # -- 内部 --

    def _trim_locked(self) -> None:
        keep_samples = int(self.keep_ms * self.sample_rate / 1000.0)
        total = len(self._buffer) // 2
        if total <= keep_samples:
            return
        drop = total - keep_samples
        del self._buffer[: drop * 2]
        self._start_sample += drop

    def _ms_to_samples(self, milliseconds: float) -> int:
        return int(round(milliseconds * self.sample_rate / 1000.0))

    def _samples_to_ms(self, samples: int) -> float:
        return samples * 1000.0 / self.sample_rate

    @staticmethod
    def duration_ms(pcm: bytes) -> float:
        """按 16bit 单声道估算 PCM 时长（毫秒）。"""
        return len(pcm) / BYTES_PER_MS
