"""流式处理层 — 实时音频流与说话人分离的接线层。

``SpeakerDiarizer`` 只回答「给我一段音频，这是谁」。真实链路比这麻烦：
识别引擎自己决定断句，我们在结果回来**之后**才知道边界，而那一刻音频早已
被推送出去了。因此需要一个「边推边留」的音频时间轴，在结果回来时按引擎给的
时间戳回溯取音。

```
推送线程:  ws.send(帧) ──► diarizer.feed(帧)   → AudioTimeline 滚动保留
消费线程:  final(bg, ed) ──► diarizer.speaker_for(bg, ed, text, rl)
                                    ↓
                            (说话人标签, 合并事件)
```

**为什么这能在「流式」里成立**：说话人分离不改变识别引擎的断句时机，也不
在推送路径上做任何计算——推流照旧 40ms 一帧，判定只在识别结果回来时补做一次
毫秒级的特征提取。所以它对目标延迟（1–2 秒）的贡献接近零，延迟仍由识别引擎
决定。

**线程安全**：推送与消费分属两个线程（``_sender`` 在 WebSocket 回调里起线程，
消费在主线程的生成器里），故 ``feed`` / ``speaker_for`` 都加锁。

**标签回改**：在线聚类可能事后合并两个说话人（merge），此时**已经产出的
转写片段**上写的是旧标签。``speaker_for`` 返回的 ``merges`` 交给上层去改写
历史片段，保证同一位说话人在整份记录里只有一个编号。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from .cluster import MergeEvent
from .diarizer import (
    DiarizationConfig,
    SpeakerDiarizer,
    SpeakerUpdate,
    build_diarizer,
)
from .timeline import AudioTimeline

#: 一次判定最多回看多少毫秒（防止识别引擎给出异常大的 end 时切片过长）
MAX_SLICE_MS = 30_000


@dataclass(frozen=True)
class StreamSpeaker:
    """一次流式判定的结果（供 ASR 层直接使用）。"""

    label: str
    merges: tuple[MergeEvent, ...] = ()
    #: True 表示该段没有产出判定，``label`` 是沿用的上一位说话人
    inherited: bool = False


class StreamDiarization:
    """把「边推边留的音频」与「事后按时间戳取音的分离」组合起来。"""

    def __init__(
        self,
        diarizer: SpeakerDiarizer | None = None,
        *,
        timeline: AudioTimeline | None = None,
        sample_rate: int = 16_000,
    ) -> None:
        self.diarizer = diarizer if diarizer is not None else build_diarizer()
        self.timeline = timeline if timeline is not None else AudioTimeline(sample_rate=sample_rate)
        self._lock = threading.Lock()
        #: 音频落盘器（可选）：把推出去的每一帧写盘，供会议结束后的离线重聚类
        self._recorder = None
        #: 最近一次判定出的标签，供「该段无判定」时沿用
        self._last_label = ""
        #: 已产出的片段 → 标签，供合并后回改
        self._labels: list[str] = []

    # -- 属性 --

    @property
    def enabled(self) -> bool:
        return self.diarizer.enabled

    @property
    def last_label(self) -> str:
        return self._last_label

    @property
    def speaker_count(self) -> int:
        return self.diarizer.speaker_count

    @property
    def timeline_ms(self) -> int:
        with self._lock:
            return self.timeline.total_ms

    def resolve(self, label: str) -> str:
        """把可能已被合并的旧标签折算到当前有效标签。"""
        return self.diarizer.resolve(label) or label

    # -- 推送侧 --

    def attach_recorder(self, recorder) -> None:
        """挂上音频落盘器（会话结束后供离线重聚类使用）。

        录音只依赖「推出去的每一帧」，因此与分离是否启用无关；未挂载时行为不变。
        """
        self._recorder = recorder

    def feed(self, pcm: bytes) -> None:
        """推送线程：把已送出的音频留在时间轴上，供事后回溯取音。"""
        if not pcm:
            return
        recorder = self._recorder
        if recorder is not None:
            recorder.append(pcm)
        if not self.diarizer.enabled:
            return
        with self._lock:
            self.timeline.append(pcm)

    # -- 消费侧 --

    def speaker_for(
        self,
        start_ms: float,
        end_ms: float,
        *,
        text: str = "",
        cloud_role: int = 0,
    ) -> StreamSpeaker:
        """消费线程：按识别引擎给的时间戳回溯取音并判定说话人。

        时间戳越界（引擎回传的 ``ed`` 超出已推送时长）时向**后**退让到当前
        可用音频的末尾，而不是放弃判定；退让后仍短于 ``min_segment_ms``
        才会返回「沿用上一位说话人」。
        """
        if not self.diarizer.enabled:
            return StreamSpeaker(label="", inherited=True)

        with self._lock:
            total_ms = self.timeline.total_ms
            begin = max(0.0, float(start_ms))
            finish = float(end_ms) if end_ms and end_ms > start_ms else total_ms
            finish = min(finish, float(total_ms))
            # 引擎的 ed 有时取整偏小，补足最小判定时长，避免把整段判成「太短」
            if finish - begin < self.diarizer.config.min_segment_ms and total_ms > begin:
                finish = min(float(total_ms), begin + self.diarizer.config.min_segment_ms)
            if finish - begin > MAX_SLICE_MS:
                finish = begin + MAX_SLICE_MS
            if finish <= begin:
                return StreamSpeaker(label=self._last_label, inherited=True)
            pcm = self.timeline.slice_ms(begin, finish)

        update: SpeakerUpdate = self.diarizer.assign(
            pcm, start_ms=begin, end_ms=finish, text=text, cloud_role=cloud_role,
        )
        label = update.label
        if not label:
            return StreamSpeaker(label=self._last_label, inherited=True)
        with self._lock:
            self._last_label = label
            self._labels.append(label)
        return StreamSpeaker(label=label, merges=update.merges)

    # -- 管理 --

    def snapshot(self) -> dict:
        return self.diarizer.snapshot()

    def reset(self) -> None:
        with self._lock:
            self.timeline.clear()
            self._last_label = ""
            self._labels.clear()
        self.diarizer.reset()


def attach_service_diarization(service, stream: StreamDiarization, *, enabled: bool = True):
    """把分离器挂到实时识别服务上（``None`` 表示关闭）。

    识别服务只需在推流循环里调用 ``self.diarization.feed``、在拿到 final 时
    调用 ``self.diarization.speaker_for``；未挂载时服务退化为「只转写不分离」。
    """
    service.diarization = stream if enabled else None
    return service


def build_stream_diarization(
    config: DiarizationConfig | None = None,
    *,
    enabled: bool = True,
) -> StreamDiarization | None:
    """按配置构造流式分离器；``enabled=False`` 时返回 ``None``。

    注意 ``build_diarizer`` 的签名是 ``(enabled, config)``——早期这里把
    ``config`` 按位置传给了 ``enabled``，``None`` 会被 ``bool()`` 成 ``False``，
    导致**实时链路实际拿到的是关闭状态的分离器**（说话人标签恒为空）。
    """
    if not enabled:
        return None
    return StreamDiarization(build_diarizer(config=config))


__all__ = [
    "MAX_SLICE_MS",
    "StreamDiarization",
    "StreamSpeaker",
    "attach_service_diarization",
    "build_stream_diarization",
]
