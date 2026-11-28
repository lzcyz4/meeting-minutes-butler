"""实时会话落盘 + 收尾离线重聚类 — 测试。

不联网。落盘用例写在工作区根目录的临时文件（本机 pytest 的 tmp_path 不可用，
见 MEMORY.md），用完即删。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import meeting_butler.audio as audio_module
import meeting_butler.pipeline as pipeline
from meeting_butler.diarization.stream import StreamDiarization
from meeting_butler.domain import SegmentPayload

ROOT = Path(__file__).resolve().parent.parent


def _payload(start: str, end: str, speaker: str = "SPK-0") -> SegmentPayload:
    return SegmentPayload(start_time=start, end_time=end, text="测试语句", speaker=speaker)


class _DummyRecorder:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    def append(self, chunk: bytes) -> None:
        self.chunks.append(chunk)


# ---------------------------------------------------------------------------
# 落盘器
# ---------------------------------------------------------------------------

def test_pcm_recorder_round_trip():
    path = ROOT / "_test_rt_round_trip.pcm"
    try:
        recorder = audio_module.PcmRecorder(path)
        assert recorder.active
        recorder.append(b"\x00\x01" * 100)
        recorder.append(b"\x02\x03" * 50)
        assert recorder.bytes_written == 300
        returned = recorder.close()
        assert returned == path
        assert path.read_bytes() == b"\x00\x01" * 100 + b"\x02\x03" * 50
    finally:
        path.unlink(missing_ok=True)


def test_pcm_recorder_discards_empty_file():
    path = ROOT / "_test_rt_empty.pcm"
    try:
        recorder = audio_module.PcmRecorder(path)
        assert recorder.close() is None
        assert not path.exists()
    finally:
        path.unlink(missing_ok=True)


def test_pcm_recorder_respects_max_bytes():
    path = ROOT / "_test_rt_cap.pcm"
    try:
        recorder = audio_module.PcmRecorder(path, max_bytes=100)
        recorder.append(b"a" * 80)
        recorder.append(b"b" * 80)      # 超上限 → 丢弃
        assert recorder.bytes_written == 80
        recorder.close()
        assert path.stat().st_size == 80
    finally:
        path.unlink(missing_ok=True)


def test_realtime_recording_path_is_derived_from_meeting_id():
    path = audio_module.realtime_recording_path(7)
    assert path.name == "rt_meeting_7.pcm"
    assert path.parent.name == "uploads"


# ---------------------------------------------------------------------------
# 推送侧接线
# ---------------------------------------------------------------------------

def test_stream_feed_forwards_chunks_to_recorder():
    recorder = _DummyRecorder()
    stream = StreamDiarization()
    stream.attach_recorder(recorder)
    stream.feed(b"\x00" * 640)
    stream.feed(b"")
    assert recorder.chunks == [b"\x00" * 640]          # 空帧不落盘
    assert stream.timeline_ms >= 0


def test_start_recording_returns_none_when_disabled(monkeypatch):
    monkeypatch.setattr("meeting_butler.config.offline_diarization_backend", lambda: "off")
    assert pipeline._start_recording(999_999) is None


# ---------------------------------------------------------------------------
# 收尾离线重聚类
# ---------------------------------------------------------------------------

def test_refine_returns_original_when_backend_off(monkeypatch):
    monkeypatch.setattr("meeting_butler.config.offline_diarization_backend", lambda: "off")
    finals = [_payload("00:00", "00:02")]
    assert pipeline._refine_realtime_speakers(None, 1, finals) == finals


def test_refine_returns_original_on_missing_recording(monkeypatch, tmp_path=None):
    monkeypatch.setattr("meeting_butler.config.offline_diarization_backend", lambda: "statistical")
    monkeypatch.setattr(
        audio_module, "realtime_recording_path",
        lambda meeting_id: ROOT / "_definitely_missing_recording.pcm",
    )
    finals = [_payload("00:00", "00:02")]
    assert pipeline._refine_realtime_speakers(None, 1, finals) == finals


def test_refine_refills_speakers_from_recorded_pcm(monkeypatch):
    """用一段合成的周期音走完整链路：VAD → 嵌入 → 凝聚聚类 → 回填。"""
    path = ROOT / "_test_rt_refine.pcm"
    rate = audio_module.TARGET_SAMPLE_RATE
    tone = (0.1 * np.sin(2 * np.pi * 220 * np.arange(rate * 6) / rate) * 32767).astype(np.int16)
    try:
        path.write_bytes(tone.tobytes())
        monkeypatch.setattr("meeting_butler.config.offline_diarization_backend", lambda: "statistical")
        monkeypatch.setattr(audio_module, "realtime_recording_path", lambda meeting_id: path)

        finals = [
            _payload("00:00", "00:02", speaker="旧A"),
            _payload("00:02", "00:04", speaker="旧B"),
            _payload("00:04", "00:06", speaker="旧C"),
        ]
        refined = pipeline._refine_realtime_speakers(None, 1, finals)
        assert len(refined) == len(finals)
        assert all(item.speaker for item in refined)      # 回填后不留空标签
        assert not path.exists()                          # 处理完删除录音
    finally:
        path.unlink(missing_ok=True)


def test_refine_swallows_errors(monkeypatch):
    """后处理抛异常时返回原片段，不影响定稿。"""
    path = ROOT / "_test_rt_error.pcm"
    rate = audio_module.TARGET_SAMPLE_RATE
    try:
        path.write_bytes(np.zeros(rate * 2, dtype=np.int16).tobytes())
        monkeypatch.setattr("meeting_butler.config.offline_diarization_backend", lambda: "statistical")
        monkeypatch.setattr(audio_module, "realtime_recording_path", lambda meeting_id: path)
        monkeypatch.setattr(
            "meeting_butler.diarization.benchmark.segment_by_vad",
            lambda waveform, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        finals = [_payload("00:00", "00:02", speaker="甲")]
        assert pipeline._refine_realtime_speakers(None, 1, finals) == finals
    finally:
        path.unlink(missing_ok=True)
