"""公开语料 DER 与端到端时延 — 纯函数测试（不联网、不写任何文件）。

对应开题报告「研究内容 1」的说话人分离与「研究内容 4」的时延实测：
RTTM 参考标注解析与统计口径是这两项实测结果可复现的前提，必须独立可测。
"""
from __future__ import annotations

import pytest

from evaluation.diarization_public_eval import parse_rttm
from evaluation.latency_measurement import LatencyProbe, percentile, stats
from meeting_butler.audio import FRAME_INTERVAL, FRAME_SIZE

RTTM_SAMPLE = """\
SPEAKER meeting 1 0.000 1.500 <NA> <NA> spk1 <NA> <NA>
SPEAKER meeting 1 1.600 0.900 <NA> <NA> spk2 <NA> <NA>
;; 这是注释行，应被跳过
SPEAKER meeting 1 3.000 0.000 <NA> <NA> spk1 <NA> <NA>
SPEAKER meeting 1 4.000 1.000 <NA> <NA> <NA> <NA> <NA>
SPEAKER meeting 1 5.250 0.750 <NA> <NA> spk3 <NA> <NA>
malformed 1 2
"""


# ---------------------------------------------------------------------------
# RTTM 解析
# ---------------------------------------------------------------------------

def test_parse_rttm_keeps_only_valid_speaker_turns():
    turns = parse_rttm(RTTM_SAMPLE)
    assert [turn.speaker for turn in turns] == ["spk1", "spk2", "spk3"]


def test_parse_rttm_converts_seconds_to_milliseconds():
    first = parse_rttm(RTTM_SAMPLE)[0]
    assert first.start_ms == 0
    assert first.end_ms == 1500
    third = parse_rttm(RTTM_SAMPLE)[2]
    assert (third.start_ms, third.end_ms) == (5250, 6000)


def test_parse_rttm_sorts_by_start_and_handles_empty():
    turns = parse_rttm(RTTM_SAMPLE)
    assert [turn.start_ms for turn in turns] == sorted(turn.start_ms for turn in turns)
    assert parse_rttm("") == []
    assert parse_rttm(None) == []


# ---------------------------------------------------------------------------
# 统计口径
# ---------------------------------------------------------------------------

def test_percentile_edges():
    assert percentile([], 50) is None
    assert percentile([7.0], 50) == 7.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0
    assert percentile(list(range(1, 11)), 90) == 10.0 or percentile(list(range(1, 11)), 90) == 9.0


def test_stats_reports_expected_fields():
    assert stats([]) == {"count": 0}
    row = stats([100.0, 200.0, 300.0, 400.0])
    assert row["count"] == 4
    assert row["mean"] == 250.0
    assert row["min"] == 100.0
    assert row["max"] == 400.0
    assert row["p50"] <= row["p90"] <= row["max"]


# ---------------------------------------------------------------------------
# 时延位置换算（长音频下必须按实际推送帧数，而不是墙钟）
# ---------------------------------------------------------------------------

def test_audio_position_uses_send_marks_not_wall_clock():
    probe = LatencyProbe("dummy-app", "dummy-key")
    probe.t_start = 100.0
    probe.send_marks = [0.0, 0.04, 0.08, 0.12]
    # 起点：第 1 帧刚发出
    assert probe.audio_position_ms(100.0) == pytest.approx(40.0)
    # 0.085s 时已推完 3 帧
    assert probe.audio_position_ms(100.085) == pytest.approx(120.0)
    # 远超最后一帧：封顶为已推总帧数
    assert probe.audio_position_ms(150.0) == pytest.approx(160.0)


def test_audio_position_without_marks_is_zero():
    probe = LatencyProbe("dummy-app", "dummy-key")
    assert probe.audio_position_ms(123.0) == 0.0


def test_frame_geometry_matches_16k_mono_16bit():
    """1280 字节 / 40ms = 32 字节/毫秒，正是 16kHz × 16bit 单声道的字节率。"""
    assert FRAME_SIZE / (FRAME_INTERVAL * 1000.0) == 32.0
