"""会议纪要管家 — 核心逻辑单元测试。

运行：在虚拟环境中执行 ``pytest``（依赖见 requirements-dev.txt）。
这些测试只覆盖纯函数与 RTASR 帧解析，不依赖讯飞网络/密钥。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import date, timedelta

from app import (
    XunfeiRealtimeSpeechService,
    _has_meaningful_text,
    effective_status,
    format_timestamp_ms,
    is_overdue,
)


def test_format_timestamp_ms():
    assert format_timestamp_ms(0) == "00:00"
    assert format_timestamp_ms(65000) == "01:05"
    assert format_timestamp_ms(342000) == "05:42"


def test_has_meaningful_text():
    assert _has_meaningful_text("你好世界") is True
    assert _has_meaningful_text("abc123") is True
    assert _has_meaningful_text("。") is False
    assert _has_meaningful_text("   ") is False
    assert _has_meaningful_text("") is False


class _FakeAction:
    def __init__(self, status, deadline):
        self.status = status
        self.deadline = deadline


def test_is_overdue_and_effective():
    overdue = _FakeAction("进行中", date.today() - timedelta(days=2))
    assert is_overdue(overdue) is True
    assert effective_status(overdue) == "已逾期"

    done = _FakeAction("已完成", date.today() - timedelta(days=2))
    assert is_overdue(done) is False
    assert effective_status(done) == "已完成"


def test_extract_text_final():
    frame = '{"cn":{"st":{"bg":1630,"ed":3500,"type":"0","rt":[{"ws":[{"cw":[{"w":"你好"}]},{"cw":[{"w":"世界"}]}]}]}}}'
    text, bg, ed, seg_type = XunfeiRealtimeSpeechService._extract_text(frame)
    assert text == "你好世界"
    assert bg == 1630 and ed == 3500
    assert seg_type == "0"


def test_extract_text_partial():
    frame = '{"cn":{"st":{"bg":1630,"ed":3500,"type":"1","rt":[{"ws":[{"cw":[{"w":"在"}]}]}]}}}'
    text, bg, ed, seg_type = XunfeiRealtimeSpeechService._extract_text(frame)
    assert text == "在"
    assert seg_type == "1"


def test_extract_text_empty_rt():
    frame = '{"cn":{"st":{"bg":0,"ed":0,"type":"1","rt":[]}}}'
    text, _, _, seg_type = XunfeiRealtimeSpeechService._extract_text(frame)
    assert text == ""
