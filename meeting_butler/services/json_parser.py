"""抽取与知识层 — 大模型输出的鲁棒解析（三级降级解析器）。

大模型输出的 JSON 存在不确定性：可能出现围栏代码块、未加引号的键、
中文标点、尾随逗号、甚至返回 Python 字面量。为此设计**三级降级**链路：

1. ``json.loads``         —— 标准路径，绝大多数情况直接成功；
2. 正则修复后再 ``json.loads`` —— 去围栏、补键引号、去尾随逗号；
3. ``ast.literal_eval``    —— 兜底，兼容单引号/布尔字面量等非严格 JSON。

任一级成功即返回；三级全失败才抛出异常，由上层切换到规则兜底抽取，
保证「转写—抽取」链路不中断（开题报告「大模型输出不确定性」的工程对策）。
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

FENCE_HEAD_RE = re.compile(r"^[\s]*`{1,3}(?:json)?[\s]*\n?", re.IGNORECASE)
FENCE_TAIL_RE = re.compile(r"\n?[\s]*`{1,3}[\s]*$")
# 裸键：位于 { 或 , 之后、以 : 结尾的标识符（中文/英文/数字/下划线）
BARE_KEY_RE = re.compile(r"([{,]\s*)([A-Za-z_\u4e00-\u9fff][\w\u4e00-\u9fff]*)(\s*:)")
# 裸中文值：位于 : 或 , 之后、以 , 或 } 或 ] 结尾且未加引号的中文串
BARE_CN_VALUE_RE = re.compile(r'([:,]\s*)([\u4e00-\u9fff][^"\[\]{},]*?)(\s*[,}\]])')
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")

# 模型可能使用中文键名，统一映射为内部英文字段
KEY_ALIASES = {
    "摘要": "summary",
    "纪要": "summary",
    "决议": "decisions",
    "决策": "decisions",
    "待办": "decisions",
    "片段摘要": "segment_summaries",
    "片段": "segment_summaries",
    "任务": "task",
    "负责人": "owner",
    "责任人": "owner",
    "截止时间": "deadline",
    "截止日期": "deadline",
    "期限": "deadline",
    "原文": "source_text",
    "原文依据": "source_text",
    "内容": "content",
    "决策内容": "content",
    "置信度": "confidence",
}


def strip_code_fence(text: str) -> str:
    """去掉 ```json / ``` 围栏。"""
    cleaned = FENCE_HEAD_RE.sub("", text or "")
    cleaned = FENCE_TAIL_RE.sub("", cleaned)
    return cleaned.strip()


def repair_json_text(text: str) -> str:
    """正则修复常见非严格 JSON 写法（补键引号、单引号转双引号、去尾随逗号）。

    腾讯/星火等模型偶尔返回不带引号的键（``{摘要:"ok"}``）或单引号字符串；
    这里在保持文本内容不变的前提下把语法修正为严格 JSON。
    """
    fixed = text or ""
    # 1) 未加引号的键（位于 { 或 , 之后、以 : 结尾）
    fixed = BARE_KEY_RE.sub(r'\1"\2"\3', fixed)
    # 2) 未加引号的中文值（位于 : 或 , 之后）
    fixed = BARE_CN_VALUE_RE.sub(r'\1"\2"\3', fixed)
    # 3) 单引号字符串 → 双引号
    fixed = re.sub(r"'([^'\\]*)'", r'"\1"', fixed)
    # 4) 去掉对象/数组末尾的多余逗号
    fixed = TRAILING_COMMA_RE.sub(r"\1", fixed)
    return fixed


def _normalize_keys(obj: Any) -> Any:
    """递归把中文键名映射为内部英文字段；无映射的键保持原样。"""
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            mapped = KEY_ALIASES.get(key, key) if isinstance(key, str) else key
            out[mapped] = _normalize_keys(value)
        return out
    if isinstance(obj, list):
        return [_normalize_keys(item) for item in obj]
    return obj


def parse_json_lenient(raw: str) -> dict:
    """三级降级解析原始文本，返回 dict（必要时自动解包单元素列表）。

    任一级成功即返回；三级全失败才抛出异常，由上层切到规则兜底抽取。
    """
    cleaned = strip_code_fence(raw)

    # 一级：标准解析
    data = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # 二级：正则修复（补键引号 / 单引号 / 去尾随逗号）后解析
        try:
            data = json.loads(repair_json_text(cleaned))
        except json.JSONDecodeError:
            # 三级：AST 字面量兜底（兼容 Python 风格的 dict 字面量）
            data = ast.literal_eval(repair_json_text(cleaned))

    if isinstance(data, list):
        data = data[0] if data else {}
    if not isinstance(data, dict):
        raise ValueError("解析结果不是字典")
    return _normalize_keys(data)


def parse_llm_content(content: str) -> dict:
    """解析大模型返回的 message.content（已含围栏清洗与键名归一）。"""
    return parse_json_lenient(content)
