"""抽取与知识层 — 决策要素抽取引擎。

统一编排两条抽取路径，与开题报告的模型设计对应：

* **主路径（模型）**：调用 ``IntelligenceService``（星火大模型），
  以结构化 Prompt 约束输出 JSON，再经三级降级解析器容错；
* **兜底路径（规则）**：模型超时 / 未配置 / 输出不可解析时切换到
  ``services.rule_extractor``，保证链路不中断。

同时预留 ``ElementExtractor`` 抽象，后续接入基于 BIO 标注的序列标注模型
（TASK / PERSON / TIME 三类标签）时只需替换实现，不动上层调用。
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from datetime import date

from ..domain import DecisionPayload, SegmentPayload
from . import rule_extractor as rules

# 摘要为空的兜底占位
EMPTY_SUMMARY = "未生成摘要。"


class ElementExtractor(ABC):
    """决策要素抽取器抽象（BIO 标注模型的可替换接入点）。"""

    name: str = "base"

    @abstractmethod
    def extract(self, segments: list[SegmentPayload]) -> list[DecisionPayload]:
        """从已锁定片段中抽取决策与三要素。"""


class RuleElementExtractor(ElementExtractor):
    """规则抽取器：关键词触发 + 正则边界 + 黑名单过滤。"""

    name = "rule"

    def extract(self, segments: list[SegmentPayload]) -> list[DecisionPayload]:
        return [DecisionPayload(**item) for item in rules.extract_decisions(segments)]


class LLMElementExtractor(ElementExtractor):
    """大模型抽取器：包装任意遵循 ``IntelligenceService`` 契约的服务。"""

    name = "llm"

    def __init__(self, service, fallback: ElementExtractor | None = None):
        self.service = service
        self.fallback = fallback or RuleElementExtractor()

    def extract(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload], str]:
        """返回 ``(摘要, 决策列表, 实际使用的抽取器名)``；失败自动降级。

        注意：为避免大模型单独重排摘要导致片段摘要丢失，这里只消费
        ``decisions`` 之外的摘要文本，片段摘要仍由调用方按顺序对齐。
        """
        try:
            summary, decisions = self.service.analyze(segments)
            normalized = [
                DecisionPayload(
                    content=d.content,
                    source_text=d.source_text,
                    task=d.task,
                    owner=d.owner,
                    deadline=d.deadline,
                    extractor="llm",
                    confidence=d.confidence or 0.85,
                    speaker=d.speaker,
                    source_start_time=d.source_start_time,
                    elements=d.elements,
                )
                for d in decisions
            ]
            return summary, normalized, "llm"
        except Exception as exc:
            decisions = self.fallback.extract(segments)
            summary = f"实时转写中（规则兜底抽取，大模型调用失败：{exc}）。"
            return summary, decisions, "rule"


def split_speaker(text: str, default: str = "SPK-0") -> tuple[str, str]:
    """从「张三：内容」形式中分离说话人标签，返回 ``(speaker, 正文)``。

    当前版本先输出文本级归属；接入说话人分离模型后可替换为声学判定结果。
    """
    m = re.match(r"^([^：:\s]{1,12})[：:]\s*(.+)$", text or "")
    if m:
        return m.group(1), m.group(2)
    return default, (text or "")


def summarize_fallback(transcript: str) -> str:
    """转写内容过短 / 摘要缺失时的兜底摘要。"""
    preview = (transcript or "")[:120].replace("\n", " ")
    if not preview:
        return "未生成摘要（转写内容为空）。"
    if len(transcript) > 120:
        preview += "…"
    return f"转写内容较短，未生成有效摘要。原文：{preview}"


def parse_deadline(raw: str | None) -> date | None:
    """把模型返回的日期字符串解析为 ``date``；非法或空值返回 None。

    优先按 ISO 格式解析；若模型返回的是自然语言（如「下周五前」「三天内」），
    则回退到规则抽取器 ``extract_deadline`` 做中文日期归一化。
    """
    value = str(raw or "").strip()
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        pass
    return rules.extract_deadline(value)
