"""BIO 抽取器适配 — 把序列标注模型接入上层 ``ElementExtractor`` 契约。

开题报告「研究方法（3）」要求抽取模型「输出要素边界与类型；对跨句分散的
要素引入上下文拼接与规则后处理，以精确率、召回率与 F1 值评价效果」。
本模块负责其中的**模型输出 → 上层契约 + 规则后处理**这一段。

在四层架构中的位置
------------------
``annotation`` 子包（模型训练与推理）与 ``services.extraction``（抽取编排）
之间由本模块桥接。这样做的好处是：``extraction`` 不依赖 torch，未训练模型
时主链路照常工作；训练好模型后，只需把 :class:`BioElementExtractor` 装进
抽取编排即可，符合开题报告「可替换」的设计意图。

跨句要素补全（报告明确要求的「上下文拼接与规则后处理」）
------------------------------------------------------
会议口语中三要素常跨句分散，例如::

    陈琳：这次招标的事我来统筹。
    下周把投标文件交上去。

单看第二句有 TASK（提交投标文件）与 TIME（下周），但没有 PERSON——
责任人在上一句。本模块对这一情形的处理方式是**规则回溯**：先逐句独立
标注，再在缺 PERSON 时向前回溯若干句已抽出的责任人，唯一时承接。

这里刻意**不采用「把上文拼进当前句再送模型」的做法**。该做法曾在此实现，
但拼接后的文本（前导句 + 当前句）不在训练分布内，模型会整段失去判断力：
实测「王强，投标文件由你牵头」单独送能标出 PERSON，拼上上一句之后反而
一个实体都标不出来。上下文没带来收益，却压低了本句准确率，故改为
「本句边界只由模型对本句的预测决定，跨句补全交给规则回溯」。
"""
from __future__ import annotations

from ..domain import DecisionPayload, SegmentPayload
from ..services.rule_extractor import (
    extract_deadline,
    extract_elements,
    has_action_signal,
)
from .design import Span, spans_to_elements
from .model import BioTagger, load_tagger, model_available

#: 跨句回溯的默认窗口（向前看几句）
DEFAULT_CONTEXT_WINDOW = 2


class BioElementExtractor:
    """基于 BIO 序列标注的决策要素抽取器。

    实现 ``services.extraction.ElementExtractor`` 契约（``name`` + ``extract``），
    可直接替换 :class:`RuleElementExtractor` 或作为 :class:`LLMElementExtractor`
    的降级目标。

    降级策略：模型不可用（未装 torch / 未训练）时**自动退回规则抽取**，
    并把 ``extractor`` 标为 ``rule``，使产出来源在界面上仍可辨识——
    与项目既有的「生成来源必须可辨识」原则一致。
    """

    name = "bio"

    def __init__(
        self,
        tagger: BioTagger | None = None,
        *,
        model_dir=None,
        confidence: float = 0.9,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        allow_rule_fallback: bool = True,
    ):
        self._tagger = tagger
        self._model_dir = model_dir
        self.confidence = confidence
        self.context_window = max(0, context_window)
        self.allow_rule_fallback = allow_rule_fallback

    # -- 惰性加载：避免导入即要求 torch --

    @property
    def tagger(self) -> BioTagger | None:
        if self._tagger is None:
            self._tagger = load_tagger(self._model_dir)
        return self._tagger

    @property
    def available(self) -> bool:
        if self._tagger is not None:
            return True
        ok, _ = model_available(self._model_dir)
        return ok

    # -- 契约实现 --

    def extract(self, segments: list[SegmentPayload]) -> list[DecisionPayload]:
        """从已锁定片段抽取决策与三要素。

        与规则路径的关键差异：**是否成句由模型判定，而不是查关键词表**。
        规则路径用 ``has_action_signal`` 做闸门，遇到「把清单整理好发过去」
        这类不在词表里的自然表述会整句漏掉；本路径先让模型标注全部片段，
        再以「是否标出 TASK 跨度」作为成句依据，词表只用于兜底补全。

        流程：逐句独立标注 → 跨句回溯补责任人 → 规则补全（日期归一化等）。
        """
        tagger = self.tagger
        if tagger is None:
            if not self.allow_rule_fallback:
                return []
            from ..services.extraction import RuleElementExtractor

            return RuleElementExtractor().extract(segments)

        candidates = [s for s in segments if (s.text or "").strip()]
        if not candidates:
            return []

        # 逐句独立预测：不做文本拼接，保证本句判定不受上下文干扰。
        predictions = tagger.predict([seg.text for seg in candidates])

        per_segment: list[tuple[SegmentPayload, dict[str, str]]] = []
        for seg, pred in zip(candidates, predictions):
            spans: list[Span] = list(pred.span_pairs)
            per_segment.append((seg, spans_to_elements(seg.text, spans)))

        results: list[DecisionPayload] = []
        for index, (seg, elements) in enumerate(per_segment):
            if not elements.get("PERSON"):
                carried = self._lookback_owner(per_segment, index)
                if carried:
                    elements["PERSON"] = carried
            # 模型判定：没有 TASK 也没有 PERSON/TIME 的句子视为闲聊，直接跳过。
            if not any(elements.get(k) for k in ("TASK", "PERSON", "TIME")):
                continue
            # 只有出现 TASK 跨度、或规则词表命中时才当作待办产出，
            # 避免把「我们明年再看」这类纯议论句写成决策。
            if not elements.get("TASK") and not has_action_signal(seg.text):
                continue
            results.append(self._to_payload(seg, elements))
        return results

    # -- 内部 --

    def _lookback_owner(
        self,
        per_segment: list[tuple[SegmentPayload, dict[str, str]]],
        index: int,
    ) -> str:
        """向前回溯责任人；窗口内不唯一时返回空串。

        回溯来源是**前几句各自独立标注的结果**，而不是把上下文拼进当前句
        再预测一次：后者会污染本句判定（见模块 docstring），而逐句结果本身
        就带着「哪一句、什么位置」的信息，足以判断最近一次明确指派的负责人。

        只在窗口内责任人**唯一**时才承接。会议中发言人切换频繁，把上一位
        责任人直接套到当前句会把待办安到错的人头上，违反标注规范
        「宁漏不错、漏标可由人工补录，错标则污染确认队列」的原则。
        """
        if self.context_window <= 0:
            return ""
        window = per_segment[max(0, index - self.context_window): index]
        names = [
            value
            for _, elements in window
            if (value := (elements.get("PERSON") or "").strip())
        ]
        unique = list(dict.fromkeys(names))
        return unique[0] if len(unique) == 1 else ""

    def _to_payload(self, seg: SegmentPayload, elements: dict[str, str]) -> DecisionPayload:
        """组装 ``DecisionPayload``，并用规则路径补齐模型未覆盖的要素。

        模型与规则的**互补**关系：模型擅长边界判定（不受关键词表覆盖度限制），
        规则擅长日期归一化（「下周五前」→ ISO 日期）。二者结合的具体做法是
        ——必要时以规则结果补全缺失项，并保留 ``elements`` 原文以便审计。
        """
        task = elements.get("TASK", "") or ""
        owner = elements.get("PERSON", "") or ""
        time_text = elements.get("TIME", "") or ""

        deadline = None
        if time_text:
            deadline = extract_deadline(time_text) or None

        rule_elements = extract_elements(seg.text)
        if not deadline and rule_elements.get("TIME"):
            deadline = extract_deadline(rule_elements["TIME"]) or None
        if not owner and rule_elements.get("PERSON") and rule_elements["PERSON"] != "未指定":
            owner = rule_elements["PERSON"]
        if not task:
            task = rule_elements.get("TASK", "") or seg.text

        text = seg.text.rstrip().rstrip("▍").strip()
        merged = {
            "TASK": task,
            "PERSON": owner or "未指定",
            "TIME": time_text,
        }
        return DecisionPayload(
            content=text,
            source_text=text,
            task=task,
            owner=owner or "未指定",
            deadline=deadline,
            extractor="bio",
            confidence=self.confidence,
            speaker=seg.speaker,
            source_start_time=seg.start_time,
            elements=merged,
        )


def build_default_extractor(*, model_dir=None, prefer_bio: bool = True):
    """按可用性返回抽取器：模型就绪用 BIO，否则回退规则。

    这是给上层「一行接入」的工厂函数，避免调用方散落 ``if available`` 判断。
    """
    if prefer_bio:
        ok, _ = model_available(model_dir)
        if ok:
            return BioElementExtractor(model_dir=model_dir)
    from ..services.extraction import RuleElementExtractor

    return RuleElementExtractor()


def extractor_status(model_dir=None) -> dict:
    """抽取器可用状态（供设置面板 / 配置摘要展示）。"""
    ok, message = model_available(model_dir)
    return {
        "bio_available": ok,
        "message": message,
        "name": "bio" if ok else "rule",
    }


__all__ = [
    "DEFAULT_CONTEXT_WINDOW",
    "BioElementExtractor",
    "build_default_extractor",
    "extractor_status",
]
