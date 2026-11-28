"""会议纪要管家 — 评估指标工具（毕业设计「实验与评估」章节用）。

对应开题报告「研究方法 — 实验对比分析法」：对系统两类核心能力给出可复现的量化口径。

1. **转写质量**：词错误率 WER（需人工参考文本对照）；
2. **抽取质量**：决策要素（任务 / 负责人 / 截止时间）的精确率 P、召回率 R、F1；
3. **端到端时延**：从音频输入到纪要/决策输出的耗时基线。

本文件不联网即可运行；真实 WER / P-R-F1 请将系统输出与人工标注对照后传入。
"""
from __future__ import annotations

import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meeting_butler import (
    DEMO_SEGMENTS,
    DemoIntelligenceService,
    RuleElementExtractor,
)


# ---------------------------------------------------------------------------
# 1. 转写质量：词错误率
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """中文按字切分、英文/数字按词切分。"""
    tokens: list[str] = []
    for chunk in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", text or ""):
        if re.fullmatch(r"[A-Za-z0-9]+", chunk):
            tokens.append(chunk)
        else:
            tokens.extend(list(chunk))
    return tokens


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein 编辑距离。"""
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)]


def compute_wer(reference: str, hypothesis: str) -> float:
    """词错误率 WER = (S + D + I) / N；N 为参考词数，范围 [0, 1+]。"""
    ref, hyp = tokenize(reference), tokenize(hypothesis)
    n = len(ref)
    if n == 0:
        return 1.0 if hyp else 0.0
    return edit_distance(ref, hyp) / n


# ---------------------------------------------------------------------------
# 2. 抽取质量：精确率 / 召回率 / F1
# ---------------------------------------------------------------------------

def compute_prf(gold: set, pred: set) -> tuple[float, float, float]:
    """计算精确率、召回率与 F1（集合级匹配）。"""
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = len(gold & pred)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def evaluate_elements(gold_pairs: list[tuple[str, str, str]],
                      pred_pairs: list[tuple[str, str, str]]) -> dict[str, tuple[float, float, float]]:
    """按要素类型评估三要素抽取质量。

    入参为 ``(task, owner, deadline)`` 三元组列表；分别评估 TASK / PERSON / TIME。
    """
    result: dict[str, tuple[float, float, float]] = {}
    for idx, label in enumerate(("TASK", "PERSON", "TIME")):
        gold = {p[idx] for p in gold_pairs if p[idx]}
        pred = {p[idx] for p in pred_pairs if p[idx]}
        result[label] = compute_prf(gold, pred)
    return result


def extractor_pairs(segments) -> list[tuple[str, str, str]]:
    """用规则抽取器把片段转成三要素三元组（用于与人工标注对照）。"""
    decisions = RuleElementExtractor().extract(list(segments))
    return [(d.task, d.owner, d.deadline.isoformat() if d.deadline else "") for d in decisions]


# ---------------------------------------------------------------------------
# 3. 时延基线
# ---------------------------------------------------------------------------

def measure_pipeline_latency() -> float:
    """测量纪要生成（不含网络 ASR）的基线时延，单位秒。"""
    service = DemoIntelligenceService()
    start = time.perf_counter()
    service.analyze(DEMO_SEGMENTS)
    return time.perf_counter() - start


def measure_rule_extraction_latency() -> float:
    """测量规则抽取的基线时延，单位秒。"""
    extractor = RuleElementExtractor()
    start = time.perf_counter()
    extractor.extract(DEMO_SEGMENTS)
    return time.perf_counter() - start


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    latency = measure_pipeline_latency()
    print(f"纪要生成基线时延: {latency * 1000:.1f} ms")
    print(f"规则抽取基线时延: {measure_rule_extraction_latency() * 1000:.1f} ms")

    sample_ref = "王总同意方案采购部周五前确认"
    print(f"示例 WER（完全一致）: {compute_wer(sample_ref, sample_ref):.3f}")
    print(f"示例 WER（缺字）: {compute_wer(sample_ref, '王总同意方案采购部周五确认'):.3f}")

    gold = [("确认供应商主数据", "陈琳", "2026-10-02"), ("准备灰度发布预案", "赵强", "")]
    pred = extractor_pairs(DEMO_SEGMENTS)
    metrics = evaluate_elements(gold, pred)
    for label, (p, r, f1) in metrics.items():
        print(f"要素 {label}: P={p:.3f} R={r:.3f} F1={f1:.3f}")
