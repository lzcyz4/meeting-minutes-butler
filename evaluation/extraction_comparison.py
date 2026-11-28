"""会议纪要管家 — 决策要素抽取质量对比实验（毕业设计「实验与评估」章节用）。

对应开题报告「三、研究内容 4．系统集成与对比测试」：

    实测流式转写的时延与**决策要素抽取的精确率、召回率和 F1 值**。

以及「四、研究方法 1．实验对比分析法」对同一指标的复述。

对比的两条路径
--------------
==============  ==========================================================
``rule``        规则抽取（``services.rule_extractor``）：关键词触发 +
                正则边界 + 黑名单过滤。零模型依赖，是链路的兜底终点。
``bio``         字符级 BiLSTM-CRF 序列标注模型（``annotation`` 子包）+
                规则后处理，即部署形态（``BioElementExtractor``）。
==============  ==========================================================

两个测试条件（本实验的关键设计）
--------------------------------
种子语料由标注规范合成，**随机划分**会让测试集与训练集共享句子模板与
槽位取值，指标天然偏高、无法回答「换一批新人名、新任务还准不准」。
故设置两个条件：

1. **同分布**：训练与测试取自同一槽位词表，随机留出。反映「同一种会议
   风格内的抽取能力」，是该语料下的性能上界。
2. **未登录槽位**（held-out vocabulary）：把四个槽位词表各切一半，
   训练语料只用人名 / 任务名 / 时间说法的前半，测试语料只用后半，
   **句子模板与动词表保持一致**——这正是真实会议的情形（人是新人、
   事是新事，说法还是那套说法）。两个测试集条数相同、生成参数相同，
   唯一变量是槽位是否见过。

指标口径
--------
**逐实例严格匹配**，与 ``annotation.train.evaluate_spans`` 的实体级严格
口径同构：某片段的某类要素，金标与预测的归一化取值完全相等才计 TP；
预测非空而金标为空、或二者不等，计 FP；金标非空而缺失或不等，计 FN。

分类型归一化方式：

* ``TASK`` / ``PERSON``：表面文本比较（即要求**边界正确**）。
* ``TIME``：**归一化日期**比较。规则路径的输出契约就是日期
  （``extract_elements`` 的 TIME 为 ISO 日期），没有表面形式，
  日期口径是两条路径唯一可比的形态。
  金标时间若无法归一化（如「本周内」），该实例的 TIME 不计入 P/R/F1，
  而是单独统计**可归一化覆盖率**，避免把「金标不可比」算作预测错误。

另附三项辅助指标：**待办句识别**（有没有待办，句子级 P/R/F1）、
**三要素全中率**（在「含金标要素且时间可比」的片段上，三类要素同时正确的
比例）与**填出率**（产出决策的三要素填充比例，与 ``evaluation.benchmark``
的口径一致），以及**逐片段时延**。

已知的设计差异（不是缺陷，但影响读数）
--------------------------------------
``rule_extractor.extract_task`` 的契约是「把整句作为任务描述」，**不做
要素边界切分**；因此 TASK 的表面完全匹配口径下规则路径必然为 0。
这正是报告把 BIO 模型作为核心的原因——规则能判断「有没有待办」，
但给不出「任务的边界在哪」。表里两个数字要一起读。

用法::

    # 完整实验（需要 torch 训练模型；约 2–3 分钟）
    python evaluation/extraction_comparison.py

    # 只用已训练模型、不重训（跳过 regime 内训练）
    python evaluation/extraction_comparison.py --reuse-model

    # 仅跑规则基线（无 torch 环境也能跑，验证语料与指标链路）
    python evaluation/extraction_comparison.py --rule-only

    # 落盘 JSON 供论文引用
    python evaluation/extraction_comparison.py --json evaluation/last_comparison.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meeting_butler import RuleElementExtractor, SegmentPayload
from meeting_butler.annotation import (
    ELEMENT_ENTITY_TYPES,
    TaggedSample,
    build_seed_corpus,
    corpus_statistics,
    slot_pools,
    spans_to_elements,
    split_corpus,
)
from meeting_butler.services.rule_extractor import extract_deadline

#: 要素取值中表示「未抽出」的占位（规则与 BIO 两条路径共用的约定）
ABSENT_MARKERS = {"未指定", "无", "暂无", "-", "—", "/"}

#: 槽位词表的留出比例（留出侧只进测试语料）
HOLDOUT_RATIO = {
    "owners": 0.25,
    "tasks": 0.25,
    "short_objects": 0.25,
    "times": 0.30,
}

#: 两条路径在实验表里的展示名
CONDITION_LABELS = {"rule": "规则抽取", "bio": "BIO 模型"}


# ---------------------------------------------------------------------------
# 语料与测试集构造
# ---------------------------------------------------------------------------

def split_slot_pools(
    pools: dict[str, list[str]],
    *,
    seed: int = 2026,
    ratios: dict[str, float] | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """把槽位词表切成互不相交的「训练侧 / 留出侧」。

    训练侧至少保留 2 个取值——复合句模板需要从池中换一个不同的取值，
    池长小于 2 时生成器会直接报错（见 ``build_seed_corpus`` 的入参校验）。
    """
    ratios = ratios or HOLDOUT_RATIO
    rng = random.Random(seed)
    train_pools: dict[str, list[str]] = {}
    holdout_pools: dict[str, list[str]] = {}
    for key, values in pools.items():
        shuffled = list(values)
        rng.shuffle(shuffled)
        n_holdout = int(round(len(shuffled) * ratios.get(key, 0.25)))
        n_holdout = max(1, min(n_holdout, len(shuffled) - 2))
        holdout_pools[key] = sorted(shuffled[:n_holdout])
        train_pools[key] = sorted(shuffled[n_holdout:])
    return train_pools, holdout_pools


def assert_disjoint(train_pools: dict[str, list[str]], holdout_pools: dict[str, list[str]]) -> None:
    """校验两池确实不交——这是「未登录槽位」条件成立的前提。"""
    for key in train_pools:
        overlap = set(train_pools[key]) & set(holdout_pools[key])
        if overlap:
            raise AssertionError(f"槽位词表 {key} 的训练侧与留出侧存在交集：{sorted(overlap)}")


@dataclass
class Regime:
    """一个测试条件：训练/验证语料 + 独立的测试语料。"""

    key: str
    label: str
    description: str
    train: list[TaggedSample]
    dev: list[TaggedSample]
    test: list[TaggedSample]
    #: 测试语料中被剔除的、与训练语料逐字重复的样本数
    dropped_duplicates: int = 0
    #: 测试集金标要素取值与训练集金标取值的交集（未登录条件应为空）
    leaked_values: dict[str, list[str]] = field(default_factory=dict)


def _gold_values(samples: list[TaggedSample], entity: str) -> set[str]:
    """收集一批样本中某类要素的金标取值。"""
    values: set[str] = set()
    for sample in samples:
        value = spans_to_elements(sample.text, sample.spans).get(entity, "")
        if value:
            values.add(value)
    return values


def _drop_duplicate_texts(
    test: list[TaggedSample],
    train: list[TaggedSample],
) -> tuple[list[TaggedSample], int]:
    """剔除与训练语料逐字相同的测试样本，避免「背下来」被算作泛化。"""
    seen = {s.text for s in train}
    kept = [s for s in test if s.text not in seen]
    return kept, len(test) - len(kept)


def build_regimes(
    *,
    count: int = 400,
    test_size: int = 120,
    seed: int = 42,
    pool_seed: int = 2026,
    test_seed: int = 2026,
) -> list[Regime]:
    """构造「同分布」与「未登录槽位」两个测试条件。

    两个条件的测试集**条数相同、生成种子相同、模板与动词表相同**，
    唯一变量是槽位词表是否与训练侧共享。
    """
    pools = slot_pools()
    train_pools, holdout_pools = split_slot_pools(pools, seed=pool_seed)
    assert_disjoint(train_pools, holdout_pools)

    regimes: list[Regime] = []

    # --- 条件一：同分布 ---
    corpus = build_seed_corpus(count, seed=seed)
    train, dev, _ = split_corpus(corpus, dev_ratio=0.15, test_ratio=0.0, seed=seed)
    test_raw = build_seed_corpus(test_size, seed=test_seed)
    test, dropped = _drop_duplicate_texts(test_raw, train)
    regimes.append(Regime(
        key="in_domain",
        label="同分布（随机留出）",
        description="训练与测试取自同一槽位词表，句子模板与取值均可共享。",
        train=train, dev=dev, test=test, dropped_duplicates=dropped,
    ))

    # --- 条件二：未登录槽位 ---
    corpus_oov = build_seed_corpus(count, seed=seed, **train_pools)
    train_oov, dev_oov, _ = split_corpus(corpus_oov, dev_ratio=0.15, test_ratio=0.0, seed=seed)
    test_raw_oov = build_seed_corpus(test_size, seed=test_seed, **holdout_pools)
    test_oov, dropped_oov = _drop_duplicate_texts(test_raw_oov, train_oov)
    leaked = {
        entity: sorted(_gold_values(test_oov, entity) & _gold_values(train_oov, entity))
        for entity in ELEMENT_ENTITY_TYPES
    }
    regimes.append(Regime(
        key="oov",
        label="未登录槽位（词表留出）",
        description="测试语料的人名 / 任务名 / 时间说法在训练语料中从未出现，模板与动词表不变。",
        train=train_oov, dev=dev_oov, test=test_oov,
        dropped_duplicates=dropped_oov, leaked_values=leaked,
    ))
    return regimes


# ---------------------------------------------------------------------------
# 预测与打分
# ---------------------------------------------------------------------------

@dataclass
class TypeConfusion:
    """单类要素的逐实例混淆统计。"""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def observe(self, gold: str, pred: str) -> None:
        """登记一次逐实例严格匹配。

        金标与预测都为空表示「正确地没抽出来」，不计任何项；二者非空且不等
        时同时计 FP 与 FN——这正是严格口径的代价，也是它不会虚高的原因。
        """
        if gold == pred:
            if gold:
                self.tp += 1
            return
        if pred:
            self.fp += 1
        if gold:
            self.fn += 1

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
        }


@dataclass
class ConditionResult:
    """一个「条件 × 路径」的完整评测结果。"""

    regime_key: str
    regime_label: str
    condition: str
    condition_label: str
    per_type: dict[str, TypeConfusion] = field(default_factory=dict)
    #: 待办句识别（句子级二分类）
    decision_tp: int = 0
    decision_fp: int = 0
    decision_fn: int = 0
    #: 三要素全中：仅统计「含至少一个金标要素且 TIME 可观测」的实例
    all_correct: int = 0
    all_total: int = 0
    #: 填出率
    filled_slots: int = 0
    counted_slots: int = 0
    #: TIME 口径的可比覆盖率
    time_comparable: int = 0
    time_total: int = 0
    #: 时延与规模
    latency_ms_per_segment: float = 0.0
    produced: int = 0
    instances: int = 0
    model_note: str = ""

    @property
    def micro(self) -> TypeConfusion:
        total = TypeConfusion()
        for conf in self.per_type.values():
            total.tp += conf.tp
            total.fp += conf.fp
            total.fn += conf.fn
        return total

    @property
    def decision_f1(self) -> float:
        p = self.decision_tp / (self.decision_tp + self.decision_fp) if (self.decision_tp + self.decision_fp) else 0.0
        r = self.decision_tp / (self.decision_tp + self.decision_fn) if (self.decision_tp + self.decision_fn) else 0.0
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def decision_precision(self) -> float:
        denom = self.decision_tp + self.decision_fp
        return self.decision_tp / denom if denom else 0.0

    @property
    def decision_recall(self) -> float:
        denom = self.decision_tp + self.decision_fn
        return self.decision_tp / denom if denom else 0.0

    @property
    def all_correct_rate(self) -> float:
        return self.all_correct / self.all_total if self.all_total else 0.0

    @property
    def fill_rate(self) -> float:
        return self.filled_slots / self.counted_slots if self.counted_slots else 0.0

    @property
    def time_coverage(self) -> float:
        return self.time_comparable / self.time_total if self.time_total else 0.0

    def to_dict(self) -> dict:
        return {
            "regime": self.regime_key,
            "regime_label": self.regime_label,
            "condition": self.condition,
            "condition_label": self.condition_label,
            "instances": self.instances,
            "produced": self.produced,
            "per_type": {k: v.to_dict() for k, v in self.per_type.items()},
            "micro": self.micro.to_dict(),
            "decision": {
                "precision": round(self.decision_precision, 4),
                "recall": round(self.decision_recall, 4),
                "f1": round(self.decision_f1, 4),
                "tp": self.decision_tp, "fp": self.decision_fp, "fn": self.decision_fn,
            },
            "all_correct_rate": round(self.all_correct_rate, 4),
            "all_total": self.all_total,
            "fill_rate": round(self.fill_rate, 4),
            "time_coverage": round(self.time_coverage, 4),
            "latency_ms_per_segment": round(self.latency_ms_per_segment, 4),
            "model_note": self.model_note,
        }


def normalize_value(value: str | None) -> str:
    """规整要素取值：去空白、去掉「未指定」等占位、去掉尾部标点与光标符。"""
    text = str(value or "").strip().rstrip("▍").strip()
    text = text.strip("。！？；;，,、 ")
    return "" if text in ABSENT_MARKERS else text


def normalize_person(value: str | None) -> str:
    """负责人归一化：占位词视为未抽出。"""
    return normalize_value(value)


def normalize_task(value: str | None) -> str:
    """任务归一化：比较表面文本（要求边界正确）。"""
    return normalize_value(value)


def to_segments(samples: list[TaggedSample]) -> list[SegmentPayload]:
    """把标注样本转成转写片段。

    ``start_time`` 刻意做成**唯一键**（``T0001`` 形式），因为最后要按它把
    抽取器产出的决策逐条对回原样本；时间戳格式在本实验中不参与任何逻辑。
    """
    segments: list[SegmentPayload] = []
    for index, sample in enumerate(samples):
        key = f"T{index:04d}"
        segments.append(SegmentPayload(
            start_time=key, end_time=key, text=sample.text,
            summary="实验语料片段。", speaker="SPK-0",
        ))
    return segments


def run_extractor(extractor, segments: list[SegmentPayload]) -> tuple[dict[str, object], float]:
    """调用抽取器并返回 ``{片段键: 决策}`` 与总耗时（秒）。"""
    started = time.perf_counter()
    decisions = extractor.extract(segments)
    elapsed = time.perf_counter() - started
    by_key: dict[str, object] = {}
    for decision in decisions:
        key = getattr(decision, "source_start_time", "") or ""
        if key:
            by_key[key] = decision
    return by_key, elapsed


def score_condition(
    *,
    regime: Regime,
    condition: str,
    predicted: dict[str, object],
    latency_s: float,
    model_note: str = "",
) -> ConditionResult:
    """把某一条件的抽取结果与金标逐实例比对，产出完整指标。"""
    result = ConditionResult(
        regime_key=regime.key,
        regime_label=regime.label,
        condition=condition,
        condition_label=CONDITION_LABELS.get(condition, condition),
        per_type={etype: TypeConfusion() for etype in ELEMENT_ENTITY_TYPES},
        instances=len(regime.test),
        produced=len(predicted),
        latency_ms_per_segment=(latency_s / len(regime.test) * 1000.0) if regime.test else 0.0,
        model_note=model_note,
    )

    for index, sample in enumerate(regime.test):
        key = f"T{index:04d}"
        gold_raw = spans_to_elements(sample.text, sample.spans)
        payload = predicted.get(key)

        gold_task = normalize_task(gold_raw.get("TASK", ""))
        gold_person = normalize_person(gold_raw.get("PERSON", ""))
        gold_time_surface = normalize_value(gold_raw.get("TIME", ""))

        pred_task = pred_person = ""
        pred_time_date = ""
        if payload is not None:
            pred_task = normalize_task(getattr(payload, "task", ""))
            pred_person = normalize_person(getattr(payload, "owner", ""))
            deadline = getattr(payload, "deadline", None)
            if deadline is not None:
                pred_time_date = deadline.isoformat() if hasattr(deadline, "isoformat") else str(deadline)
            # 填出率：按抽取器自身产出的三要素非空计
            result.filled_slots += sum(
                1 for value in (getattr(payload, "task", ""), getattr(payload, "owner", ""), deadline)
                if value
            )
            result.counted_slots += 3

        # --- 待办句识别（金标以「是否含 TASK 跨度」为准）---
        gold_is_task = bool(gold_task)
        pred_is_task = payload is not None
        if gold_is_task and pred_is_task:
            result.decision_tp += 1
        elif pred_is_task:
            result.decision_fp += 1
        elif gold_is_task:
            result.decision_fn += 1

        # --- 三要素逐实例严格匹配 ---
        result.per_type["TASK"].observe(gold_task, pred_task)
        result.per_type["PERSON"].observe(gold_person, pred_person)

        # TIME 走日期口径；金标存在但无法归一化时该实例不计入，只记覆盖率
        result.time_total += 1
        time_observable = True
        gold_time_date = ""
        if gold_time_surface:
            parsed = extract_deadline(gold_time_surface)
            if parsed is None:
                time_observable = False
            else:
                gold_time_date = parsed.isoformat()
        if time_observable:
            result.time_comparable += 1
            result.per_type["TIME"].observe(gold_time_date, pred_time_date)
            # 全中率只在**至少含一个金标要素**的片段上统计：负样本（纯议论 /
            # 无关句）三要素本就都为空，「正确地什么都没抽」会让全中率虚高。
            if gold_task or gold_person or gold_time_surface:
                result.all_total += 1
                if gold_task == pred_task and gold_person == pred_person and gold_time_date == pred_time_date:
                    result.all_correct += 1

    return result


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def _prf(conf: TypeConfusion) -> str:
    return f"{conf.precision:.3f}/{conf.recall:.3f}/{conf.f1:.3f}"


def print_header(title: str) -> None:
    print()
    print("=" * 96)
    print(title)
    print("=" * 96)


def print_regime_table(regime: Regime, results: list[ConditionResult]) -> None:
    print_header(f"【{regime.label}】{regime.description}")
    print(f"  训练 {len(regime.train)} 条｜验证 {len(regime.dev)} 条｜"
          f"测试 {len(regime.test)} 条（剔除与训练逐字重复 {regime.dropped_duplicates} 条）")
    if regime.key == "oov":
        for entity, values in regime.leaked_values.items():
            flag = "✓ 无交集" if not values else f"✗ 泄露 {len(values)} 个：{values[:5]}"
            print(f"  金标 {entity:<7} 与训练集取值：{flag}")
    print()
    print(f"  {'路径':<10} {'TASK P/R/F1':<22} {'PERSON P/R/F1':<22} {'TIME P/R/F1':<22} "
          f"{'微平均F1':>8} {'待办F1':>8} {'全中率':>7} {'时延ms/片':>10}")
    print("  " + "-" * 92)
    for row in results:
        micro = row.micro
        print(
            f"  {row.condition_label:<10} "
            f"{_prf(row.per_type['TASK']):<22} "
            f"{_prf(row.per_type['PERSON']):<22} "
            f"{_prf(row.per_type['TIME']):<22} "
            f"{micro.f1:>8.3f} {row.decision_f1:>8.3f} "
            f"{row.all_correct_rate * 100:>6.1f}% {row.latency_ms_per_segment:>10.2f}"
        )
    for row in results:
        micro = row.micro
        print(
            f"    └ {row.condition_label}：产出决策 {row.produced} 条｜"
            f"微平均 tp={micro.tp} fp={micro.fp} fn={micro.fn}｜"
            f"填出率 {row.fill_rate * 100:.1f}%｜"
            f"TIME 可比覆盖 {row.time_coverage * 100:.1f}%（{row.time_comparable}/{row.time_total}）"
        )
        if row.model_note:
            print(f"      {row.model_note}")


def print_conclusion(results: list[ConditionResult]) -> None:
    print_header("结论要点（可直接用于论文「实验与评估」章节）")
    by_key = {(r.regime_key, r.condition): r for r in results}

    for regime_key, regime_label in (("in_domain", "同分布"), ("oov", "未登录槽位")):
        rule = by_key.get((regime_key, "rule"))
        bio = by_key.get((regime_key, "bio"))
        if not (rule and bio):
            continue
        print(f"\n  [{regime_label}]")
        print(f"    · 待办句识别 F1：规则 {rule.decision_f1:.3f} → BIO {bio.decision_f1:.3f}"
              f"（召回 {rule.decision_recall:.3f} → {bio.decision_recall:.3f}）")
        print(f"    · 三要素微平均 F1：规则 {rule.micro.f1:.3f} → BIO {bio.micro.f1:.3f}")
        print(f"    · 三要素全中率：规则 {rule.all_correct_rate * 100:.1f}% → BIO {bio.all_correct_rate * 100:.1f}%")

    print("\n  读表须知（三点，均为设计差异或边界，不是实现缺陷）：")
    print("    1. 规则路径的 TASK 契约是「整句即任务描述」，不做要素边界切分，"
          "故 TASK 表面完全匹配恒为 0；")
    print("       它真正的能力体现在「待办句识别」一列——能判断有没有待办，但给不出边界在哪。")
    print("    2. TIME 采用归一化日期口径：规则路径的输出本就是日期（无表面形式），"
          "日期是两条路径唯一可比形态。")
    print("       金标时间无法归一化的实例不计入 TIME 指标，单列在「可比覆盖」中。")
    print("    3. 语料由标注规范合成，两个条件都是该语料下的读数；"
          "真实会议语料的领域适配需替换数据后重跑本脚本。")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_bio_extractor(regime: Regime, *, epochs: int, reuse_model: bool):
    """为一个条件训练（或复用）BIO 模型并包装成抽取器。

    返回 ``(extractor, 说明文本)``。
    """
    from meeting_butler.annotation import (
        BioElementExtractor,
        TrainConfig,
        load_tagger,
        model_available,
        train_model,
    )

    if reuse_model:
        ok, _ = model_available()
        if ok:
            tagger = load_tagger()
            if tagger is not None:
                return BioElementExtractor(tagger=tagger), "复用 data/ 下已训练模型（未按本条件重训）"

    tagger, summary = train_model(
        regime.train, regime.dev,
        config=TrainConfig(epochs=epochs),
        verbose=False,
    )
    note = (f"本条件下训练：{len(regime.train)} 条 × {epochs} epochs，"
            f"最优 dev F1={summary['best_dev_f1']:.4f}（epoch {summary['best_epoch']}）")
    return BioElementExtractor(tagger=tagger), note


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="决策要素抽取质量对比实验（规则 vs BIO）")
    parser.add_argument("--count", type=int, default=400, help="每个条件下的训练语料条数")
    parser.add_argument("--test-size", type=int, default=120, help="每个测试集的条数")
    parser.add_argument("--seed", type=int, default=42, help="训练语料与划分的随机种子")
    parser.add_argument("--pool-seed", type=int, default=2026, help="槽位词表切分的随机种子")
    parser.add_argument("--test-seed", type=int, default=2026, help="测试语料的随机种子")
    parser.add_argument("--epochs", type=int, default=30, help="BIO 模型训练轮数")
    parser.add_argument("--rule-only", action="store_true", help="只跑规则路径（无需 torch）")
    parser.add_argument("--reuse-model", action="store_true", help="复用已训练模型，不按条件重训")
    parser.add_argument("--json", type=str, default=None, help="把完整结果写入指定 JSON 文件")
    args = parser.parse_args(argv)

    torch_ok = False
    if not args.rule_only:
        from meeting_butler.annotation import torch_available
        torch_ok = torch_available()
        if not torch_ok:
            print("[警告] 未检测到 torch，BIO 条件将跳过，仅输出规则基线。")
            print("       安装：pip install torch --index-url https://download.pytorch.org/whl/cpu")

    regimes = build_regimes(
        count=args.count, test_size=args.test_size,
        seed=args.seed, pool_seed=args.pool_seed, test_seed=args.test_seed,
    )

    print_header("决策要素抽取质量对比实验（开题报告 研究内容 4 / 研究方法 1）")
    print("  对比路径：规则抽取（关键词 + 正则 + 黑名单） vs BIO 序列标注模型（字符级 BiLSTM-CRF）")
    print("  指标口径：逐实例严格匹配的精确率 / 召回率 / F1；TIME 走归一化日期口径")
    stats = corpus_statistics(regimes[0].train)
    print(f"  训练语料：{stats['samples']} 条 / {stats['chars']} 字 / 实体 {stats['entity_total']} 个")
    print(f"  实体分布：{stats['entities']}")

    results: list[ConditionResult] = []
    for regime in regimes:
        segments = to_segments(regime.test)
        rows: list[ConditionResult] = []

        # --- 规则路径（零训练，两个条件共用同一实现）---
        predicted, elapsed = run_extractor(RuleElementExtractor(), segments)
        rows.append(score_condition(
            regime=regime, condition="rule", predicted=predicted, latency_s=elapsed,
            model_note="零模型依赖、确定性输出。",
        ))

        # --- BIO 路径 ---
        if torch_ok:
            extractor, note = build_bio_extractor(
                regime, epochs=args.epochs, reuse_model=args.reuse_model,
            )
            predicted_bio, elapsed_bio = run_extractor(extractor, segments)
            rows.append(score_condition(
                regime=regime, condition="bio", predicted=predicted_bio, latency_s=elapsed_bio,
                model_note=note + "；含规则后处理（日期归一化 + 缺失项兜底）。",
            ))

        print_regime_table(regime, rows)
        results.extend(rows)

    print_conclusion(results)

    if args.json:
        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": {
                "count": args.count, "test_size": args.test_size, "seed": args.seed,
                "pool_seed": args.pool_seed, "test_seed": args.test_seed,
                "epochs": args.epochs, "rule_only": args.rule_only,
                "reuse_model": args.reuse_model,
            },
            "holdout_ratio": HOLDOUT_RATIO,
            "regimes": [
                {
                    "key": r.key, "label": r.label, "description": r.description,
                    "train": len(r.train), "dev": len(r.dev), "test": len(r.test),
                    "dropped_duplicates": r.dropped_duplicates,
                    "leaked_values": r.leaked_values,
                }
                for r in regimes
            ],
            "results": [row.to_dict() for row in results],
        }
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[产物] 结果已写入 {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
