"""决策要素抽取对比实验 — 指标口径与语料构造的测试。

对应开题报告「三、研究内容 4．系统集成与对比测试」的实现验证。
本文件全部测试**不依赖 torch**：模型训练属可选依赖，指标与语料链路
必须在任何环境下都能验证。

覆盖三层：

1. **语料构造**：槽位词表留出（未登录条件的成立前提）、自定义词表生效、
   默认行为稳定；
2. **指标口径**：逐实例严格匹配的 TP/FP/FN 边界、TIME 日期口径、
   不可归一化金标的处置；
3. **端到端**：规则路径在两个条件下跑通、CLI 可执行。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pytest

from meeting_butler.annotation import (
    ELEMENT_ENTITY_TYPES,
    Span,
    TaggedSample,
    build_seed_corpus,
    build_tag_sequence,
    slot_pools,
    spans_to_elements,
)
from meeting_butler.services.rule_extractor import extract_deadline

from evaluation.extraction_comparison import ABSENT_MARKERS


def test_placeholder_import_is_wired():
    """确认 indicator 模块可被导入（本文件所有测试的前提）。"""
    from evaluation import extraction_comparison as module

    assert module.CONDITION_LABELS["rule"] == "规则抽取"
    assert module.CONDITION_LABELS["bio"] == "BIO 模型"


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

@dataclass
class _Payload:
    """抽取器产出的最小替身（只含打分逻辑会用到的字段）。"""

    task: str = ""
    owner: str = ""
    deadline: object = None
    source_start_time: str = ""


def _sample(text: str, spans: list[Span]) -> TaggedSample:
    return TaggedSample(text=text, tags=build_tag_sequence(text, spans), spans=list(spans))


def _regime(samples: list[TaggedSample]):
    from evaluation.extraction_comparison import Regime

    return Regime(
        key="unit", label="单元测试", description="",
        train=[], dev=[], test=samples,
    )


# 一条标准正样本：「陈琳负责整理采购清单，下周五前提交。」
_OWNER_SPAN = Span(0, 2, "PERSON")
_TASK_SPAN = Span(4, 10, "TASK")
_TIME_SPAN = Span(11, 15, "TIME")
_TEXT = "陈琳负责整理采购清单，下周五前提交。"
assert _TEXT[_OWNER_SPAN.start:_OWNER_SPAN.end] == "陈琳"
assert _TEXT[_TASK_SPAN.start:_TASK_SPAN.end] == "整理采购清单"
assert _TEXT[_TIME_SPAN.start:_TIME_SPAN.end] == "下周五前"


# ---------------------------------------------------------------------------
# 1. 语料与槽位词表
# ---------------------------------------------------------------------------

def test_slot_pools_returns_independent_copies():
    """访问器返回副本：调用方改动不得影响生成器。"""
    pools = slot_pools()
    original = list(pools["owners"])
    pools["owners"].append("测试人名甲")
    assert slot_pools()["owners"] == original


def test_split_slot_pools_is_disjoint_and_deterministic():
    from evaluation.extraction_comparison import split_slot_pools

    pools = slot_pools()
    train_a, holdout_a = split_slot_pools(pools, seed=2026)
    train_b, holdout_b = split_slot_pools(pools, seed=2026)

    assert train_a == train_b and holdout_a == holdout_b
    for key, values in pools.items():
        assert set(train_a[key]) & set(holdout_a[key]) == set()
        assert set(train_a[key]) | set(holdout_a[key]) == set(values)
        # 训练侧至少留 2 个：复合句模板要从池中换一个不同取值
        assert len(train_a[key]) >= 2
        assert len(holdout_a[key]) >= 1


def test_split_slot_pools_different_seed_gives_different_partition():
    from evaluation.extraction_comparison import split_slot_pools

    pools = slot_pools()
    _, holdout_a = split_slot_pools(pools, seed=1)
    _, holdout_b = split_slot_pools(pools, seed=2)
    assert holdout_a != holdout_b


def test_assert_disjoint_rejects_overlap():
    from evaluation.extraction_comparison import assert_disjoint

    with pytest.raises(AssertionError):
        assert_disjoint({"owners": ["陈琳", "王强"]}, {"owners": ["王强"]})


def test_build_seed_corpus_respects_custom_pools():
    """传入留出词表后，语料中的金标取值必须全部落在该词表内。"""
    pools = slot_pools()
    holdout = {
        "owners": pools["owners"][:3],
        "tasks": pools["tasks"][:3],
        "short_objects": pools["short_objects"][:3],
        "times": pools["times"][:3],
    }
    samples = build_seed_corpus(80, seed=7, **holdout)
    assert len(samples) == 80

    # TASK 的取值来自两个池：主任务池，以及「短宾语」句式专用的名词池
    allowed_by_entity = {
        "PERSON": set(holdout["owners"]),
        "TASK": set(holdout["tasks"]) | set(holdout["short_objects"]),
        "TIME": set(holdout["times"]),
    }
    for entity, allowed in allowed_by_entity.items():
        for sample in samples:
            value = spans_to_elements(sample.text, sample.spans).get(entity, "")
            if value:
                # PERSON 复合句会以「、」连接多个取值
                assert set(value.split("、")) <= allowed, f"{entity} 出现词表外的取值：{value}"


def test_build_seed_corpus_rejects_too_small_pool():
    """槽位词表小于 2 个取值时直接报错，而不是生成退化语料。"""
    with pytest.raises(ValueError, match="至少需要 2 个取值"):
        build_seed_corpus(20, seed=1, owners=["唯一人名"])


def test_default_generation_is_deterministic():
    """默认参数下两次合成结果一致（评测可复现的前提）。"""
    first = [s.to_json() for s in build_seed_corpus(60, seed=42)]
    second = [s.to_json() for s in build_seed_corpus(60, seed=42)]
    assert first == second


def test_build_regimes_oov_has_no_gold_value_leakage():
    """未登录条件的核心保证：测试集金标取值与训练集无交集。"""
    from evaluation.extraction_comparison import build_regimes

    regimes = build_regimes(count=150, test_size=60)
    by_key = {r.key: r for r in regimes}
    assert set(by_key) == {"in_domain", "oov"}

    oov = by_key["oov"]
    assert oov.test and oov.train
    for entity, leaked in oov.leaked_values.items():
        assert leaked == [], f"未登录条件出现取值泄露：{entity} -> {leaked}"


def test_build_regimes_test_sets_share_generation_params():
    """两个测试集按同一规模、同一随机种子生成，唯一变量是槽位是否见过。

    去重会剔除不同数量的「与训练逐字重复」样本，故断言的是**生成规模**
    这一不变式：保留条数 + 剔除条数 == 请求条数。
    """
    from evaluation.extraction_comparison import build_regimes

    test_size = 60
    regimes = build_regimes(count=200, test_size=test_size)
    for regime in regimes:
        assert len(regime.test) + regime.dropped_duplicates == test_size, regime.key
        assert regime.train and regime.dev


def test_build_regimes_drops_texts_seen_in_training():
    """与训练语料逐字重复的测试样本必须被剔除，否则「背下来」会被算作泛化。"""
    from evaluation.extraction_comparison import build_regimes

    regimes = build_regimes(count=200, test_size=80)
    for regime in regimes:
        train_texts = {s.text for s in regime.train}
        assert not any(s.text in train_texts for s in regime.test)
        assert regime.dropped_duplicates >= 0


# ---------------------------------------------------------------------------
# 2. 指标口径
# ---------------------------------------------------------------------------

def test_type_confusion_counting_boundaries():
    from evaluation.extraction_comparison import TypeConfusion

    conf = TypeConfusion()
    conf.observe("", "")            # 正确地什么都没抽 —— 不计任何项
    assert (conf.tp, conf.fp, conf.fn) == (0, 0, 0)

    conf.observe("整理采购清单", "整理采购清单")   # 命中
    assert (conf.tp, conf.fp, conf.fn) == (1, 0, 0)

    conf.observe("整理采购清单", "")               # 漏抽
    assert (conf.tp, conf.fp, conf.fn) == (1, 0, 1)

    conf.observe("", "整理采购清单")               # 误抽
    assert (conf.tp, conf.fp, conf.fn) == (1, 1, 1)

    conf.observe("整理采购清单", "清点库存台账")   # 抽错 —— 同时计 FP 与 FN
    assert (conf.tp, conf.fp, conf.fn) == (1, 2, 2)


def test_type_confusion_metrics_and_empty_denominator():
    from evaluation.extraction_comparison import TypeConfusion

    empty = TypeConfusion()
    assert (empty.precision, empty.recall, empty.f1) == (0.0, 0.0, 0.0)

    conf = TypeConfusion(tp=3, fp=1, fn=1)
    assert conf.precision == pytest.approx(0.75)
    assert conf.recall == pytest.approx(0.75)
    assert conf.f1 == pytest.approx(0.75)

    conf.to_dict()
    assert conf.to_dict()["tp"] == 3


@pytest.mark.parametrize("raw,expected", [
    ("陈琳", "陈琳"),
    ("  陈琳  ", "陈琳"),
    ("陈琳▍", "陈琳"),
    ("整理采购清单。", "整理采购清单"),
    ("未指定", ""),
    ("", ""),
    (None, ""),
])
def test_normalize_value(raw, expected):
    from evaluation.extraction_comparison import normalize_value

    assert normalize_value(raw) == expected


def test_absent_markers_all_normalize_to_empty():
    from evaluation.extraction_comparison import normalize_value

    for marker in ABSENT_MARKERS:
        assert normalize_value(marker) == ""


def test_to_segments_keys_are_unique_and_text_preserved():
    from evaluation.extraction_comparison import to_segments

    samples = [_sample(_TEXT, [_OWNER_SPAN, _TASK_SPAN, _TIME_SPAN]) for _ in range(5)]
    segments = to_segments(samples)
    keys = [seg.start_time for seg in segments]
    assert len(set(keys)) == len(keys)
    assert all(seg.text == _TEXT for seg in segments)
    assert all(seg.is_final for seg in segments)


def test_score_condition_perfect_prediction():
    from evaluation.extraction_comparison import score_condition

    regime = _regime([_sample(_TEXT, [_OWNER_SPAN, _TASK_SPAN, _TIME_SPAN])])
    payload = _Payload(
        task="整理采购清单", owner="陈琳",
        deadline=extract_deadline("下周五前"), source_start_time="T0000",
    )
    result = score_condition(
        regime=regime, condition="bio", predicted={"T0000": payload}, latency_s=0.01,
    )

    for entity in ELEMENT_ENTITY_TYPES:
        conf = result.per_type[entity]
        assert (conf.tp, conf.fp, conf.fn) == (1, 0, 0), entity
    assert result.micro.tp == 3
    assert result.micro.f1 == pytest.approx(1.0)
    assert (result.decision_tp, result.decision_fp, result.decision_fn) == (1, 0, 0)
    assert result.all_correct == 1 and result.all_total == 1
    assert result.all_correct_rate == pytest.approx(1.0)
    assert result.fill_rate == pytest.approx(1.0)
    assert result.time_coverage == pytest.approx(1.0)


def test_score_condition_penalises_wrong_owner_and_boundary():
    from evaluation.extraction_comparison import score_condition

    regime = _regime([_sample(_TEXT, [_OWNER_SPAN, _TASK_SPAN, _TIME_SPAN])])
    payload = _Payload(
        task="整理采购清单，下周五前提交",   # 边界吞并了后续成分
        owner="王强",                        # 责任人错
        deadline=extract_deadline("下周五前"),
        source_start_time="T0000",
    )
    result = score_condition(
        regime=regime, condition="rule", predicted={"T0000": payload}, latency_s=0.01,
    )

    assert (result.per_type["PERSON"].tp, result.per_type["PERSON"].fp,
            result.per_type["PERSON"].fn) == (0, 1, 1)
    assert (result.per_type["TASK"].tp, result.per_type["TASK"].fp,
            result.per_type["TASK"].fn) == (0, 1, 1)
    assert (result.per_type["TIME"].tp, result.per_type["TIME"].fp,
            result.per_type["TIME"].fn) == (1, 0, 0)
    assert result.all_correct == 0


def test_score_condition_missing_prediction_counts_as_recall_loss():
    from evaluation.extraction_comparison import score_condition

    regime = _regime([_sample(_TEXT, [_OWNER_SPAN, _TASK_SPAN, _TIME_SPAN])])
    result = score_condition(
        regime=regime, condition="rule", predicted={}, latency_s=0.0,
    )

    for entity in ELEMENT_ENTITY_TYPES:
        assert result.per_type[entity].fn == 1, entity
        assert result.per_type[entity].tp == 0
    assert result.decision_fn == 1
    assert result.produced == 0
    assert result.fill_rate == 0.0


def test_score_condition_excludes_unparseable_gold_time():
    """金标时间无法归一化时该实例的 TIME 不计入指标，只记覆盖率。"""
    from evaluation.extraction_comparison import score_condition

    text = "陈琳负责整理采购清单，尽快提交。"
    span_owner = Span(0, 2, "PERSON")
    span_task = Span(4, 10, "TASK")
    span_time = Span(11, 13, "TIME")
    assert text[span_time.start:span_time.end] == "尽快"
    assert extract_deadline("尽快") is None, "该时间说法应不可归一化，否则本测试前提不成立"

    regime = _regime([_sample(text, [span_owner, span_task, span_time])])
    payload = _Payload(
        task="整理采购清单", owner="陈琳", deadline=None, source_start_time="T0000",
    )
    result = score_condition(
        regime=regime, condition="rule", predicted={"T0000": payload}, latency_s=0.0,
    )

    assert result.time_total == 1
    assert result.time_comparable == 0
    assert result.time_coverage == 0.0
    conf = result.per_type["TIME"]
    assert (conf.tp, conf.fp, conf.fn) == (0, 0, 0)
    # 全中率也不统计这条（时间不可比）
    assert result.all_total == 0


def test_score_condition_negative_sample_is_not_counted_as_all_correct():
    """负样本（无任何要素且未产出决策）不应抬高全中率。"""
    from evaluation.extraction_comparison import score_condition

    text = "这个季度继续用原来的供应商。"
    regime = _regime([_sample(text, [])])
    result = score_condition(
        regime=regime, condition="rule", predicted={}, latency_s=0.0,
    )

    assert result.all_total == 0
    assert (result.decision_tp, result.decision_fp, result.decision_fn) == (0, 0, 0)
    for entity in ELEMENT_ENTITY_TYPES:
        conf = result.per_type[entity]
        assert (conf.tp, conf.fp, conf.fn) == (0, 0, 0)


def test_score_condition_positive_sample_missed_is_false_negative():
    """金标有待办但未产出决策：待办识别漏报，同时三要素全部漏抽。"""
    from evaluation.extraction_comparison import score_condition

    regime = _regime([_sample(_TEXT, [_OWNER_SPAN, _TASK_SPAN, _TIME_SPAN])])
    result = score_condition(
        regime=regime, condition="bio", predicted={}, latency_s=0.0,
    )
    assert (result.decision_tp, result.decision_fp, result.decision_fn) == (0, 0, 1)
    assert result.decision_recall == 0.0


def test_micro_average_equals_sum_of_per_type():
    from evaluation.extraction_comparison import score_condition

    samples = [_sample(_TEXT, [_OWNER_SPAN, _TASK_SPAN, _TIME_SPAN]) for _ in range(3)]
    regime = _regime(samples)
    predicted = {
        f"T{i:04d}": _Payload(
            task="整理采购清单", owner="陈琳",
            deadline=extract_deadline("下周五前"), source_start_time=f"T{i:04d}",
        )
        for i in range(3)
    }
    result = score_condition(regime=regime, condition="bio", predicted=predicted, latency_s=0.3)
    micro = result.micro
    assert micro.tp == sum(c.tp for c in result.per_type.values())
    assert micro.fp == sum(c.fp for c in result.per_type.values())
    assert micro.fn == sum(c.fn for c in result.per_type.values())
    assert result.latency_ms_per_segment == pytest.approx(300.0 / 3, rel=1e-6)
    assert result.to_dict()["regime"] == "unit"


# ---------------------------------------------------------------------------
# 3. 端到端（不依赖 torch）
# ---------------------------------------------------------------------------

def test_run_extractor_keys_by_start_time():
    from evaluation.extraction_comparison import run_extractor, to_segments

    class _Stub:
        def extract(self, segments):
            return [_Payload(task="t", source_start_time=seg.start_time) for seg in segments]

    segments = to_segments([_sample(_TEXT, [_TASK_SPAN]) for _ in range(3)])
    by_key, elapsed = run_extractor(_Stub(), segments)
    assert set(by_key) == {seg.start_time for seg in segments}
    assert elapsed >= 0.0


def test_rule_path_runs_on_both_regimes():
    """规则路径在两个条件下都能跑出决策（零模型依赖的链路验证）。"""
    from evaluation.extraction_comparison import (
        RuleElementExtractor,
        build_regimes,
        run_extractor,
        score_condition,
        to_segments,
    )

    regimes = build_regimes(count=150, test_size=60)
    for regime in regimes:
        segments = to_segments(regime.test)
        predicted, elapsed = run_extractor(RuleElementExtractor(), segments)
        assert predicted, f"{regime.key} 条件下规则路径未产出任何决策"
        result = score_condition(
            regime=regime, condition="rule", predicted=predicted, latency_s=elapsed,
        )
        # 规则路径的设计契约：TASK 恒为整句，故边界完全匹配为 0
        assert result.per_type["TASK"].tp == 0
        # 但「有没有待办」这件事它做得不差
        assert result.decision_recall > 0.0
        assert result.time_coverage == pytest.approx(1.0)


def test_rule_path_touches_no_production_state():
    """规则路径是确定性纯函数：同样输入两次结果一致。"""
    from meeting_butler.annotation import build_seed_corpus

    from evaluation.extraction_comparison import RuleElementExtractor, run_extractor, to_segments

    segments = to_segments(build_seed_corpus(40, seed=11))
    first, _ = run_extractor(RuleElementExtractor(), segments)
    second, _ = run_extractor(RuleElementExtractor(), segments)
    assert {k: v.to_dict() if hasattr(v, "to_dict") else v for k, v in first.items()} == \
           {k: v.to_dict() if hasattr(v, "to_dict") else v for k, v in second.items()}


def test_cli_rule_only_returns_zero(capsys):
    from evaluation.extraction_comparison import main

    assert main(["--rule-only", "--count", "120", "--test-size", "40"]) == 0
    out = capsys.readouterr().out
    assert "规则抽取" in out
    assert "未登录槽位" in out
