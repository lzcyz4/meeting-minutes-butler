"""决议相似匹配 — 向量检索（TF-IDF 空间模型）与金标对照实验的测试。

对应开题报告「三、研究内容 4．系统集成与对比测试」与「三、研究内容 3．跨会议追踪」。
本文件全部测试**不依赖 torch**（任务核心走 ``core_mode="rule"`` 或纯函数），
也不写任何文件，因此在离线与干净环境下均可运行。

覆盖四层：

1. **向量检索原语**：TF-IDF 权重、IDF 对通用词的抑制、L2 归一化与余弦边界；
2. **接口契约**：默认口径、阈值、未知口径报错、语义嵌入接缝（``embedding_fn``）；
3. **检索行为**：内存库上 vector 与 jaccard 两条口径均可召回同一任务、排除无关任务；
4. **金标集可复现性与性能下限**：落盘金标可被确定性重建，且指标不低于回归下限。
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from meeting_butler.domain import Base, Decision, Meeting
from meeting_butler.tracking import (
    DEFAULT_SIMILARITY_METHOD,
    DEFAULT_THRESHOLDS,
    VectorIndex,
    cosine_similarity,
    find_similar_decisions,
    vector_similarity,
)

from evaluation.similarity_comparison import (
    GOLD_PATH,
    build_gold,
    load_gold,
    prf_at,
    score_pairs,
)


# ---------------------------------------------------------------------------
# 夹具：内存库（绝不触碰真实 data/meeting_butler.db）
# ---------------------------------------------------------------------------

@pytest.fixture()
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _meeting_with_decision(db, title: str, content: str) -> Meeting:
    meeting = Meeting(title=title)
    db.add(meeting)
    db.commit()
    db.add(Decision(meeting_id=meeting.id, content=content, source_text=f"会上提到{content}"))
    db.commit()
    return meeting


# ---------------------------------------------------------------------------
# 一、向量检索原语
# ---------------------------------------------------------------------------

def test_vector_index_identical_text_scores_one():
    index = VectorIndex.build({"a": "确认供应商主数据清洗方案"})
    assert index.similarities("确认供应商主数据清洗方案")["a"] == pytest.approx(1.0)


def test_vector_index_unrelated_text_scores_zero():
    """无共现特征时查询向量为空 → 不参与打分，调用方按 0 处理。"""
    index = VectorIndex.build({"a": "确认供应商主数据清洗方案"})
    assert index.similarities("市场推广预算审批").get("a", 0.0) == pytest.approx(0.0)


def test_vector_index_handles_empty_and_unseen_input():
    index = VectorIndex.build({"a": "对接供应商", "b": ""})
    assert index.similarities("") == {}
    assert index.similarities("   ") == {}
    # 查询里全是索引中未出现的字 → 无任何可匹配特征，得分为 0 而不是崩溃
    assert index.similarities("量子纠缠退相干").get("a", 0.0) == pytest.approx(0.0)


def test_idf_weights_rare_feature_above_common_feature():
    """IDF 应让「出现在多数文档里」的通用词权重低于稀有词。"""
    index = VectorIndex.build({
        "1": "工作事项对接",
        "2": "工作事项核对",
        "3": "工作事项整理",
        "4": "供应商主数据清洗",
    })
    # 特征为「连续汉字整串 + 二字组」，故断言落在二字组上
    assert index.idf["工作"] < index.idf["供应"]


def test_vector_similarity_is_bounded_and_symmetric():
    a, b = "完成季度对账", "完成季度核对账目"
    corpus = [a, b, "对接供应商", "员工培训计划制定"]
    forward = vector_similarity(a, b, corpus=corpus)
    backward = vector_similarity(b, a, corpus=corpus)
    assert 0.0 <= forward <= 1.0
    assert forward == pytest.approx(backward)
    assert vector_similarity(a, a, corpus=corpus) == pytest.approx(1.0)


def test_cosine_similarity_basics():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 0.0])


# ---------------------------------------------------------------------------
# 二、接口契约
# ---------------------------------------------------------------------------

def test_default_method_is_vector_and_thresholds_are_sane():
    assert DEFAULT_SIMILARITY_METHOD == "vector"
    assert set(DEFAULT_THRESHOLDS) == {"jaccard", "vector"}
    for value in DEFAULT_THRESHOLDS.values():
        assert 0.0 < value < 1.0


def test_find_similar_decisions_rejects_unknown_method(db):
    _meeting_with_decision(db, "第一次会议", "确认供应商主数据清洗方案")
    with pytest.raises(ValueError):
        find_similar_decisions(db, "确认供应商主数据清洗方案", method="bm25")


def test_find_similar_decisions_reports_method(db):
    _meeting_with_decision(db, "第一次会议", "确认供应商主数据清洗方案")
    hits = find_similar_decisions(db, "确认供应商主数据清洗方案", method="jaccard")
    assert hits and all(hit["method"] == "jaccard" for hit in hits)


def test_embedding_backend_seam_is_used(db):
    """传入 embedding_fn 时应改走语义余弦：只有同族文本被召回。"""
    _meeting_with_decision(db, "第一次会议", "确认供应商主数据清洗方案")
    _meeting_with_decision(db, "第二次会议", "市场推广预算审批")

    def fake_embedding(text: str) -> list[float]:
        return [1.0, 0.0] if "供应商" in (text or "") else [0.0, 1.0]

    hits = find_similar_decisions(
        db, "确认供应商主数据清洗方案",
        method="vector", threshold=0.5, embedding_fn=fake_embedding,
    )
    assert len(hits) == 1
    assert hits[0]["similarity"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 三、检索行为（内存库）
# ---------------------------------------------------------------------------

def test_vector_and_jaccard_both_recall_same_task_and_reject_unrelated(db):
    _meeting_with_decision(db, "上周例会", "确认供应商主数据清洗方案")
    _meeting_with_decision(db, "无关会议", "市场推广预算审批")
    query = "确认供应商主数据清洗方案"

    for method in ("vector", "jaccard"):
        hits = find_similar_decisions(db, query, method=method, limit=5)
        contents = [hit["content"] for hit in hits]
        assert "确认供应商主数据清洗方案" in contents, method
        assert "市场推广预算审批" not in contents, method
        assert hits == sorted(hits, key=lambda row: row["similarity"], reverse=True), method


def test_vector_method_respects_explicit_threshold(db):
    _meeting_with_decision(db, "上周例会", "确认供应商主数据清洗方案")
    strict = find_similar_decisions(
        db, "确认供应商主数据清洗方案", method="vector", threshold=1.01
    )
    assert strict == []


# ---------------------------------------------------------------------------
# 四、金标集可复现性与性能下限
# ---------------------------------------------------------------------------

def test_gold_set_is_persisted_with_expected_shape():
    assert GOLD_PATH.exists(), "金标集必须落盘，否则论文里的指标不可复现"
    gold = load_gold()
    stats = gold["statistics"]
    assert stats["total"] == 150
    assert stats["positives"] == 75 and stats["negatives"] == 75
    assert set(stats["by_kind"]) == {
        "same_task_diff_elements", "paraphrase", "hard_negative", "unrelated_negative",
    }


def test_gold_set_is_deterministically_reproducible():
    gold = load_gold()
    rebuilt = build_gold()
    assert rebuilt["seed"] == gold["seed"]
    assert rebuilt["statistics"] == gold["statistics"]
    assert rebuilt["pairs"] == gold["pairs"], "同一版本与种子必须重建出完全相同的金标"


def test_similarity_metrics_stay_above_regression_floor():
    """回归下限：规则口径（不依赖 torch）下，向量检索必须优于词袋且 F1 达标。"""
    pairs = load_gold()["pairs"]
    labels = [pair["label"] for pair in pairs]

    vector_scores = score_pairs(pairs, target="core", method="vector", core_mode="rule")
    jaccard_scores = score_pairs(pairs, target="core", method="jaccard", core_mode="rule")
    vector_f1 = prf_at(vector_scores, labels, DEFAULT_THRESHOLDS["vector"])["f1"]
    jaccard_f1 = prf_at(jaccard_scores, labels, DEFAULT_THRESHOLDS["jaccard"])["f1"]

    assert vector_f1 >= 0.68, f"向量检索 F1 跌破回归下限：{vector_f1}"
    assert vector_f1 > jaccard_f1, f"向量检索应优于词袋：{vector_f1} vs {jaccard_f1}"


def test_whole_sentence_baseline_is_worse_than_task_core_when_model_available():
    """模型可用时，「比较对象改为任务核心」应带来提升（这是该设计取舍的依据）。

    口径说明：该结论**只在 BIO 模型抽取任务核心时成立**。若只有规则兜底
    （``core_mode="rule"``），金标集上核心口径（F1≈0.649）反而低于整句口径
    （F1≈0.704）——这与项目「主路径必须走模型、正则只作兜底」的判断一致，
    因此这里在无模型环境下**跳过**，而不是把兜底表现当成结论。
    """
    from meeting_butler.tracking import _get_core_extractor

    if _get_core_extractor() is None:
        pytest.skip("未安装 torch / 未训练模型，任务核心退化为规则，该结论不适用")

    pairs = load_gold()["pairs"]
    labels = [pair["label"] for pair in pairs]

    def best_f1(target: str) -> float:
        scores = score_pairs(pairs, target=target, method="jaccard", core_mode="auto")
        return max(
            prf_at(scores, labels, round(0.05 + 0.01 * step, 3))["f1"] for step in range(91)
        )

    assert best_f1("core") > best_f1("whole")
