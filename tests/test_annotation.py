"""BIO 标注抽取 — 单元测试（开题报告主线：研究内容 2）。

覆盖三块，全部离线运行：

* 标注规范（``annotation.design``）：标签体系、跨度构建、BIO 解码、合法性校验；
* 语料工具（``annotation.corpus``）：合成、审计、统计、划分、读写往返；
* 模型链路（``annotation.model`` / ``train`` / ``extractor``）：
  前向算法与维特比解码对照暴力枚举、实体级 P/R/F1 口径、抽取器契约。

其中模型相关用例在未安装 torch 时自动跳过，保证测试在轻量环境也能跑通。
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meeting_butler.annotation.design import (
    BIO_TAGS,
    ELEMENT_ENTITY_TYPES,
    ID2LABEL,
    LABEL2ID,
    Span,
    TaggedSample,
    build_tag_sequence,
    decode_bio,
    entity_counts,
    is_well_formed,
    label_counts,
    spans_to_elements,
    validate_bio_sequence,
)
from meeting_butler.annotation.corpus import (
    audit_corpus,
    build_seed_corpus,
    corpus_statistics,
    load_corpus,
    save_corpus,
    split_corpus,
)
from meeting_butler.annotation.extractor import (
    BioElementExtractor,
    build_default_extractor,
    extractor_status,
)
from meeting_butler.domain import SegmentPayload


# ---------------------------------------------------------------------------
# 标注规范
# ---------------------------------------------------------------------------

def test_bio_tag_system_is_seven_tags():
    """三类实体 × (B, I) + O = 7 个标签，这是标注规范的基础约定。"""
    assert ELEMENT_ENTITY_TYPES == ("TASK", "PERSON", "TIME")
    assert len(BIO_TAGS) == 7
    assert BIO_TAGS[0] == "O"
    assert set(BIO_TAGS) == {"O", "B-TASK", "I-TASK", "B-PERSON", "I-PERSON", "B-TIME", "I-TIME"}


def test_label_id_mapping_is_consistent():
    """标签与编号必须双向一致，否则落盘的模型权重会错位。"""
    assert len(LABEL2ID) == len(ID2LABEL) == 7
    for tag, idx in LABEL2ID.items():
        assert ID2LABEL[idx] == tag


def test_build_tag_sequence_marks_entity_spans():
    """跨度应被正确标注为 B-/I-，跨度之外为 O。"""
    text = "陈琳负责提交投标文件"
    spans = [
        Span(0, 2, "PERSON"),   # 陈琳
        Span(4, 10, "TASK"),    # 提交投标文件
    ]
    tags = build_tag_sequence(text, spans)
    assert len(tags) == len(text)
    assert tags[:2] == ["B-PERSON", "I-PERSON"]
    assert tags[2:4] == ["O", "O"]
    assert tags[4] == "B-TASK"
    assert all(t == "I-TASK" for t in tags[5:10])


def test_build_tag_sequence_rejects_out_of_bounds():
    """越界跨度必须报错，避免静默产出错位标签。"""
    with pytest.raises(ValueError):
        build_tag_sequence("短句", [Span(0, 99, "TASK")])


def test_build_tag_sequence_rejects_overlapping_same_type():
    """同类型实体不允许嵌套重叠（会产出无法解码的标签序列）。"""
    with pytest.raises(ValueError):
        build_tag_sequence("abcdef", [Span(0, 4, "TASK"), Span(1, 3, "TASK")])


def test_span_rejects_invalid_bounds():
    """Span 自身校验：起点不得晚于终点、类型须在允许集合内。"""
    with pytest.raises(ValueError):
        Span(5, 2, "TASK")
    with pytest.raises(ValueError):
        Span(0, 2, "UNKNOWN")


def test_decode_bio_round_trips_spans():
    """``build_tag_sequence`` → ``decode_bio`` 应还原出原始跨度。"""
    text = "陈琳负责提交投标文件"
    spans = [Span(0, 2, "PERSON"), Span(4, 10, "TASK")]
    tags = build_tag_sequence(text, spans)
    decoded = decode_bio(tags)
    assert [(s.start, s.end, s.entity) for s in decoded] == [(0, 2, "PERSON"), (4, 10, "TASK")]


def test_decode_bio_tolerates_isolated_interior_tag():
    """孤立 ``I-X``（无前置 ``B-X``）降级为 ``B-X``，而不是整句丢弃。

    真实模型输出偶有此类瑕疵，规范要求「宁漏不错」地就近解释。
    """
    decoded = decode_bio(["I-TASK", "I-TASK", "O"])
    assert [(s.start, s.end, s.entity) for s in decoded] == [(0, 2, "TASK")]


def test_spans_to_elements_maps_three_slots():
    """三要素落位规则：TASK 取首个、PERSON 全取并用顿号连接、TIME 取最后一个。"""
    text = "陈琳和王强负责提交投标文件，下周五前完成"
    spans = [
        Span(0, 2, "PERSON"),
        Span(3, 5, "PERSON"),
        Span(7, 13, "TASK"),
        Span(14, 18, "TIME"),
    ]
    elements = spans_to_elements(text, spans)
    assert elements["TASK"] == "提交投标文件"
    assert elements["PERSON"] == "陈琳、王强"
    assert elements["TIME"] == "下周五前"


def test_validate_and_counts():
    """合法性校验与标签/实体计数应互相自洽。"""
    text = "陈琳负责提交投标文件"
    tags = build_tag_sequence(text, [Span(0, 2, "PERSON"), Span(4, 10, "TASK")])
    assert validate_bio_sequence(tags) == []
    assert is_well_formed(tags)
    counts = label_counts(tags)
    assert counts["B-PERSON"] == 1 and counts["B-TASK"] == 1
    assert entity_counts(tags) == {"TASK": 1, "PERSON": 1, "TIME": 0}
    assert validate_bio_sequence(["B-TASK", "I-PERSON"]) != []


# ---------------------------------------------------------------------------
# 语料工具
# ---------------------------------------------------------------------------

def test_seed_corpus_is_well_formed_and_audited():
    """合成语料必须全部合法：标签与跨度自洽、无审计错误。"""
    samples = build_seed_corpus(80, seed=7)
    assert len(samples) == 80
    for sample in samples:
        # 标签须与跨度完全自洽，且标签序列本身合法
        assert is_well_formed(sample.tags)
        assert build_tag_sequence(sample.text, sample.spans) == sample.tags
    errors = [e for e in audit_corpus(samples) if e["level"] == "error"]
    assert errors == []


def test_seed_corpus_covers_all_three_entity_types():
    """语料须覆盖 TASK / PERSON / TIME 三类，否则模型学不到某类实体。"""
    samples = build_seed_corpus(120, seed=11)
    stats = corpus_statistics(samples)
    for key in ("TASK", "PERSON", "TIME"):
        assert stats["entities"][key] > 0


def test_seed_corpus_covers_two_and_three_char_person_names():
    """人名池须同时覆盖 2 字与 3 字人名。

    回归用例：早期人名池清一色 2 字，模型据此把「人名就是 2 个字」当成规律，
    遇到 3 字人名（谢文轩、王文轩）会随机判错——有时整段标成 TASK，有时只
    截取后两字。汉语人名 2 字 3 字各占相当比例，只放 2 字属语料覆盖缺口。
    """
    samples = build_seed_corpus(400, seed=42)
    lengths = {
        span.end - span.start
        for sample in samples
        for span in sample.spans
        if span.entity == "PERSON"
    }
    assert 2 in lengths, f"缺少 2 字人名，实际长度集合 {sorted(lengths)}"
    assert 3 in lengths, f"缺少 3 字人名，实际长度集合 {sorted(lengths)}"


def test_seed_corpus_includes_mid_text_entities():
    """语料须包含「实体出现在文本中段」的样本。

    抽取器面向流式转写，一条锁定片段常接在背景陈述之后，实体因此不在句首。
    若语料里三要素永远紧贴开头出现，模型会退化成「只在开头找实体」——
    实测表现为把上文拼进当前句后整句 PERSON 丢失，这是本次修复的缺陷之一。
    """
    samples = build_seed_corpus(200, seed=17)
    mid = [s for s in samples if s.spans and s.spans[0].start >= 10]
    assert len(mid) >= 10, f"中段实体样本过少：{len(mid)}"
    for sample in mid:
        assert is_well_formed(sample.tags)
        assert build_tag_sequence(sample.text, sample.spans) == sample.tags


def test_split_corpus_is_disjoint_and_deterministic():
    """划分应互不重叠，且同种子下可复现（保证实验可比）。"""
    samples = build_seed_corpus(100, seed=3)
    train_a, dev_a, test_a = split_corpus(samples, seed=1)
    train_b, dev_b, test_b = split_corpus(samples, seed=1)
    assert [s.text for s in train_a] == [s.text for s in train_b]
    assert [s.text for s in test_a] == [s.text for s in test_b]
    total = len(train_a) + len(dev_a) + len(test_a)
    assert total == len(samples)
    assert len(set(s.text for s in train_a) & set(s.text for s in test_a)) == 0


def test_corpus_round_trip_through_jsonl(tmp_path):
    """语料经 JSONL 落盘再读回应完全等价。"""
    samples = build_seed_corpus(20, seed=5)
    path = tmp_path / "corpus.jsonl"
    save_corpus(samples, path)
    reloaded = load_corpus(path)
    assert len(reloaded) == len(samples)
    for original, back in zip(samples, reloaded):
        assert back.text == original.text
        assert back.tags == original.tags


def test_tagged_sample_json_round_trip():
    """样本序列化应保留文本、标签与跨度。"""
    original = TaggedSample(
        text="陈琳负责提交投标文件",
        tags=build_tag_sequence("陈琳负责提交投标文件", [Span(0, 2, "PERSON"), Span(4, 10, "TASK")]),
        spans=[Span(0, 2, "PERSON"), Span(4, 10, "TASK")],
    )
    back = TaggedSample.from_json(original.to_json())
    assert back.text == original.text
    assert back.tags == original.tags
    assert back.spans == original.spans


# ---------------------------------------------------------------------------
# 模型链路（需要 torch）
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch", reason="未安装 torch，跳过模型相关用例")

from meeting_butler.annotation.model import ModelConfig, _build_network  # noqa: E402
from meeting_butler.annotation.train import evaluate_spans, _pad_batch  # noqa: E402


def _brute_force_logz(emissions, length, transitions, start, end, num_labels):
    """暴力枚举所有标签路径求 log Z，作为前向算法的参考实现。"""
    import itertools

    scores = []
    for path in itertools.product(range(num_labels), repeat=length):
        total = start[path[0]] + emissions[0, path[0]]
        for i in range(1, length):
            total = total + transitions[path[i - 1], path[i]] + emissions[i, path[i]]
        scores.append(total + end[path[-1]])
    return torch.logsumexp(torch.stack(scores), dim=0)


def _brute_force_viterbi(emissions, length, transitions, start, end, num_labels):
    """暴力枚举取最优路径，作为维特比解码的参考实现。"""
    import itertools

    best, best_path = None, None
    for path in itertools.product(range(num_labels), repeat=length):
        total = start[path[0]] + emissions[0, path[0]]
        for i in range(1, length):
            total = total + transitions[path[i - 1], path[i]] + emissions[i, path[i]]
        total = total + end[path[-1]]
        if best is None or total > best:
            best, best_path = total, list(path)
    return best_path


def test_crf_forward_matches_brute_force():
    """前向算法求得的 log Z 必须与暴力枚举一致。

    这是 CRF 最易写错的环节（转移矩阵按 ``[prev][cur]`` 布局，
    归一化要对 prev 维求和），因此用受控张量逐一对照。
    """
    labels = 7
    net = _build_network(ModelConfig(
        vocab_size=50, embed_dim=8, hidden_dim=8, dropout=0.0, num_labels=labels,
    ))
    torch.manual_seed(0)
    batch, seq_len = 2, 4
    emissions = torch.randn(batch, seq_len, labels)
    mask = torch.ones(batch, seq_len)
    mask[1, 3] = 0  # 第二句只有 3 个真实位置，用于验证填充处理

    transitions = net.transitions.detach()
    start = net.start_transitions.detach()
    end = net.end_transitions.detach()

    out = net._log_normalizer(emissions, mask).detach()
    for b in range(batch):
        length = int(mask[b].sum().item())
        expected = _brute_force_logz(emissions[b], length, transitions, start, end, labels)
        assert math.isclose(float(out[b]), float(expected), rel_tol=1e-4, abs_tol=1e-3)


def test_crf_viterbi_matches_brute_force():
    """维特比解码的最优路径必须与暴力枚举一致。"""
    labels = 7
    net = _build_network(ModelConfig(
        vocab_size=50, embed_dim=8, hidden_dim=8, dropout=0.0, num_labels=labels,
    ))
    torch.manual_seed(1)
    ids = torch.randint(1, 50, (1, 4))
    mask = torch.ones(1, 4)
    paths = net.decode(ids, mask)

    emissions, _ = net._emissions(ids, mask)
    expected = _brute_force_viterbi(
        emissions[0], 4,
        net.transitions.detach(), net.start_transitions.detach(), net.end_transitions.detach(),
        labels,
    )
    assert paths[0] == expected


def test_transition_prior_blocks_illegal_bio_moves():
    """转移矩阵的先验初始化须把非法 BIO 转移压到极大负值。

    规则：``I-X`` 只能来自 ``B-X``/``I-X``；其余跨类型转移非法。
    """
    labels = 7
    net = _build_network(ModelConfig(
        vocab_size=50, embed_dim=8, hidden_dim=8, dropout=0.0, num_labels=labels,
    ))
    transitions = net.transitions.detach()
    illegal = 0
    for src, src_tag in enumerate(BIO_TAGS):
        for dst, dst_tag in enumerate(BIO_TAGS):
            src_entity = None if src_tag == "O" else src_tag.split("-")[1]
            dst_prefix, dst_entity = (
                ("O", None) if dst_tag == "O" else (dst_tag.split("-")[0], dst_tag.split("-")[1])
            )
            legal = dst_tag == "O" or dst_prefix == "B" or src_entity == dst_entity
            if not legal:
                assert float(transitions[src][dst]) <= -1e4
                illegal += 1
    # 7 个标签共 49 个转移，其中跨类型进入 I- 的共 15 个为非法
    assert illegal == 15


def test_crf_start_transitions_block_illegal_initial_tags():
    """句首不得以 ``I-X`` 起头：``start_transitions`` 必须显式约束。

    这是本模块修过的一处真实缺陷——早期只约束了位置间转移矩阵，句首的
    ``start_transitions`` 自始至终是零初始化，等于放行 ``I-X`` 起头。后果是
    模型对没把握的片段（典型是未登录人名）直接输出 ``I-TASK``，把「谢文轩」
    整段标成任务，责任人随之丢失。``decode_bio`` 虽然能把孤立 ``I-X`` 降级为
    ``B-X``，但那属于「先产出非法序列再补救」，补不回来的就直接判错。
    """
    labels = len(BIO_TAGS)
    net = _build_network(ModelConfig(
        vocab_size=50, embed_dim=8, hidden_dim=8, dropout=0.0, num_labels=labels,
    ))
    start = net.start_transitions.detach()
    for tag, index in LABEL2ID.items():
        if tag == "O" or tag.startswith("B-"):
            assert float(start[index]) == 0.0, f"{tag} 应当允许起首"
        else:
            assert float(start[index]) <= -1e4, f"{tag} 不应允许起首"


def test_decode_never_emits_interior_tag_at_sequence_start():
    """维特比解码的首标签不得是 ``I-X``（无前置 ``B-`` 的实体属非法序列）。"""
    labels = len(BIO_TAGS)
    net = _build_network(ModelConfig(
        vocab_size=50, embed_dim=8, hidden_dim=8, dropout=0.0, num_labels=labels,
    ))
    for seed in (3, 4, 5):
        torch.manual_seed(seed)
        ids = torch.randint(1, 50, (8, 6))
        mask = torch.ones(8, 6)
        for path in net.decode(ids, mask):
            first = ID2LABEL[path[0]]
            assert not first.startswith("I-"), f"句首出现非法标签 {first}"


def test_neg_log_likelihood_is_non_negative():
    """CRF 的 NLL = logZ - score 恒非负；为负说明配分函数实现有误。"""
    labels = 7
    net = _build_network(ModelConfig(
        vocab_size=50, embed_dim=8, hidden_dim=8, dropout=0.0, num_labels=labels,
    ))
    torch.manual_seed(2)
    ids = torch.randint(1, 50, (2, 5))
    tags = torch.randint(0, labels, (2, 5))
    mask = torch.ones(2, 5)
    nll = float(net.neg_log_likelihood(ids, tags, mask).detach())
    assert nll >= -1e-4


def test_evaluate_spans_uses_exact_match():
    """P/R/F1 采用实体级严格匹配（跨度与类型都要一致）。"""
    text = "陈琳负责提交投标文件"
    gold = [TaggedSample(
        text=text,
        tags=build_tag_sequence(text, [Span(0, 2, "PERSON"), Span(4, 10, "TASK")]),
        spans=[Span(0, 2, "PERSON"), Span(4, 10, "TASK")],
    )]
    # 预测只命中 PERSON，TASK 完全漏掉
    partial = [["B-PERSON", "I-PERSON"] + ["O"] * (len(text) - 2)]
    score = evaluate_spans(gold, partial)
    assert score.true_positive == 1 and score.false_negative == 1
    assert score.recall == pytest.approx(0.5)
    assert score.precision == pytest.approx(1.0)

    # 跨度对了但类型错了，严格匹配下不计为命中
    wrong_type = [["B-TASK", "I-TASK"] + ["O"] * (len(text) - 2)]
    score2 = evaluate_spans(gold, wrong_type)
    assert score2.true_positive == 0


def test_pad_batch_shapes_and_mask():
    """批处理填充应产出等长张量，并用 mask 标出真实位置。"""
    samples = build_seed_corpus(3, seed=9)
    from meeting_butler.annotation.model import Vocab

    vocab = Vocab.build(samples)
    ids, tags, mask = _pad_batch(samples, vocab, max_len=64)
    assert ids.shape == tags.shape == mask.shape
    assert ids.shape[0] == 3
    for row in range(len(samples)):
        assert int(mask[row].sum().item()) == len(samples[row].text)


# ---------------------------------------------------------------------------
# 抽取器契约
# ---------------------------------------------------------------------------

def test_extractor_status_reports_availability():
    """状态查询应给出可用性与展示名，供设置面板显示。"""
    status = extractor_status()
    assert set(status) >= {"bio_available", "message", "name"}
    assert status["name"] in ("bio", "rule")


def test_extractor_falls_back_to_rule_without_model(tmp_path):
    """模型不可用时必须自动降级为规则抽取，且来源标注可辨识。"""
    extractor = BioElementExtractor(model_dir=tmp_path / "missing", allow_rule_fallback=True)
    segments = [SegmentPayload(
        start_time="00:00", end_time="00:03",
        text="陈琳负责提交投标文件，下周五前完成。",
    )]
    decisions = extractor.extract(segments)
    assert decisions
    assert decisions[0].extractor == "rule"


def test_extractor_can_forbid_fallback(tmp_path):
    """显式禁止降级时应返回空列表，而不是抛出异常。"""
    extractor = BioElementExtractor(model_dir=tmp_path / "missing", allow_rule_fallback=False)
    segments = [SegmentPayload(
        start_time="00:00", end_time="00:03", text="陈琳负责提交投标文件。",
    )]
    assert extractor.extract(segments) == []


def test_build_default_extractor_returns_contract():
    """工厂函数返回的实例必须满足 ``ElementExtractor`` 契约。"""
    extractor = build_default_extractor()
    assert hasattr(extractor, "name")
    assert callable(extractor.extract)


def test_extractor_returns_payload_with_source_time():
    """抽取结果的来源时间与说话人须透传，供后续溯源。"""
    extractor = build_default_extractor()
    segments = [SegmentPayload(
        start_time="00:12", end_time="00:16",
        text="陈琳负责提交投标文件，下周五前完成。", speaker="SPK-1",
    )]
    decisions = extractor.extract(segments)
    assert decisions
    assert decisions[0].source_start_time == "00:12"
    assert decisions[0].speaker == "SPK-1"


def test_extractor_skips_empty_segments():
    """空片段不得产出决策（避免落库空记录）。"""
    extractor = build_default_extractor()
    assert extractor.extract([SegmentPayload(start_time="", end_time="", text="   ")]) == []


def _bio_extractor_or_skip():
    """取 BIO 抽取器；模型未训练时跳过（用例只对模型路径有意义）。"""
    extractor = build_default_extractor()
    if getattr(extractor, "name", "") != "bio":
        pytest.skip("未训练 BIO 模型，跳过模型路径用例")
    return extractor


def test_lookback_owner_requires_unique_candidate():
    """跨句补全只在回溯窗口内责任人唯一时承接。

    会议中发言人切换频繁，窗口里出现两个不同责任人时贸然承接，会把待办
    安到错的人头上——标注规范的原则是「宁漏不错」，故必须返回空串。
    """
    def seg():
        return SegmentPayload(start_time="", end_time="", text="占位")

    def unit(person="", task=""):
        return (seg(), {"TASK": task, "PERSON": person, "TIME": ""})

    extractor = BioElementExtractor(tagger=object(), context_window=2)
    assert extractor._lookback_owner([unit(person="陈琳"), unit(task="整理清单")], 1) == "陈琳"

    # 窗口内出现两个不同责任人 → 不承接
    ambiguous = [unit(person="陈琳"), unit(person="王强"), unit(task="整理清单")]
    assert extractor._lookback_owner(ambiguous, 2) == ""

    # 责任人被同名重复提及 → 仍算唯一
    assert extractor._lookback_owner(
        [unit(person="陈琳"), unit(person="陈琳"), unit(task="整理清单")], 2
    ) == "陈琳"

    # 窗口为 0 时完全不回溯
    closed = BioElementExtractor(tagger=object(), context_window=0)
    assert closed._lookback_owner([unit(person="陈琳"), unit(task="整理清单")], 1) == ""


def test_extractor_keeps_person_when_previous_segment_present():
    """上一句存在时，本句自身标出的责任人不得丢失。

    回归用例：早期实现把上文拼进当前句再送模型，拼接文本不在训练分布内，
    模型整段失去判断力——「王强，投标文件由你牵头」单独送能标出 PERSON，
    拼上上一句后反而一个实体都标不出。现改为逐句独立预测后该情形消失。
    """
    extractor = _bio_extractor_or_skip()
    alone = extractor.extract([SegmentPayload(
        start_time="00:05", end_time="00:10", text="王强，投标文件由你牵头。",
    )])
    assert alone and alone[0].owner == "王强"

    with_previous = extractor.extract([
        SegmentPayload(start_time="00:00", end_time="00:05", text="我们先把上周的情况过一遍。"),
        SegmentPayload(start_time="00:05", end_time="00:10", text="王强，投标文件由你牵头。"),
    ])
    assert with_previous, "前置背景句不应吞掉本句决策"
    assert with_previous[-1].owner == "王强"


def test_extractor_recognises_unseen_person_name():
    """未登录人名（用字均未在语料中出现）也应被标为责任人。

    这是本次修复的目标缺陷：CRF 未约束句首转移时，模型会把没把握的
    未登录人名整段标成 ``I-TASK``，导致「谢文轩，投标文件由你牵头」中
    责任人丢失。语料已扩充人名用字多样性后，模型改为依赖「句首 + 逗号」
    这一结构特征判断人名，不再依赖记住具体用字。
    """
    extractor = _bio_extractor_or_skip()
    for name in ("谢文轩", "钱伟", "林晓东", "欧阳轩"):
        decisions = extractor.extract([SegmentPayload(
            start_time="00:00", end_time="00:05", text=f"{name}，投标文件由你牵头。",
        )])
        assert decisions, f"{name}：未产出决策"
        assert decisions[0].owner == name, f"{name}：责任人被识别为 {decisions[0].owner!r}"
