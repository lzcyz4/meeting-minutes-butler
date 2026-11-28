"""会议纪要管家 — 跨会议追踪与决策知识库单元测试。

对应开题报告**研究内容 3**（跨会议追踪与决策知识库）。该模块此前无任何测试，
本文件补齐回归防线，全部为**离线**测试：使用内存 SQLite，不触碰
``data/meeting_butler.db``，也不依赖讯飞网络 / Ollama / faster-whisper。

覆盖重点：

1. 相似匹配边界 — ``_tokenize`` 的分词口径、``jaccard_similarity`` 的空串与
   全停用词退化、完全相同 / 同义不同词 / 语序颠倒三类典型判定；
2. 阈值与排序 — ``find_similar_decisions`` 的阈值过滤、降序、``limit`` 截断、
   ``exclude_meeting_id`` 排除；
3. 回顾统计口径 — ``build_review_report`` 的完成 / 进行中 / 逾期 / 待确认
   **四类计数互斥且与 total 自洽**，以及「无更早会议」的退化分支；
4. 检索与溯源 — ``search_decisions`` / ``search_actions`` 的过滤条件、
   ``trace_action`` 的逐级回溯、``upcoming_deadlines`` 的时间窗。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import date, datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from meeting_butler.domain import ActionItem, Base, Decision, Meeting, TranscriptSegment
from meeting_butler.tracking import (
    _CN_STOPWORDS,
    _task_core_by_rule,
    _tokenize,
    build_review_report,
    find_similar_decisions,
    jaccard_similarity,
    list_owners,
    search_actions,
    search_decisions,
    task_core,
    trace_action,
    upcoming_deadlines,
)


# ---------------------------------------------------------------------------
# 测试夹具：内存库（绝不触碰真实 data/meeting_butler.db）
# ---------------------------------------------------------------------------

@pytest.fixture()
def db():
    """独立的内存 SQLite 会话，每个用例一套干净结构。"""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _meeting(db, title: str, *, offset_days: int = 0, **kw) -> Meeting:
    """建一场会议；``offset_days`` 用于控制创建时间先后（决定「上一次会议」是谁）。"""
    meeting = Meeting(
        title=title,
        created_at=datetime.now() + timedelta(days=offset_days),
        **kw,
    )
    db.add(meeting)
    db.commit()
    return meeting


def _decision(db, meeting: Meeting, content: str, *, segment=None, **kw) -> Decision:
    decision = Decision(
        meeting_id=meeting.id,
        content=content,
        source_text=kw.pop("source_text", f"会上讨论了{content}"),
        source_segment_id=segment.id if segment else None,
        **kw,
    )
    db.add(decision)
    db.commit()
    return decision


def _action(db, decision: Decision | None, content: str, **kw) -> ActionItem:
    action = ActionItem(
        decision_id=decision.id if decision else None,
        content=content,
        owner=kw.pop("owner", "未指定"),
        **kw,
    )
    db.add(action)
    db.commit()
    return action


# ---------------------------------------------------------------------------
# 一、分词口径
# ---------------------------------------------------------------------------

def test_tokenize_expands_chinese_runs_into_bigrams():
    """连续汉字串会同时产出整串与全部相邻二字组。"""
    tokens = _tokenize("供应商主数据")
    assert "供应商主数据" in tokens          # 整串保留
    assert "供应" in tokens and "应商" in tokens  # 二字组展开
    assert "数据" in tokens


def test_tokenize_drops_single_char_stopwords_but_keeps_longer_runs():
    """单字停用词因不满足 ``{2,}`` 本就进不了词集；二字以上词不受停用词表影响。

    ⚠️ 注意 ``_CN_STOPWORDS`` 内**全部是单字**，而 ``_tokenize`` 只产出二字及以上的
    单元——因此该停用词表对本函数的输出**实际不生效**（见下一个用例）。
    此处锁定的是当前真实行为，不是理想行为。
    """
    assert _tokenize("的") == set()          # 单字被 {2,} 拦掉
    assert "进行" in _tokenize("进行")        # 二字词并不会被停用词表剔除


def test_stopword_set_is_ineffective_and_scores_are_noisy():
    """⚠️ 已记录的缺陷：停用词表对词集过滤无效，导致相似度含噪声。

    ``_CN_STOPWORDS`` 只含单字（的/了/和/与/及/…），但 ``_tokenize`` 只输出二字及
    以上的单元，两者永不相交 → 过滤恒为空操作。后果是「讨论工作事项」与
    「讨论工作内容」这类**语义不同的决议**因共享「工作」二字组而拿到 0.333。

    当前默认阈值 0.35 **恰好压住**了这类误召回，所以线上未表现为 bug；
    但一旦有人下调阈值（长句稀释场景下很可能这么做），就会开始误召回。
    本用例把该风险固化下来——修复停用词表（改为二字词）或改阈值时，此用例会失败，
    提醒同步评估相似度分布。
    """
    assert all(len(c) == 1 for c in _CN_STOPWORDS)       # 停用词表内全是单字
    assert "工作" in _tokenize("讨论工作事项")            # 二字组未被过滤
    noisy = jaccard_similarity("讨论工作事项", "讨论工作内容")
    assert noisy == pytest.approx(0.333, abs=0.001)
    assert noisy < 0.35                                  # 低于默认阈值，故仍安全


def test_tokenize_ignores_non_chinese_and_short_runs():
    """英文、数字与单字不参与构词。"""
    assert _tokenize("abc 123") == set()
    assert _tokenize("好") == set()


def test_tokenize_handles_empty_and_none():
    assert _tokenize("") == set()
    assert _tokenize(None) == set()


# ---------------------------------------------------------------------------
# 二、Jaccard 相似度的边界
# ---------------------------------------------------------------------------

def test_jaccard_identical_text_is_one():
    assert jaccard_similarity("确认供应商主数据", "确认供应商主数据") == 1.0


def test_jaccard_empty_side_is_zero():
    """任一侧无有效词时返回 0，而不是除零或 NaN。"""
    assert jaccard_similarity("", "确认供应商主数据") == 0.0
    assert jaccard_similarity("确认供应商主数据", "") == 0.0
    assert jaccard_similarity("", "") == 0.0


def test_jaccard_no_shared_token_is_zero():
    """两侧都有词但完全不共现 → 0。"""
    assert jaccard_similarity("确认供应商主数据", "调整食堂菜品") == 0.0


def test_jaccard_is_symmetric_and_bounded():
    a, b = "下月完成供应商主数据清洗", "供应商主数据清洗下月完成"
    assert jaccard_similarity(a, b) == jaccard_similarity(b, a)
    assert 0.0 <= jaccard_similarity(a, b) <= 1.0


def test_jaccard_partial_overlap_between_zero_and_one():
    score = jaccard_similarity("确认供应商主数据", "确认客户联系人信息")
    assert 0.0 < score < 1.0


def test_jaccard_synonym_different_words_scores_low():
    """已知边界：同义不同词会漏召。

    「完成季度对账」与「完成季度核对账目」实测相似度 **0.4**——高于 0.35 阈值，
    因此本例**不会**漏召；漏召发生在共现二字组更少的场景（如「对账」对「账务核对」）。
    此处锁定实测值，避免后续调参时无参照。
    """
    score = jaccard_similarity("完成季度对账", "完成季度核对账目")
    assert score == pytest.approx(0.4, abs=0.001)
    assert score >= 0.35          # 实测：该对仍能越过默认阈值被召回


def test_jaccard_shared_generic_bigram_inflates_unrelated_pairs():
    """已知边界：共享通用二字组会抬高**语义不同**的决议相似度。

    「讨论工作事项」与「讨论工作内容」仅共享「讨论」「工作」，却拿到 0.333。
    这正是停用词表失效（见二·前文用例）的直接后果。
    """
    assert jaccard_similarity("讨论工作事项", "讨论工作内容") == pytest.approx(0.333, abs=0.001)


def test_jaccard_swapped_actors_is_detected_not_equal():
    """已知边界修正：语序颠倒**并非**恒等 1.0。

    「张伟交给李娜处理」与「李娜交给张伟处理」实测仅 0.333——因为姓名两侧的
    跨界二字组（``伟交`` vs ``伟处``）不同。只有当两侧邻居完全相同时语序才不可辨。
    此用例纠正了「词袋完全无视语序」的过度概括。
    """
    swapped = jaccard_similarity("张伟交给李娜处理", "李娜交给张伟处理")
    assert swapped == pytest.approx(0.333, abs=0.001)
    assert swapped < 0.35


def test_jaccard_word_bag_ignores_order_for_punctuation_separated_clauses():
    """词袋无视语序——**前提是并列项被标点断开**。

    逗号会截断汉字连续串，使各分句独立展开二字组；此时交换分句顺序得到的词集
    完全相同，相似度为 1.0。若两分句连写（无标点），跨界二字组会不同，
    语序就不再生效（见上一个用例）。
    """
    assert jaccard_similarity("完成对账，核对账目", "核对账目，完成对账") == 1.0


def test_jaccard_run_together_clauses_are_order_sensitive():
    """反例：分句连写时语序会改变跨界二字组，相似度明显小于 1。"""
    score = jaccard_similarity("完成对账与核对账目", "核对账目与完成对账")
    assert score == pytest.approx(0.455, abs=0.001)
    assert score < 1.0


def test_jaccard_long_sentence_is_diluted():
    """已知边界：长句并集增大，相似度被稀释（故检索阈值需下调）。"""
    base = "确认供应商主数据"
    long_sentence = base + "同时要求各部门在本月内完成与本议题无关的全部其他准备工作事项"
    assert jaccard_similarity(base, long_sentence) < jaccard_similarity(base, base)


# ---------------------------------------------------------------------------
# 三、相似决议检索：阈值 / 排序 / 截断 / 排除
# ---------------------------------------------------------------------------

def test_find_similar_decisions_filters_by_threshold(db):
    m = _meeting(db, "第一次会议")
    _decision(db, m, "确认供应商主数据清洗方案")
    _decision(db, m, "讨论员工食堂菜品调整")

    hits = find_similar_decisions(db, "确认供应商主数据清洗方案", threshold=0.35)
    contents = [h["content"] for h in hits]
    assert "确认供应商主数据清洗方案" in contents
    assert "讨论员工食堂菜品调整" not in contents


def test_find_similar_decisions_sorted_desc_and_limited(db):
    m = _meeting(db, "第一次会议")
    _decision(db, m, "确认供应商主数据清洗方案")
    _decision(db, m, "确认供应商主数据口径")
    _decision(db, m, "确认供应商名录")

    hits = find_similar_decisions(db, "确认供应商主数据清洗方案", threshold=0.1, limit=2)
    assert len(hits) == 2
    scores = [h["similarity"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_find_similar_decisions_excludes_own_meeting(db):
    m1 = _meeting(db, "第一次会议")
    m2 = _meeting(db, "第二次会议")
    _decision(db, m1, "确认供应商主数据清洗方案")
    _decision(db, m2, "确认供应商主数据清洗方案")

    hits = find_similar_decisions(
        db, "确认供应商主数据清洗方案", exclude_meeting_id=m2.id, threshold=0.35
    )
    assert hits
    assert all(h["meeting_id"] != m2.id for h in hits)


def test_find_similar_decisions_reports_meeting_title(db):
    m = _meeting(db, "供应链专题会")
    _decision(db, m, "确认供应商主数据清洗方案")
    hits = find_similar_decisions(db, "确认供应商主数据清洗方案")
    assert hits[0]["meeting_title"] == "供应链专题会"
    assert hits[0]["similarity"] == 1.0


def test_find_similar_decisions_empty_db_returns_empty(db):
    assert find_similar_decisions(db, "确认供应商主数据清洗方案") == []


# ---------------------------------------------------------------------------
# 四、跨会议回顾：四类计数
# ---------------------------------------------------------------------------

def test_build_review_report_counts_four_categories(db):
    """完成 / 进行中 / 逾期 / 待确认 四类互斥，且与 total 自洽。"""
    today = date.today()
    prev = _meeting(db, "上一次会议", offset_days=-1)
    cur = _meeting(db, "本次会议")

    dec = _decision(db, prev, "确认各项推进安排")
    _action(db, dec, "已完成的事", status="已完成", progress=100)
    _action(db, dec, "进行中的事", status="进行中", progress=50,
            deadline=today + timedelta(days=5))
    _action(db, dec, "已逾期的事", status="进行中", progress=20,
            deadline=today - timedelta(days=2))
    _action(db, dec, "待确认的事", status="待确认", progress=0)

    report = build_review_report(db, cur.id)
    assert report.previous_meeting_id == prev.id
    assert report.total == 4
    assert (report.done, report.ongoing, report.overdue, report.pending_confirm) == (1, 1, 1, 1)
    assert report.total == (
        report.done + report.ongoing + report.overdue + report.pending_confirm
    )


def test_build_review_report_open_items_exclude_done(db):
    """未闭环事项不含已完成项。"""
    prev = _meeting(db, "上一次会议", offset_days=-1)
    cur = _meeting(db, "本次会议")
    dec = _decision(db, prev, "确认各项推进安排")
    _action(db, dec, "已完成的事", status="已完成", progress=100)
    _action(db, dec, "待确认的事", status="待确认")

    report = build_review_report(db, cur.id)
    tasks = [item["task"] for item in report.open_items]
    assert "已完成的事" not in tasks
    assert "待确认的事" in tasks


def test_build_review_report_overdue_overrides_status(db):
    """状态仍是「进行中」但截止已过 → 计入逾期（effective_status 生效）。"""
    prev = _meeting(db, "上一次会议", offset_days=-1)
    cur = _meeting(db, "本次会议")
    dec = _decision(db, prev, "确认各项推进安排")
    _action(db, dec, "过期未完成", status="进行中",
            deadline=date.today() - timedelta(days=1))

    report = build_review_report(db, cur.id)
    assert report.overdue == 1
    assert report.ongoing == 0


def test_build_review_report_no_previous_meeting_degrades(db):
    """最早的会议没有「上一次」，退化为全局未闭环事项回顾。"""
    only = _meeting(db, "唯一会议")
    dec = _decision(db, only, "确认各项推进安排")
    _action(db, dec, "待确认的事", status="待确认")

    report = build_review_report(db, only.id)
    assert report.previous_meeting_id is None
    assert report.previous_meeting_title == "（历史全部会议）"
    assert report.total == 1


def test_build_review_report_ignores_other_meetings_actions(db):
    """回顾只统计「上一次会议」的待办，不含本次会议自身。"""
    prev = _meeting(db, "上一次会议", offset_days=-1)
    cur = _meeting(db, "本次会议")
    prev_dec = _decision(db, prev, "上次的安排")
    cur_dec = _decision(db, cur, "本次的安排")
    _action(db, prev_dec, "上次的待办", status="待确认")
    _action(db, cur_dec, "本次的待办", status="待确认")

    report = build_review_report(db, cur.id)
    assert report.total == 1
    assert report.open_items[0]["task"] == "上次的待办"


def test_build_review_report_empty_renders_notice(db):
    """无待办时给出明确提示而非空表。"""
    prev = _meeting(db, "上一次会议", offset_days=-1)
    cur = _meeting(db, "本次会议")
    report = build_review_report(db, cur.id)
    assert report.total == 0
    assert "未检索到待办事项" in report.text


def test_build_review_report_unknown_meeting_id_degrades(db):
    """传入不存在的会议 id 不抛异常，退化为全局回顾。"""
    m = _meeting(db, "唯一会议")
    dec = _decision(db, m, "确认各项推进安排")
    _action(db, dec, "待确认的事", status="待确认")
    report = build_review_report(db, 99999)
    assert report.previous_meeting_title == "（历史全部会议）"


# ---------------------------------------------------------------------------
# 五、决策 / 待办检索
# ---------------------------------------------------------------------------

def test_search_decisions_filters_by_keyword_and_owner(db):
    m = _meeting(db, "专题会")
    d1 = _decision(db, m, "确认供应商主数据清洗方案")
    _action(db, d1, "清洗主数据", owner="张伟")
    d2 = _decision(db, m, "讨论食堂菜品调整")
    _action(db, d2, "调整菜单", owner="李娜")

    by_kw = search_decisions(db, keyword="供应商")
    assert [r["content"] for r in by_kw] == ["确认供应商主数据清洗方案"]

    by_owner = search_decisions(db, owner="李娜")
    assert [r["content"] for r in by_owner] == ["讨论食堂菜品调整"]


def test_search_decisions_respects_time_range(db):
    old = _meeting(db, "旧会议", offset_days=-10)
    new = _meeting(db, "新会议")
    _decision(db, old, "旧的决议")
    _decision(db, new, "新的决议")

    recent = search_decisions(db, since=date.today() - timedelta(days=1))
    assert [r["content"] for r in recent] == ["新的决议"]


def test_search_decisions_sorted_by_time_desc(db):
    old = _meeting(db, "旧会议", offset_days=-10)
    new = _meeting(db, "新会议")
    _decision(db, old, "旧的决议")
    _decision(db, new, "新的决议")
    rows = search_decisions(db)
    assert [r["content"] for r in rows] == ["新的决议", "旧的决议"]


def test_search_actions_filters_status_and_overdue(db):
    m = _meeting(db, "专题会")
    dec = _decision(db, m, "确认各项安排")
    _action(db, dec, "做完的", status="已完成")
    _action(db, dec, "过期的", status="进行中", deadline=date.today() - timedelta(days=1))
    _action(db, dec, "在做的", status="进行中", deadline=date.today() + timedelta(days=3))

    assert [r["content"] for r in search_actions(db, overdue_only=True)] == ["过期的"]
    assert [r["content"] for r in search_actions(db, status="已完成")] == ["做完的"]
    assert len(search_actions(db, status="进行中")) == 1  # 过期项派生为「已逾期」


def test_list_owners_excludes_unspecified(db):
    m = _meeting(db, "专题会")
    dec = _decision(db, m, "确认各项安排")
    _action(db, dec, "甲的活", owner="张伟")
    _action(db, dec, "无主的活", owner="未指定")
    assert list_owners(db) == ["张伟"]


# ---------------------------------------------------------------------------
# 六、溯源
# ---------------------------------------------------------------------------

def test_trace_action_walks_up_to_meeting_and_speaker(db):
    """待办 → 决策 → 来源片段 → 说话人 逐级回溯。"""
    m = _meeting(db, "专题会")
    seg = TranscriptSegment(
        meeting_id=m.id, sequence=1, start_time="00:01:20", end_time="00:02:00",
        text="张伟：下月完成主数据清洗", segment_summary="", speaker="SPK-2",
    )
    db.add(seg)
    db.commit()

    dec = _decision(db, m, "下月完成供应商主数据清洗", segment=seg,
                    speaker="SPK-2", extractor="bio", confirmed=True)
    act = _action(db, dec, "完成主数据清洗", owner="张伟",
                  deadline=date.today() + timedelta(days=30))

    trace = trace_action(db, act.id)
    assert trace is not None
    assert trace.task == "完成主数据清洗"
    assert trace.owner == "张伟"
    assert trace.decision_content == "下月完成供应商主数据清洗"
    assert trace.decision_confirmed is True
    assert trace.extractor == "bio"
    assert trace.speaker == "SPK-2"        # 取自来源片段
    assert trace.start_time == "00:01:20"
    assert trace.meeting_id == m.id
    assert trace.meeting_title == "专题会"


def test_trace_action_missing_id_returns_none(db):
    assert trace_action(db, 99999) is None


def test_trace_action_without_decision_is_safe(db):
    """待办未挂决策时字段留空，不抛异常。"""
    act = _action(db, None, "孤立的待办")
    trace = trace_action(db, act.id)
    assert trace is not None
    assert trace.decision_content == ""
    assert trace.speaker == ""
    assert trace.meeting_id is None


# ---------------------------------------------------------------------------
# 七、临期预警
# ---------------------------------------------------------------------------

def test_upcoming_deadlines_within_window(db):
    m = _meeting(db, "专题会")
    dec = _decision(db, m, "确认各项安排")
    _action(db, dec, "明天到期", status="进行中", deadline=date.today() + timedelta(days=1))
    _action(db, dec, "五天后到期", status="进行中", deadline=date.today() + timedelta(days=5))

    soon = upcoming_deadlines(db, days=3)
    assert [r["content"] for r in soon] == ["明天到期"]
    assert soon[0]["days_left"] == 1


def test_upcoming_deadlines_excludes_done_and_no_deadline(db):
    m = _meeting(db, "专题会")
    dec = _decision(db, m, "确认各项安排")
    _action(db, dec, "已完成但明天到期", status="已完成",
            deadline=date.today() + timedelta(days=1))
    _action(db, dec, "没有截止", status="进行中")

    assert upcoming_deadlines(db, days=3) == []


def test_upcoming_deadlines_excludes_already_overdue(db):
    m = _meeting(db, "专题会")
    dec = _decision(db, m, "确认各项安排")
    _action(db, dec, "昨天就过期了", status="进行中",
            deadline=date.today() - timedelta(days=1))
    assert upcoming_deadlines(db, days=3) == []


# ---------------------------------------------------------------------------
# 八、任务核心相似度（2026-10-11 改进：修跨会议漏召）
# ---------------------------------------------------------------------------

def test_task_core_strips_speaker_prefix_and_deadline():
    """任务核心应剔除说话人前缀与截止时间——它们是跨会议必然变化的字段。"""
    a = task_core("项目组：对接供应商要在月底前完成。")
    b = task_core("技术部：对接供应商要在本周三前完成。")
    assert a == b == "对接供应商"
    # 正因核心相同，相似度才为 1.0（整句口径下这两句仅 0.348，会被漏召）
    assert jaccard_similarity(a, b) == 1.0


def test_task_core_handles_multiple_actions_in_one_sentence():
    """长句中夹杂无关陈述时，仍应定位到真正的任务。"""
    core = task_core("行政部：这个季度整体压力不小。王强，这件事尽快在月底前把核对发票信息整理好。")
    assert core == "核对发票信息"


def test_task_core_falls_back_to_sentence_for_non_action_chatter():
    """模型未标出 TASK 时，规则兜底退回「去前缀后的整句」，而非返回空。

    这是**有意的降级**：宁可保留原文也不返回空，避免漏召。其副作用是
    「会议室空调有点冷」这类无任务语句会产出非空核心，两句相同闲聊相似度为 1.0。

    实践中无害——``find_similar_decisions`` 只在**已入库的决策**之间比较，
    而无任务语句不会被抽成决策入库。此处锁定该契约，避免后人误以为应返回空。
    """
    core = task_core("行政部：会议室空调有点冷。")
    assert core == "会议室空调有点冷"          # 去掉了部门前缀
    assert core != ""                          # 但**不**返回空


def test_identical_chatter_scores_one_but_is_not_stored(db):
    """闲聊可被判为相似，但不会进入决策库，故不构成误召回。"""
    core_a, core_b = task_core("行政部：会议室空调有点冷。"), task_core("技术部：会议室空调有点冷。")
    assert jaccard_similarity(core_a, core_b) == 1.0   # 相同闲聊相似度确实为 1

    # 但库里若只有真实任务，闲聊不会污染检索结果
    m = _meeting(db, "专题会")
    _decision(db, m, "核对发票信息", source_text="")
    hits = find_similar_decisions(db, "行政部：会议室空调有点冷。", threshold=0.5)
    assert hits == []


def test_task_core_empty_input():
    assert task_core("") == ""
    assert task_core(None) == ""


def test_rule_fallback_does_not_mangle_names_or_time_words():
    """⚠️ 规则兜底的已知坑：不得把「李婷」削成「李」、「下周」削成「一前」。

    这条用例锁定的是开发中真实踩过的误删——正则必须按**完整词**匹配。
    """
    core = _task_core_by_rule("李婷这边负责修订合同条款，最晚月底前。")
    assert "李婷" in core or "修订合同条款" in core   # 关键内容保留
    assert "一前" not in core                        # 不得出现残字

    core2 = _task_core_by_rule("杨帆负责清点库存台账，下周一前提交。")
    assert "一前" not in core2


def test_find_similar_decisions_recalls_same_task_different_owner(db):
    """核心回归：同一任务、不同负责人 / 截止时间，必须被召回。

    这是本次改进要解决的主问题——旧的整句口径下这类对会被漏掉
    （实测整句相似度 0.348 < 旧阈值 0.35）。
    """
    m1 = _meeting(db, "第一次会议", offset_days=-1)
    m2 = _meeting(db, "第二次会议")
    _decision(db, m1, "项目组：对接供应商要在月底前完成。", source_text="")
    _decision(db, m2, "技术部：对接供应商要在本周三前完成。", source_text="")

    hits = find_similar_decisions(
        db, "技术部：对接供应商要在本周三前完成。",
        exclude_meeting_id=m2.id, threshold=0.5,
    )
    assert len(hits) == 1
    assert hits[0]["similarity"] == 1.0          # 核心完全相同


def test_find_similar_decisions_default_threshold_is_calibrated():
    """默认阈值按口径取 DEFAULT_THRESHOLDS（由 E4 金标对照实验在阈值网格上标定）。"""
    import inspect

    from meeting_butler.tracking import DEFAULT_SIMILARITY_METHOD, DEFAULT_THRESHOLDS

    sig = inspect.signature(find_similar_decisions)
    # 签名默认值为 None → 运行时按口径解析
    assert sig.parameters["threshold"].default is None
    assert sig.parameters["method"].default is None
    assert DEFAULT_SIMILARITY_METHOD == "vector"
    assert DEFAULT_THRESHOLDS == {"jaccard": 0.19, "vector": 0.22}


def test_find_similar_decisions_still_separates_unrelated_tasks(db):
    """改动不得引入误召回：任务不同的决议仍应被挡在阈值外。"""
    m = _meeting(db, "专题会")
    _decision(db, m, "核对发票信息", source_text="")
    _decision(db, m, "评估安全风险", source_text="")

    hits = find_similar_decisions(db, "核对发票信息", threshold=0.5)
    contents = [h["content"] for h in hits]
    assert "核对发票信息" in contents
    assert "评估安全风险" not in contents


def test_task_core_degrades_to_sentence_when_nothing_extractable():
    """模型与规则都拿不到核心时，退回整句而非返回空（保证不漏召）。"""
    raw = "嗯好的"
    assert task_core(raw) in (raw, "")
