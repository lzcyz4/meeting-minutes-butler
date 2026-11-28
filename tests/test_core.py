"""会议纪要管家 — 分层模块单元测试（v2.0 重构后）。

覆盖开题报告要求验证的关键逻辑，全部为**纯函数/离线**测试，不依赖讯飞网络与密钥：

* 接入层：时间戳格式化、音频时长估算、文本有效性判定
* 流式处理层：RTASR 帧解析（partial / final 双态）、三级降级 JSON 解析
* 抽取与知识层：决策要素三要素抽取（负责人 / 截止时间）、相似度、状态派生
* 应用层：双角色权限模型
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import date, timedelta

from meeting_butler import (
    DemoIntelligenceService,
    DemoSpeechService,
    SegmentPayload,
    XunfeiRealtimeSpeechService,
    can_confirm,
    can_edit,
    effective_status,
    extract_deadline,
    extract_decisions,
    extract_elements,
    extract_owner,
    format_timestamp_ms,
    has_action_signal,
    has_meaningful_text,
    is_overdue,
    jaccard_similarity,
    login_user,
    logout_user,
    parse_json_lenient,
)


# ---------------------------------------------------------------------------
# 接入层
# ---------------------------------------------------------------------------

def test_format_timestamp_ms():
    assert format_timestamp_ms(0) == "00:00"
    assert format_timestamp_ms(65000) == "01:05"
    assert format_timestamp_ms(342000) == "05:42"


def test_has_meaningful_text():
    assert has_meaningful_text("你好世界") is True
    assert has_meaningful_text("abc123") is True
    assert has_meaningful_text("。") is False
    assert has_meaningful_text("   ") is False
    assert has_meaningful_text("") is False


# ---------------------------------------------------------------------------
# 流式处理层：RTASR 帧解析
# ---------------------------------------------------------------------------

def test_extract_text_final():
    frame = '{"cn":{"st":{"bg":1630,"ed":3500,"type":"0","rt":[{"ws":[{"cw":[{"w":"你好"}]},{"cw":[{"w":"世界"}]}]}]}}}'
    text, bg, ed, seg_type = XunfeiRealtimeSpeechService._extract_text(frame)
    assert text == "你好世界"
    assert bg == 1630 and ed == 3500
    assert seg_type == "0"


def test_extract_text_partial():
    frame = '{"cn":{"st":{"bg":1630,"ed":3500,"type":"1","rt":[{"ws":[{"cw":[{"w":"在"}]}]}]}}}'
    text, _, _, seg_type = XunfeiRealtimeSpeechService._extract_text(frame)
    assert text == "在"
    assert seg_type == "1"


def test_extract_text_empty_rt():
    frame = '{"cn":{"st":{"bg":0,"ed":0,"type":"1","rt":[]}}}'
    text, _, _, seg_type = XunfeiRealtimeSpeechService._extract_text(frame)
    assert text == ""
    assert seg_type == "1"


def test_segment_payload_partial_flag():
    """partial / final 双态判定：无结束时间或带光标符即为 partial。"""
    from meeting_butler import SegmentPayload
    assert SegmentPayload("00:01", "", "识别中", "").is_partial is True
    assert SegmentPayload("00:01", "", "识别中 ▍", "").is_partial is True
    assert SegmentPayload("00:01", "00:05", "已锁定", "").is_final is True


# ---------------------------------------------------------------------------
# 流式处理层：三级降级 JSON 解析
# ---------------------------------------------------------------------------

def test_parse_json_level1_standard():
    assert parse_json_lenient('{"summary":"ok","decisions":[]}') == {"summary": "ok", "decisions": []}


def test_parse_json_level2_fence_and_bare_key():
    """二级降级：围栏代码块 + 未加引号的键。"""
    raw = '```json\n{摘要:"ok", decisions:[]}\n```'
    assert parse_json_lenient(raw) == {"summary": "ok", "decisions": []}


def test_parse_json_level2_single_quotes():
    """二级降级：单引号字符串（非严格 JSON）。"""
    raw = "{'摘要':'ok','决策':[]}"
    assert parse_json_lenient(raw) == {"summary": "ok", "decisions": []}


def test_parse_json_level2_trailing_comma():
    raw = '{"summary":"ok","decisions":[{"content":"a",},],}'
    data = parse_json_lenient(raw)
    assert data["summary"] == "ok"
    assert data["decisions"][0]["content"] == "a"


def test_parse_json_unwraps_single_element_list():
    assert parse_json_lenient('[{"summary":"单元素"}]') == {"summary": "单元素"}


# ---------------------------------------------------------------------------
# 抽取与知识层：三要素抽取
# ---------------------------------------------------------------------------

def test_extract_owner_prefers_real_name():
    assert extract_owner("由采购部负责人陈琳牵头，周五下班前给我书面确认") == "陈琳"
    assert extract_owner("张敏负责订单模块联调") == "张敏"


def test_extract_owner_rejects_non_person():
    """非人名词（泛称/部门）不得被抽为负责人。"""
    assert extract_owner("请各负责人只汇报需要管理层决策的事项") == "未指定"
    assert extract_owner("各级部门要跟进落实") == "未指定"
    assert extract_owner("由信息部同步准备灰度发布预案") == "未指定"


def test_extract_deadline_weekday():
    today = date(2026, 10, 1)  # 周四
    assert extract_deadline("周五下班前给我书面确认", today) == date(2026, 10, 2)
    assert extract_deadline("下周一前答复", today) == date(2026, 10, 5)


def test_extract_deadline_absolute_and_relative():
    today = date(2026, 10, 1)
    assert extract_deadline("8月15日上线", today) == date(2026, 8, 15)
    assert extract_deadline("三天内答复", today) == date(2026, 10, 4)
    assert extract_deadline("5个工作日内提交", today) == date(2026, 10, 6)


def test_extract_deadline_week_without_weekday():
    """「本周内」这类不点明星期的周内截止：取该周最后一天（周日）。

    此前只认带星期的「本周三前」，裸「本周内」返回 None——会议里
    「这件事本周内要落地」是高频说法，会整条丢掉期限。
    """
    today = date(2026, 10, 1)  # 周四
    assert extract_deadline("本周内要落地", today) == date(2026, 10, 4)
    assert extract_deadline("下周之内给答复", today) == date(2026, 10, 11)
    assert extract_deadline("下下周以内完成", today) == date(2026, 10, 18)
    # 带星期的写法不能被新分支截走：周五前 → 10-02，而不是本周最后一天 10-04
    assert extract_deadline("本周五前提交", today) == date(2026, 10, 2)


def test_extract_deadline_absent():
    assert extract_deadline("核心订单模块已经完成联调", date(2026, 10, 1)) is None


def test_extract_elements_labels():
    """三要素返回 TASK / PERSON / TIME 三类标签（对应 BIO 标注体系）。"""
    elements = extract_elements("由陈琳负责周五前提交书面确认", date(2026, 10, 1))
    assert set(elements.keys()) == {"TASK", "PERSON", "TIME"}
    assert elements["PERSON"] == "陈琳"
    assert "周五" in elements["TASK"] or elements["TIME"] == "2026-10-02"


def test_has_action_signal():
    assert has_action_signal("采购部负责供应商确认") is True
    assert has_action_signal("今天天气不错") is False


def test_has_action_signal_decision_words():
    """决策类关键词（决定/一致同意/通过）也应触发抽取。"""
    assert has_action_signal("我们决定本次改版走 A 方案") is True
    assert has_action_signal("会议一致同意由王强牵头推进") is True


def test_rule_extract_decisions_vs_lecture():
    """规则路径：会议决议能抽出，课堂/闲聊类不应误抽。"""
    hits = extract_decisions([SegmentPayload(
        "00:01", "00:05", "会议一致同意由陈琳负责采购部供应商资质确认，三天内完成")])
    assert len(hits) == 1
    assert hits[0]["owner"] == "陈琳"

    misses = extract_decisions([SegmentPayload(
        "00:01", "00:05", "大家好，我是王坤，欢迎大家来到我们的课堂学习")])
    assert misses == []


# ---------------------------------------------------------------------------
# 抽取与知识层：说话人识别与负责人归属
# ---------------------------------------------------------------------------

def test_extract_speaker_name_intro():
    """自我介绍句应能识别人名。"""
    from meeting_butler import extract_speaker_name
    assert extract_speaker_name("大家好，我是王坤，欢迎大家来到我们的课堂学习") == "王坤"
    assert extract_speaker_name("我叫李四") == "李四"
    assert extract_speaker_name("我是市场部的张三，今天负责汇报") == "张三"


def test_extract_speaker_name_rejects_non_intro():
    """「我是说…」「我觉得…」等非自我介绍不得被当成人名。"""
    from meeting_butler import extract_speaker_name
    assert extract_speaker_name("我是说，这个方案还要再讨论") == ""
    assert extract_speaker_name("我觉得这样不太合适") == ""
    assert extract_speaker_name("大家好") == ""


def test_extract_owner_self_intro_and_time_guard():
    """负责人抽取：自我介绍可作依据；时间词（今天/接下来）不得被误抽。"""
    assert extract_owner("大家好，我是王坤，欢迎来到课堂") == "王坤"
    assert extract_owner("今天负责整理会议纪要") == "未指定"
    assert extract_owner("接下来负责这件事") == "未指定"


def test_speaker_propagation_to_decision():
    """说话人归属传播：自我介绍后，后续片段的 speaker 一致，决策可溯源。"""
    from meeting_butler.services.extraction import RuleElementExtractor
    segs = [
        SegmentPayload("00:01", "00:04", "大家好，我是王坤", "", "王坤"),
        SegmentPayload("00:05", "00:09", "今天分享的主题是高效会议", "", "王坤"),
        SegmentPayload("00:10", "00:14", "这次改版由陈琳负责，下周五前完成", "", "王坤"),
    ]
    decisions = RuleElementExtractor().extract(segs)
    assert len(decisions) == 1
    assert decisions[0].owner == "陈琳"
    assert decisions[0].speaker == "王坤"


def test_infer_speaker_helper():
    from meeting_butler.services.asr import infer_speaker
    assert infer_speaker("我是王坤") == "王坤"
    assert infer_speaker("天气不错") == ""


def test_parse_deadline_natural_language():
    """模型返回自然语言日期（下周五前 / 三天内）也应能解析为 date。"""
    from meeting_butler import parse_deadline
    from datetime import date as _d
    assert parse_deadline("2026-10-09") == _d(2026, 10, 9)
    assert parse_deadline("下周五前") is not None
    assert parse_deadline("三天内") is not None
    assert parse_deadline("") is None
    assert parse_deadline("没有说日期") is None


def test_llm_infer_owner_self_assume():
    """模型未给负责人时：优先按原文抽「由X负责」；自述承担则归发言人。"""
    from meeting_butler.services.llm import _infer_owner
    assert _infer_owner("推进上线", "由陈琳负责上线", "王坤") == "陈琳"
    assert _infer_owner("我来负责整理报告", "我来负责整理报告", "王坤") == "王坤"
    assert _infer_owner("继续观察", "继续观察", "SPK-0") == "未指定"
    assert _infer_owner("继续观察", "继续观察", "王坤") == "未指定"


# ---------------------------------------------------------------------------
# 流式处理层：星火大模型容错（错误结构解析与模型回退）
# ---------------------------------------------------------------------------

def test_llm_extract_error_nested_and_flat():
    """星火错误信息有两种结构：error.{code,message} 与顶层 code/message。"""
    from meeting_butler.services.llm import XunfeiIntelligenceService as S

    assert S._extract_error({"error": {"code": "11200", "message": "AppIdNoAuthError"}}) == \
        ("11200", "AppIdNoAuthError")
    assert S._extract_error({"code": 10110, "message": "余额不足"}) == ("10110", "余额不足")
    assert S._extract_error({"choices": []}) == ("", "")


def test_llm_model_candidates_order_and_env(monkeypatch):
    """候选模型：优先已命中模型 → 环境变量配置 → 内置候选，且不重复。"""
    from meeting_butler.services.llm import XunfeiIntelligenceService as S

    monkeypatch.setattr(S, "_resolved_model", None)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    order = S._model_candidates()
    assert order[0] == "4.0Ultra"
    assert "lite" in order

    monkeypatch.setenv("LLM_PROVIDER", "max-32k")
    order2 = S._model_candidates()
    assert order2[0] == "max-32k"
    assert len(order2) == len(set(order2))

    monkeypatch.setattr(S, "_resolved_model", "lite")
    assert S._model_candidates()[0] == "lite"


def test_llm_model_error_hint():
    from meeting_butler.services.llm import XunfeiIntelligenceService as S
    hint = S._model_error_hint("AppIdNoAuthError (sid: xxx)")
    assert "开通" in hint or "LLM_PROVIDER" in hint
    assert S._model_error_hint("rate limit") == ""


# ---------------------------------------------------------------------------
# 抽取与知识层：状态派生与相似度
# ---------------------------------------------------------------------------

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

    future = _FakeAction("进行中", date.today() + timedelta(days=3))
    assert is_overdue(future) is False
    assert effective_status(future) == "进行中"


def test_jaccard_similarity():
    high = jaccard_similarity("供应商主数据专项清洗", "供应商主数据清洗与确认")
    low = jaccard_similarity("供应商主数据专项清洗", "市场推广预算审批")
    assert high > low
    assert 0.0 <= low <= 1.0


# ---------------------------------------------------------------------------
# 演示服务与权限
# ---------------------------------------------------------------------------

def test_demo_services_offline():
    segments = DemoSpeechService().transcribe(None)
    assert len(segments) >= 4
    summary, decisions = DemoIntelligenceService().analyze(segments)
    assert summary
    assert len(decisions) == 3
    assert all(d.owner for d in decisions)


def test_role_permissions():
    """秘书可编辑不可确认；高管可确认不可编辑。"""
    logout_user()
    assert can_edit() is False and can_confirm() is False

    assert login_user("sec", "sec123") is not None
    assert can_edit() is True and can_confirm() is False

    assert login_user("exec", "exec123") is not None
    assert can_edit() is False and can_confirm() is True

    assert login_user("sec", "wrong") is None
    assert can_confirm() is True  # 失败登录不改变既有会话（仍是 exec）
    logout_user()
    assert can_edit() is False and can_confirm() is False


# ---------------------------------------------------------------------------
# 包门面完整性（防止 __all__ 与导入区漂移）
# ---------------------------------------------------------------------------

def _unresolvable(module) -> list[str]:
    return [name for name in module.__all__ if not hasattr(module, name)]


def test_facade_all_names_resolve():
    """三个门面的 ``__all__`` 每一项都必须能取到符号，且无重复。

    这条断言存在的理由：``__all__`` 是本项目的公开 API 契约，也是交付文档
    中列出的验证项之一。导入区新增符号后忘记同步 ``__all__``，功能上不会报错
    （直接 `from pkg import X` 仍然可用），但会让「公开 API」与文档失准——
    实测就发生过一次（说话人分离的 30 个符号已导入却未列入 ``__all__``）。
    """
    import meeting_butler
    import meeting_butler.annotation
    import meeting_butler.diarization

    for module in (meeting_butler, meeting_butler.diarization):
        assert _unresolvable(module) == [], f"{module.__name__}.__all__ 存在无法解析的符号"
        assert len(set(module.__all__)) == len(module.__all__), f"{module.__name__}.__all__ 存在重复项"

    # annotation 的惰性符号需要 torch，按 _LAZY 名单跳过（其余必须可解析）
    lazy = set(getattr(meeting_butler.annotation, "_LAZY", {}))
    unresolved = [
        n for n in meeting_butler.annotation.__all__
        if n not in lazy and not hasattr(meeting_butler.annotation, n)
    ]
    assert unresolved == []
    assert len(set(meeting_butler.annotation.__all__)) == len(meeting_butler.annotation.__all__)


def test_facade_reexports_diarization_and_comparison_symbols():
    """主线能力的符号必须在顶层门面可见——说话人分离与对比实验都曾在此漂移。"""
    import meeting_butler

    for name in (
        "StreamDiarization", "SpeakerDiarizer", "DiarizationConfig",
        "build_stream_diarization", "compute_der", "speaker_purity",
        "diarization_snapshot", "rename_speaker",
        "slot_pools", "render_transcript", "segments_to_payloads",
    ):
        assert name in meeting_butler.__all__, f"{name} 未列入 meeting_butler.__all__"
        assert hasattr(meeting_butler, name), f"{name} 无法从 meeting_butler 取到"
