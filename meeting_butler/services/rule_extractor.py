"""抽取与知识层 — 规则抽取（决策要素三要素的兜底路径）。

当大模型超时、未配置密钥或返回不可解析时，规则路径保证链路不中断。
抽取对象为「任务（TASK）—负责人（PERSON）—截止时间（TIME）」三类要素，
对应开题报告 BIO 标注体系的三类标签；当前以关键词触发 + 正则边界 +
黑名单过滤实现，后续可平滑替换为基于 BIO 标注的序列标注模型
（见 ``ElementExtractor`` 抽象与 ``services.extraction``）。
"""
from __future__ import annotations

import re
from datetime import date, timedelta

from ..domain import SegmentPayload

# 触发词：出现任一表示该片段可能包含可执行事项
ACTION_KEYWORDS = [
    "负责", "牵头", "确认", "完成", "提交", "准备", "批准", "同意", "上线",
    "启动", "执行", "落实", "跟进", "审核", "审批", "报备", "协调", "推动",
    "推进", "汇总", "反馈", "排期", "交付", "验收", "答复", "回复", "明确",
]

# 决策类触发词：会议中常见的决议/共识表述（区别于具体待办动词）
DECISION_KEYWORDS = [
    "决定", "决议", "达成一致", "一致同意", "通过了", "拍板", "敲定",
    "定下来", "就这么定", "原则同意", "批准了", "否决",
]

# 负责人抽取模式（按优先级排列，取第一个命中）
# 高优先：带「由/请」的明确指派；低优先：裸「XX负责」，因其最易误抽
# （如「今天负责」会被当成负责人），故排在自述模式之后。
OWNER_PATTERNS = [
    r"由([^，。！？、\s]+?)负责",
    r"由([^，。！？、\s]+?)牵头",
    r"请([^，。！？、\s]+?)负责(?!人)",
    r"请([^，。！？、\s]+?)牵头",
    r"负责人(?:为|是)?[:：]?\s*([^，。！？、\s]{2,4})",
]

# 弱化动作模式：无「由/请」前缀，误抽风险高，仅在前述模式均未命中时兜底
WEAK_OWNER_PATTERNS = [
    r"([^，。！？、\s]+?)负责",
    r"([^，。！？、\s]+?)牵头",
]

# 时间 / 泛称 / 自述代词：出现在「XX负责」位置时并非人名，必须过滤
OWNER_NON_NAME_WORDS = {
    "今天", "明天", "昨天", "本周", "下周", "上午", "下午", "晚上", "现在",
    "目前", "接下来", "后续", "一会", "稍后", "回头", "尽快", "马上",
    "这边", "那边", "对方", "咱们", "你们", "他们", "我们",
    "我来", "我会", "我去", "我这边", "由我", "我", "你", "他", "她",
    "本人", "自己", "咱们这边",
}

# 说话人/自我介绍模式：从「我是市场部的张三」「我叫李四」「我这边由王五跟进」
# 这类自述中识别人名。仅在句首自我介绍语境下生效，避免把「我是说」误抽。
SELF_INTRO_PATTERNS = [
    r"(?:大家好[，,，]?\s*)?我是([^，。！？、\s]{2,4})(?=[，,，。！？、]|$)",
    r"我叫([^，。！？、\s]{2,4})(?=[，,，。！？、]|$)",
    r"我是([^，。！？、\s]{0,6}?部(?:门)?的?)([^，。！？、\s]{2,4})(?=[，,，。！？、]|$)",
]

# 「我是」后接这些词说明不是自我介绍，跳过
SELF_INTRO_STOPWORDS = {
    "说", "想问", "觉得", "认为", "这样", "这个", "那个", "指", "的",
    "负责", "来", "在", "不", "很", "会", "要", "想",
}

# 部门 / 机构后缀：出现时从候选人中剥离，取其后的人名
ORG_SUFFIXES = [
    "负责人", "主管", "总监", "经理", "部长", "总裁", "副总", "总经理",
    "部", "处", "科", "组", "中心", "事业部", "分公司", "办公室",
    "委员会", "团队", "小组",
]

# 非人名黑名单（部门 / 组织 / 泛称），避免误抽为负责人
OWNER_BLACKLIST = {
    "会议", "大家", "我们", "各位", "公司", "部门", "团队", "双方",
    "信息部", "采购部", "财务部", "市场部", "技术部", "人事部", "运营部",
    "该项目", "相关方", "负责人", "各位领导",
}

WEEKDAY_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}


def extract_owner(text: str) -> str:
    """从单句文本抽取负责人；无明确人名时返回 ``未指定``。

    优先级：明确指派（「由陈琳负责」）→ 自我介绍（「我是王坤」）→ 裸动作兜底
    （「王强跟进」）。裸动作模式误抽风险高，放在最后，且过滤时间/泛称词。
    """
    for pattern in OWNER_PATTERNS:
        for m in re.finditer(pattern, text):
            candidate = _clean_owner(m.group(1))
            if candidate:
                return candidate
    intro = extract_speaker_name(text)
    if intro:
        return intro
    for pattern in WEAK_OWNER_PATTERNS:
        for m in re.finditer(pattern, text):
            candidate = _clean_owner(m.group(1))
            if candidate and candidate not in OWNER_NON_NAME_WORDS:
                return candidate
    return "未指定"


def extract_speaker_name(text: str) -> str:
    """从自我介绍语句中识别人名（如「大家好，我是王坤」→ 王坤）。

    仅匹配句首自述语境，并对「我是说…」这类非自述用法做停用词过滤。
    找不到时返回空字符串。
    """
    for pattern in SELF_INTRO_PATTERNS:
        for m in re.finditer(pattern, text or ""):
            candidate = _clean_owner(m.group(m.lastindex))
            if not candidate:
                continue
            if candidate in SELF_INTRO_STOPWORDS:
                continue
            # 过滤「我是说」等非人名（以停用词开头）
            if any(candidate.startswith(w) for w in ("说", "是", "想", "觉", "认")):
                continue
            return candidate
    return ""


def _clean_owner(raw: str) -> str:
    """清洗候选人：剥离部门/职务前缀，校验人名合理性。"""
    name = (raw or "").strip()
    if not name:
        return ""
    # 剥离「请各」「由各位」这类泛称前缀
    for prefix in ("请各", "请各位", "由各", "由各位", "各", "由", "请"):
        if name.startswith(prefix) and len(name) > len(prefix) + 1:
            name = name[len(prefix):]
            break
    # 剥离「采购部负责人」这类部门+职务前缀，保留其后的姓名
    for suffix in ORG_SUFFIXES:
        idx = name.rfind(suffix)
        if idx >= 0:
            tail = name[idx + len(suffix):].strip()
            if 1 < len(tail) <= 4:
                name = tail
            break
    if not (2 <= len(name) <= 4):
        return ""
    if name in OWNER_BLACKLIST or name in OWNER_NON_NAME_WORDS:
        return ""
    if any(word in name for word in ("部", "处", "科", "组", "会", "司", "方", "们", "位", "各", "只", "的",
                                     "我", "你", "他", "她")):
        return ""
    return name


def extract_deadline(text: str, today: date | None = None) -> date | None:
    """从单句文本抽取截止时间。

    支持形式：
    * 星期 + 前/下班前：「周五前」「下周五下班前」「周三之内」（允许中间插入"下班/之内"）；
    * 绝对日期：「8月15日」「8月15号」；
    * 相对天数：「三天内」「5天内」「7个工作日」；
    * 当天/次日：「今天下班前」「明天之内」。
    """
    today = today or date.today()

    # 星期 + （可选 下班/之内/内） + 前
    m = re.search(r"(本周|下周|下下周)?(一|二|三|四|五|六|日|天)(?:下班|之内|内|以前|之前)?前", text)
    if m:
        prefix, wd = m.group(1) or "本周", m.group(2)
        delta = WEEKDAY_MAP[wd] - today.weekday()
        if prefix == "下周":
            delta += 7
        elif prefix == "下下周":
            delta += 14
        if delta < 0:
            delta += 7
        return today + timedelta(days=delta)

    # 绝对日期
    m = re.search(r"(\d{1,2})月(\d{1,2})[日号]", text)
    if m:
        try:
            return date(today.year, int(m.group(1)), int(m.group(2)))
        except ValueError:
            pass

    # 相对天数（阿拉伯数字或中文数字）
    m = re.search(r"(\d{1,2})\s*(?:个)?\s*(?:工作日|天|日)内", text)
    if m:
        return today + timedelta(days=int(m.group(1)))
    m = re.search(r"([一二三四五六七八九十两]+)\s*(?:个)?\s*(?:工作日|天|日)内", text)
    if m:
        return today + timedelta(days=_cn_number(m.group(1)))

    # 今天 / 明天
    if re.search(r"(?:今日|今天)", text):
        return today
    if re.search(r"(?:明日|明天)", text):
        return today + timedelta(days=1)

    # 「月底」「本月底」「这个月底」「下月底」「下个月底」：取该月最后一天。
    # 注意「下月」+「底」与「本月」+「月底」写法不同，故用 `月底|月尾|底` 兜住。
    m = re.search(r"(本月|这个月|下月|下个月|下个)?\s*(?:月底|月尾|底)", text)
    if m:
        prefix = m.group(1) or "本月"
        year, month = today.year, today.month
        if prefix in ("下月", "下个月", "下个"):
            month += 1
            if month > 12:
                year, month = year + 1, 1
        # 该月最后一天 = 下月 1 号往前一天
        nxt = date(year + (1 if month == 12 else 0), 1 if month == 12 else month + 1, 1)
        return nxt - timedelta(days=1)

    # 「本周内」「下周之内」：口语里不点明星期几的周内截止，取**本周最后一天**。
    # 与上面「月底 → 该月最后一天」同一套思路（WEEKDAY_MAP 以周一为 0，
    # 故周日为 6）。此前只认带星期的「本周三前」，裸「本周内」会整条丢掉
    # 期限——会议里「这件事本周内要落地」是高频说法，属真实缺口。
    m = re.search(r"(本周|下周|下下周)\s*(?:内|之内|以内)", text)
    if m:
        prefix = m.group(1)
        delta = 6 - today.weekday()
        if prefix == "下周":
            delta += 7
        elif prefix == "下下周":
            delta += 14
        return today + timedelta(days=delta)

    # 裸星期（无「前」字）：「下周一」「本周三」
    m = re.search(r"(本周|下周|下下周)(一|二|三|四|五|六|日|天)", text)
    if m:
        prefix, wd = m.group(1), m.group(2)
        delta = WEEKDAY_MAP[wd] - today.weekday()
        if prefix == "下周":
            delta += 7
        elif prefix == "下下周":
            delta += 14
        if delta <= 0:
            delta += 7
        return today + timedelta(days=delta)

    return None


_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _cn_number(text: str) -> int:
    """把「一/三/十/十五/二十」等中文数字转为整数。"""
    if text in _CN_DIGITS:
        return _CN_DIGITS[text]
    if "十" in text:
        head, _, tail = text.partition("十")
        tens = _CN_DIGITS.get(head, 1) if head else 1
        ones = _CN_DIGITS.get(tail, 0) if tail else 0
        return tens * 10 + ones
    return 1


def extract_task(text: str) -> str:
    """抽取任务描述：以动宾短语为主，整句作为回退。"""
    cleaned = text.rstrip().rstrip("▍").strip()
    # 去掉说话人前缀（形如「张敏：」）
    cleaned = re.sub(r"^[^：:]{1,8}[：:]\s*", "", cleaned)
    return cleaned or text.strip()


def has_action_signal(text: str) -> bool:
    return any(kw in text for kw in ACTION_KEYWORDS) or any(kw in text for kw in DECISION_KEYWORDS)


def extract_elements(text: str, today: date | None = None) -> dict[str, str]:
    """抽取三要素，返回 ``{TASK, PERSON, TIME}``（对应 BIO 标签语义）。"""
    return {
        "TASK": extract_task(text),
        "PERSON": extract_owner(text),
        "TIME": (extract_deadline(text, today).isoformat()
                 if extract_deadline(text, today) else ""),
    }


def extract_decisions(segments: list[SegmentPayload], today: date | None = None) -> list[dict]:
    """规则路径：逐片段抽取决策与三要素，供上层组装 DecisionPayload。"""
    results: list[dict] = []
    for seg in segments:
        text = seg.text.rstrip().rstrip("▍").strip()
        if not text or not has_action_signal(text):
            continue
        results.append({
            "content": text,
            "source_text": text,
            "task": extract_task(text),
            "owner": extract_owner(text),
            "deadline": extract_deadline(text, today),
            "extractor": "rule",
            "confidence": 0.6,
            "speaker": seg.speaker,
            "source_start_time": seg.start_time,
            "elements": extract_elements(text, today),
        })
    return results
