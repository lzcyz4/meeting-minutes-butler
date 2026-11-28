"""应用层 — 数据安全与合规（敏感度分级 / 可逆脱敏 / 审计留痕）。

对应开题报告「三、研究内容 3. 数据安全与合规设计」与「创新点(2) 可逆脱敏机制」：

* **敏感度判定**：会前标签（会议创建时指定）+ 会中规则（关键词命中）+ 实体识别
  （人名 / 金额 / 手机号 / 身份证 / 公司后缀）三类来源综合判定，产出 L1–L4 分级；
  **只升不降** —— 一旦命中高敏规则即升级，后续内容不会把级别拉低。
* **分级脱敏**：出网（调用云端 API）前按级别处理：
  - L1 公开：原样；
  - L2 内部：仅脱敏强标识（手机号 / 身份证）；
  - L3 敏感：额外脱敏金额 / 企业主体名；**人名默认保留** —— 因为会议纪要的
    核心价值就是「谁负责什么」，脱掉人名会直接摧毁决策归属能力（实测验证）。
    如需连人名一并脱敏，可开启 ``MASK_NAMES=1``（此时归属能力会下降）；
  - L4 机密：**禁止出网**，强制本地推理。
* **可逆映射**：脱敏用占位符（如 ``[人名1]``）替换，映射表留存内网，
  云端返回后原位还原，保证语义可用又不泄露原文。
* **审计留痕**：所有判定与出网动作写入审计日志，满足「全程留痕」要求。
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

from .domain import Meeting

# ---------------------------------------------------------------------------
# 分级标准
# ---------------------------------------------------------------------------

LEVEL_PUBLIC = "L1"
LEVEL_INTERNAL = "L2"
LEVEL_SENSITIVE = "L3"
LEVEL_CONFIDENTIAL = "L4"

LEVEL_ORDER = {LEVEL_PUBLIC: 1, LEVEL_INTERNAL: 2, LEVEL_SENSITIVE: 3, LEVEL_CONFIDENTIAL: 4}
LEVEL_LABELS = {
    LEVEL_PUBLIC: "公开",
    LEVEL_INTERNAL: "内部",
    LEVEL_SENSITIVE: "敏感",
    LEVEL_CONFIDENTIAL: "机密",
}

# 高敏触发词：命中即至少升级到 L3（人事 / 财务 / 法务 / 战略类）
SENSITIVE_KEYWORDS = [
    "工资", "薪酬", "裁员", "解雇", "离职", "股权", "期权", "并购", "收购",
    "融资", "上市", "对赌", "诉讼", "合同", "违约", "赔偿", "税务", "审计",
    "客户名单", "报价", "成本价", "利润", "财报", "身份证", "银行卡", "密码",
    "核心算法", "源代码",
]

# 机密触发词：命中即升级到 L4（禁止出网）
CONFIDENTIAL_KEYWORDS = [
    "绝密", "机密", "仅限", "不得外传", "保密协议", "NDA", "内幕",
]

# 实体正则
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
IDCARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
MONEY_RE = re.compile(r"(?:人民币|￥|¥|\$)?\s*\d[\d,，]*(?:\.\d+)?\s*(?:万元|亿元|万|亿|元)")
ORG_RE = re.compile(r"[\u4e00-\u9fff]{2,10}(?:有限公司|股份有限公司|集团|银行|证券|基金|事务所)")
NAME_RE = re.compile(r"(?:由|请|负责人|经理|总监|主管)\s*([\u4e00-\u9fff]{2,4})")


@dataclass
class ComplianceDecision:
    """一次敏感度判定的结果。"""

    level: str
    reasons: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return LEVEL_LABELS.get(self.level, self.level)

    @property
    def must_stay_local(self) -> bool:
        """L4 机密内容禁止出网，必须本地推理。"""
        return self.level == LEVEL_CONFIDENTIAL


def judge_sensitivity(
    text: str,
    *,
    declared_level: str | None = None,
    current_level: str | None = None,
) -> ComplianceDecision:
    """综合判定敏感度：会前标签 + 会中规则 + 实体识别，**只升不降**。"""
    reasons: list[str] = []
    level = declared_level if declared_level in LEVEL_ORDER else LEVEL_INTERNAL

    if declared_level in LEVEL_ORDER and declared_level != LEVEL_INTERNAL:
        reasons.append(f"会前标签指定为 {LEVEL_LABELS[declared_level]}级")

    for kw in CONFIDENTIAL_KEYWORDS:
        if kw in text:
            level = _raise(level, LEVEL_CONFIDENTIAL)
            reasons.append(f"命中机密词「{kw}」")
            break

    for kw in SENSITIVE_KEYWORDS:
        if kw in text:
            level = _raise(level, LEVEL_SENSITIVE)
            reasons.append(f"命中敏感词「{kw}」")
            break

    if IDCARD_RE.search(text) or PHONE_RE.search(text):
        level = _raise(level, LEVEL_SENSITIVE)
        reasons.append("识别到身份证/手机号")
    if MONEY_RE.search(text):
        level = _raise(level, LEVEL_SENSITIVE)
        reasons.append("识别到金额")
    if ORG_RE.search(text):
        level = _raise(level, LEVEL_INTERNAL)
        reasons.append("识别到企业主体名称")

    # 只升不降：不低于当前已判定级别
    if current_level in LEVEL_ORDER:
        level = _raise(level, current_level)

    return ComplianceDecision(level=level, reasons=reasons)


def _raise(level: str, target: str) -> str:
    return target if LEVEL_ORDER.get(target, 0) > LEVEL_ORDER.get(level, 0) else level


# ---------------------------------------------------------------------------
# 可逆脱敏
# ---------------------------------------------------------------------------

class Masker:
    """可逆脱敏器：把敏感实体替换为占位符，并保留映射以便还原。

    同一实体在多次出现时复用同一占位符，保证云端看到的上下文一致
    （否则模型会把同一人当成不同人）。
    """

    def __init__(self) -> None:
        self._forward: dict[str, str] = {}   # 原文 → 占位符
        self._reverse: dict[str, str] = {}   # 占位符 → 原文
        self._counters: dict[str, int] = {}

    def _placeholder(self, kind: str, original: str) -> str:
        if original in self._forward:
            return self._forward[original]
        self._counters[kind] = self._counters.get(kind, 0) + 1
        token = f"[{kind}{self._counters[kind]}]"
        self._forward[original] = token
        self._reverse[token] = original
        return token

    def mask(self, text: str, level: str) -> str:
        """按级别脱敏文本。L1 原样返回。

        人名默认保留（``MASK_NAMES=0``），因为脱掉人名会摧毁决策归属；
        仅在显式开启 ``MASK_NAMES=1`` 时才脱人名。
        """
        import os

        if level == LEVEL_PUBLIC:
            return text
        out = text
        # 所有级别都脱敏强标识
        out = PHONE_RE.sub(lambda m: self._placeholder("手机号", m.group(0)), out)
        out = IDCARD_RE.sub(lambda m: self._placeholder("身份证", m.group(0)), out)
        if LEVEL_ORDER.get(level, 0) >= 3:
            out = ORG_RE.sub(lambda m: self._placeholder("公司", m.group(0)), out)
            out = MONEY_RE.sub(lambda m: self._placeholder("金额", m.group(0)), out)
            if os.getenv("MASK_NAMES", "0") == "1":
                out = NAME_RE.sub(
                    lambda m: m.group(0).replace(m.group(1), self._placeholder("人名", m.group(1))),
                    out,
                )
        return out

    def restore(self, text: str) -> str:
        """把占位符还原为原文（云端返回后调用）。"""
        out = text or ""
        for token, original in self._reverse.items():
            out = out.replace(token, original)
        return out

    @property
    def mapping(self) -> dict[str, str]:
        """占位符 → 原文的映射（仅存内网，不随数据出网）。"""
        return dict(self._reverse)

    @property
    def mapping_size(self) -> int:
        return len(self._reverse)


# ---------------------------------------------------------------------------
# 审计留痕（进程内环形缓冲；同时可落库）
# ---------------------------------------------------------------------------

_AUDIT_LOCK = threading.Lock()
_AUDIT_LOG: list[dict] = []
_AUDIT_LIMIT = 500


def record_audit(event: str, detail: str, *, level: str = "", extra: dict | None = None) -> None:
    """记录一条审计事件（判定 / 脱敏 / 出网 / 降级）。"""
    from datetime import datetime

    entry = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        "detail": detail,
        "level": level,
    }
    if extra:
        entry.update(extra)
    with _AUDIT_LOCK:
        _AUDIT_LOG.append(entry)
        if len(_AUDIT_LOG) > _AUDIT_LIMIT:
            del _AUDIT_LOG[: len(_AUDIT_LOG) - _AUDIT_LIMIT]


def audit_log() -> list[dict]:
    """返回当前审计日志（按时间正序）。"""
    with _AUDIT_LOCK:
        return list(_AUDIT_LOG)


def clear_audit() -> None:
    with _AUDIT_LOCK:
        _AUDIT_LOG.clear()


# ---------------------------------------------------------------------------
# 会议级入口
# ---------------------------------------------------------------------------

def meeting_level(meeting: Meeting | None) -> str:
    """读取会议已记录的敏感度级别。"""
    if meeting is None:
        return LEVEL_INTERNAL
    level = getattr(meeting, "sensitivity_level", None) or LEVEL_INTERNAL
    return level if level in LEVEL_ORDER else LEVEL_INTERNAL


def escalate_meeting_level(meeting: Meeting, text: str) -> ComplianceDecision:
    """对会议内容做增量判定并按需升级会议级别（只升不降），写审计。"""
    decision = judge_sensitivity(text, current_level=meeting_level(meeting))
    if LEVEL_ORDER[decision.level] > LEVEL_ORDER[meeting_level(meeting)]:
        meeting.sensitivity_level = decision.level
        record_audit(
            "敏感度升级",
            f"会议 #{meeting.id} 级别升至 {decision.label}：{'；'.join(decision.reasons) or '综合判定'}",
            level=decision.level,
        )
    return decision
