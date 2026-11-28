"""BIO 标注规范 — 决策要素三实体的边界与完整性定义。

开题报告要求「设计面向会议场景的标注规范，以 BIO 体系标注
'任务—负责人—截止时间'三要素并构建标注语料」。本模块把规范固化为
**可执行的代码**，而不是只写在文档里：任何标注序列都能被
:func:`validate_bio_sequence` 校验，任何 (文本, 实体跨度) 都能被
:func:`build_tag_sequence` 编译为合规的 BIO 序列。

标签体系
--------
BIO 三段式，实体类型大写，用连字符连接：:

    O           非实体
    B-TASK      任务实体首部
    I-TASK      任务实体内部
    B-PERSON    负责人实体首部
    I-PERSON    负责人实体内部
    B-TIME      截止时间实体首部
    I-TIME      截止时间实体内部

共 7 个标签。之所以采用「BIO 而非 BIOES」，是因为三实体在会议口语中
多为**连续短片段**（「下周五前」5 字、「陈琳」2 字），单字实体与多字
实体边界清晰，BIO 已足够且标注成本更低——这是本课题的取舍，记录于此
以便复现。

标注规范要点
------------
1. **以字符为最小标注单位**（``char`` 级），不做分词。原因：中文会议口语
   含大量未登录词与口语化缩略（「下周五」「采购那边」），分词错误会直接
   污染标注边界；字符级标注对分词边界不敏感，也与报告「中文分词边界模糊」
   的问题设定一致。
2. **TASK 的边界 = 动作核心 + 必要宾语**，不包含修饰性时间/人称成分
   （它们分别归 TIME / PERSON）。例：「陈琳负责**整理采购清单**，下周五前提交」
   中 TASK 为「整理采购清单」而非整句。
3. **PERSON 必须是有名有姓的自然人**，部门 / 职务 / 泛称（「信息部」
   「负责人」「大家」）不标注为 PERSON，与规则路径的黑名单语义一致。
4. **TIME 归一化到原文表面形式即可**（「下周五前」就标「下周五前」），
   不在标注阶段做日期换算——换算属于后处理，混入标注会引入标注者
   主观误差（同一个「下周五」不同人不同理解）。
5. **多实体允许重叠不同类型**：同句可同时含 TASK / PERSON / TIME，
   但**同类型实体不嵌套**（不允许 B-TASK 内再出现 B-TASK）。
6. **无法判定则一律标 O**，规范明确「宁漏不错」：抽取模型的下游是
   人工确认环节，漏标可由人工补录，错标则会污染确认队列。
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 标签体系
# ---------------------------------------------------------------------------

ELEMENT_ENTITY_TYPES = ("TASK", "PERSON", "TIME")

ENTITY_LABELS = {
    "TASK": "任务",
    "PERSON": "负责人",
    "TIME": "截止时间",
}

_NEUTRAL = "O"

#: 全部合法 BIO 标签（共 7 个）
BIO_TAGS: tuple[str, ...] = (_NEUTRAL,) + tuple(
    f"{prefix}-{etype}"
    for etype in ELEMENT_ENTITY_TYPES
    for prefix in ("B", "I")
)

#: 标签 → 编号（模型输出层维度以此为准）
LABEL2ID: dict[str, int] = {tag: i for i, tag in enumerate(BIO_TAGS)}

#: 编号 → 标签
ID2LABEL: dict[int, str] = {i: tag for tag, i in LABEL2ID.items()}

VALID_BIO_TAGS = frozenset(BIO_TAGS)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Span:
    """一个实体跨度（字符下标，左闭右开）。"""

    start: int
    end: int
    entity: str

    def __post_init__(self) -> None:
        if self.entity not in ELEMENT_ENTITY_TYPES:
            raise ValueError(f"未知实体类型：{self.entity!r}，应为 {ELEMENT_ENTITY_TYPES}")
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"非法跨度：start={self.start}, end={self.end}（需满足 0 <= start < end）")


@dataclass
class TaggedSample:
    """一条标注样本：原文 + 字符级 BIO 标签 + 实体跨度（便于人工校对）。"""

    text: str
    tags: list[str]
    spans: list[Span] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.text) != len(self.tags):
            raise ValueError(
                f"文本长度 {len(self.text)} 与标签长度 {len(self.tags)} 不一致"
            )

    @property
    def elements(self) -> dict[str, str]:
        """解出三要素的表面文本（缺失为 ``""``）。"""
        return spans_to_elements(self.text, self.spans)

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "tags": self.tags,
            "spans": [[s.start, s.end, s.entity] for s in self.spans],
            **({"meta": self.meta} if self.meta else {}),
        }

    @classmethod
    def from_json(cls, payload: dict) -> "TaggedSample":
        text = payload["text"]
        spans = [Span(int(a), int(b), str(c)) for a, b, c in payload.get("spans", [])]
        tags = list(payload.get("tags") or build_tag_sequence(text, spans))
        return cls(text=text, tags=tags, spans=spans, meta=dict(payload.get("meta") or {}))


# ---------------------------------------------------------------------------
# 编译：实体跨度 → BIO 序列
# ---------------------------------------------------------------------------

def build_tag_sequence(text: str, spans: list[Span]) -> list[str]:
    """把实体跨度编译为字符级 BIO 标签序列。

    校验：跨度不越界、互不重叠、同类型不嵌套。冲突时抛 ``ValueError``，
    由调用方（标注工具 / 语料导入）修正，绝不静默吞掉。
    """
    tags = [_NEUTRAL] * len(text)
    ordered = sorted(spans, key=lambda s: (s.start, s.end))

    last_end = -1
    for span in ordered:
        if span.start < last_end:
            raise ValueError(
                f"实体跨度重叠：{(span.start, span.end, span.entity)} 与前一个跨度冲突"
            )
        if span.end > len(text):
            raise ValueError(f"实体跨出文本边界：{span} 超出长度 {len(text)}")
        last_end = span.end

    for span in ordered:
        for i in range(span.start, span.end):
            tags[i] = f"{'B' if i == span.start else 'I'}-{span.entity}"
    return tags


# ---------------------------------------------------------------------------
# 解码：BIO 序列 → 实体跨度
# ---------------------------------------------------------------------------

def decode_bio(tags: list[str]) -> list[Span]:
    """把 BIO 标签序列解码为实体跨度。

    容错策略（评测与模型推理都必须走这里，保证口径统一）：

    * ``I-X`` 出现在 ``O`` 或 ``B-Y``（Y≠X）之后时，视为一个新的实体首部
      （降级为 ``B-X``）——这是序列标注模型最常见的非法转移，硬丢弃会让
      召回虚低；
    * 长度不为 2 的标签、类型不属于三实体的标签，一律按 ``O`` 处理。

    非法转移次数可通过 :func:`is_well_formed` 单独统计，用于报告「标注
    一致率」，不在此处丢弃信息。
    """
    spans: list[Span] = []
    current_type: str | None = None
    start = 0

    for index, raw in enumerate(tags):
        entity, is_begin = _parse_tag(raw)
        if entity is None:
            if current_type is not None:
                spans.append(Span(start, index, current_type))
                current_type = None
            continue

        if is_begin or entity != current_type:
            if current_type is not None:
                spans.append(Span(start, index, current_type))
            current_type = entity
            start = index

    if current_type is not None:
        spans.append(Span(start, len(tags), current_type))
    return spans


def _parse_tag(raw: str) -> tuple[str | None, bool]:
    """解析单个标签，返回 ``(实体类型, 是否 B 前缀)``；非法返回 ``(None, False)``。

    合法形式为 ``O`` 或 ``{B|I}-{TASK|PERSON|TIME}``，长度 6 或 8。
    """
    if not isinstance(raw, str) or not raw:
        return None, False
    if raw == _NEUTRAL:
        return None, False
    prefix, sep, entity = raw.partition("-")
    if not sep or entity not in ELEMENT_ENTITY_TYPES:
        return None, False
    if prefix == "B":
        return entity, True
    if prefix == "I":
        return entity, False
    return None, False


def spans_to_elements(text: str, spans: list[Span]) -> dict[str, str]:
    """由跨度解出 ``{TASK, PERSON, TIME}`` 的表面文本；缺失为空串。

    同类型多实体时，TASK 取首个、PERSON 取全部并合并（会议中一任务可多
    负责人）、TIME 取最后一个（口语中后出现的时间通常是修正后的最终期限）。
    """
    out: dict[str, str] = {etype: "" for etype in ELEMENT_ENTITY_TYPES}
    for etype in ELEMENT_ENTITY_TYPES:
        pieces = [text[s.start:s.end] for s in spans if s.entity == etype]
        if not pieces:
            continue
        if etype == "TASK":
            out[etype] = pieces[0]
        elif etype == "PERSON":
            out[etype] = "、".join(dict.fromkeys(pieces))
        else:
            out[etype] = pieces[-1]
    return out


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------

def validate_bio_sequence(tags: list[str]) -> list[str]:
    """校验标签序列，返回问题列表（空列表表示合规）。

    用于语料导入时的质量门禁与标注一致性统计。
    """
    problems: list[str] = []
    previous: str | None = None
    for index, raw in enumerate(tags):
        if raw not in VALID_BIO_TAGS:
            problems.append(f"位置 {index} 非法标签 {raw!r}")
            previous = None
            continue
        entity, is_begin = _parse_tag(raw)
        if entity is None:
            previous = None
            continue
        if not is_begin:
            prev_entity, _ = _parse_tag(previous) if previous else (None, False)
            if prev_entity != entity:
                problems.append(
                    f"位置 {index} 出现孤立 I-{entity}（前一标签为 {previous!r}），"
                    f"应改写为 B-{entity} 或 O"
                )
        previous = raw
    return problems


def is_well_formed(tags: list[str]) -> bool:
    """标签序列是否完全合规（无非法转移）。"""
    return not validate_bio_sequence(tags)


def label_counts(tags: list[str]) -> dict[str, int]:
    """统计各标签出现次数（用于语料分布报告）。"""
    counts = {tag: 0 for tag in BIO_TAGS}
    for raw in tags:
        if raw in counts:
            counts[raw] += 1
    return counts


def entity_counts(tags: list[str]) -> dict[str, int]:
    """统计各实体类型的完整实体数（按 B 前缀计数）。"""
    counts = {etype: 0 for etype in ELEMENT_ENTITY_TYPES}
    for span in decode_bio(tags):
        counts[span.entity] += 1
    return counts


__all__ = [
    "BIO_TAGS",
    "ELEMENT_ENTITY_TYPES",
    "ENTITY_LABELS",
    "LABEL2ID",
    "ID2LABEL",
    "VALID_BIO_TAGS",
    "Span",
    "TaggedSample",
    "build_tag_sequence",
    "decode_bio",
    "spans_to_elements",
    "validate_bio_sequence",
    "is_well_formed",
    "label_counts",
    "entity_counts",
]
