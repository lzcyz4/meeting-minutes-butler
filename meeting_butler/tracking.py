"""抽取与知识层 — 决策知识库与跨会议追踪。

对应开题报告研究内容 3「跨会议追踪与决策知识库」：

* **检索**：按责任人、关键词、时间范围查询历史决议与待办；
* **溯源**：由待办 → 决策 → 来源片段 → 说话人逐级回溯，给出原文依据；
* **进度回顾**：在后续会议开始时，自动汇总上一次会议待办的执行进度
  （完成 / 进行中 / 逾期）与未闭环事项，形成"上次会议回顾"；
* **相似匹配**：以「任务核心」为比较对象，提供**向量检索**（TF-IDF 向量空间 +
  余弦相似度，默认口径）与词袋 Jaccard 两条路径，找出跨会议重复 / 冲突议题。

关于相似匹配的方法口径（2026-10-13 落地向量检索）
-------------------------------------------------
开题报告要求「结合**向量检索**实现决议内容的相似匹配与结论溯源」，本模块据此实现
:class:`VectorIndex`（TF-IDF 向量空间模型 + 余弦相似度，**纯标准库、离线可运行**，
不引入嵌入模型与额外依赖）：

* **特征**：与词袋口径同源（连续汉字整串 + 二字组），使两种方法可在同一特征空间上对照；
* **加权**：`(1 + log tf) × idf`，L2 归一化后取点积即余弦相似度。IDF 自动压低
  「工作 / 事项 / 内容」这类通用词的权重——这正是词袋口径下 `_CN_STOPWORDS`
  词表失效后遗留问题的**原理性解法**，无需维护停用词表；
* **可替换后端**：:func:`find_similar_decisions` 的 `embedding_fn` 参数预留语义嵌入接缝，
  传入句向量函数（如安装 `sentence-transformers` 后接入 BGE 类中文模型）即改走语义余弦，
  检索入口与排序逻辑不变；不传则走 TF-IDF。

词袋 Jaccard 保留为对照口径与低配回退（`method="jaccard"`）。两种口径在落盘金标集上的
对照实验见 `evaluation/similarity_comparison.py`（实验矩阵 E4）。

### 为什么比较的是「任务核心」而不是整句（2026-10-13 金标集复测）

早先直接对整句求相似度时漏召明显：在**落盘金标集**（`evaluation/similarity_gold.json`，
150 对）上，整句 Jaccard 的最优 F1 只有 **0.704**。根因是**整句的并集被非语义成分
撑大**——同一件事在不同会议里的表述差异集中在**负责人、截止时间、说话人前缀**上，
而这些恰恰是跨会议追踪时必然变化的字段：

    项目组：对接供应商要在月底前完成。
    技术部：对接供应商要在本周三前完成。

两句任务完全相同（均「对接供应商」），整句相似度仅 0.348——**卡在阈值下方，被漏掉**。
这类「任务同、要素异」的对，正是跨会议追踪最该命中的对象。

改为在**任务核心**上比较后，同一金标集上 Jaccard 的最优 F1 由 0.704 提升到 **0.825**，
换成 TF-IDF 向量口径后为 **0.833**（对照实验见本节末 E4）。⚠️ 该提升**只在 BIO 模型
可用时成立**：若退化为规则兜底，核心口径反而略低于整句（F1 0.649 vs 0.704）。

任务核心的获取走**两级降级**（与项目既有「来源可辨识」原则一致）：

1. **BIO 序列标注模型**（主路径）：复用 `annotation` 子包的 `BioElementExtractor`，
   取 `DecisionPayload.task` 字段——它本就是模型标注出的 TASK 跨度，天然不含
   责任人 / 时间 / 前缀噪声；
2. **规则兜底**（模型不可用或未标出 TASK 时）：用 `_task_core` 以正则剥离
   说话人前缀、时间短语与人名标记，尽力逼近任务核心；仍失败则退回整句。

> 注：手写正则剥离噪声**脆弱且易误删**（开发中曾把「李婷」削成「李」、
> 「下周」削成「一前」），因此它只作兜底，**主路径必须走模型**。

### ⚠️ 训练域限制（2026-10-11 在真实库上实测）

抽取模型在**短句合成语料**上训练，面对真实录音转写出的**长句**时会产出
**边界不完整的片段**，例如：

| 原句 | 模型给出 | 应为 |
|---|---|---|
| 投标结束时间到，投标文件将不予下发接口，项目按当前时间推进。 | `投标结束时间到` | `投标文件提交` |
| 开标流程按招标文件要求推进，明确各项管控与投票规则。 | `程按招标文件` | `开标流程` |

后果：这类片段两两相似度落在 0.2–0.4，低于 0.5 阈值，因此在真实长句上
**召回率不如短句语料那么高**。**但这不改变改进的有效性**——同一批真实数据上，
旧整句口径的同主题决议仅 0.157–0.200（完全不可见），新口径可达 1.000。

取舍说明：模型核心**更具区分度**（能把「准12万元专项清洗」与「启动供应商」
正确分开），而规则核心因过长反而稀释相似度，故**不因片段问题退回规则路径**。
彻底修复需扩充长句训练语料，属后续工作。

### 词袋度量的已知边界（数值为实测，见 `tests/test_tracking.py`）

* **同义不同词会漏召**，但漏召程度取决于是否仍共现二字组——「完成季度对账」与
  「完成季度核对账目」实测 0.4，仍高于阈值；真正的漏召出现在几乎不共现的场景。
* **语序不可辨仅在标点分隔时成立**：「完成对账，核对账目」与「核对账目，完成对账」
  实测 1.0（各分句独立展开）；但连写时跨界二字组不同，「张伟交给李娜处理」与
  「李娜交给张伟处理」实测仅 0.333。
* ⚠️ **`_CN_STOPWORDS` 对 `_tokenize` 不生效**：词表内全是单字，而 `_tokenize` 只产出
  二字及以上单元，两集合永不相交，过滤是死代码（实测「讨论工作事项」与
  「讨论工作内容」得分 0.333）。**该缺陷对现行主路径的影响已大幅降低**——任务核心
  通常只有 4–8 字且语义集中，通用词占比低；但它仍是词袋度量的已知弱点，
  保留在测试中以防回归。

### 向量检索的落地与对照实验（E4）

`evaluation/similarity_comparison.py` 在**落盘金标集** `evaluation/similarity_gold.json`
（150 对 = 正例 75 / 负例 75，含「任务同要素异 / 同义不同词 / 困难负例 / 无关负例」四类，
构造规则与随机种子随文件固化为可复现）上对照四条口径，各取自身最优阈值：

| 比较对象 | 词袋 Jaccard | TF-IDF 向量余弦 |
|---|---|---|
| 整句 | F1 0.704（P 0.667 / R 0.747） | F1 0.792（P 0.797 / R 0.787） |
| **任务核心**（生产口径） | F1 0.825（P 0.868 / R 0.787） | **F1 0.833（P 0.870 / R 0.800）** |

两个结论：① 比较对象由整句改为**任务核心**带来的提升（Jaccard +0.121、向量 +0.041）
大于换算法带来的提升，说明「比什么」比「怎么比」更关键；② 同义不同词的 `paraphrase`
类仅召回 2/15，属词面方法（含 TF-IDF）的**固有上限**，也正是保留 `embedding_fn`
语义后端接缝的原因。完整阈值曲线与分类型统计见 `evaluation/last_similarity_comparison.json`。

⚠️ **口径边界**：结论①只在**BIO 模型可用**时成立。若退化为规则兜底（`core_mode="rule"`），
金标集上核心口径反而低于整句口径（Jaccard F1 0.649 vs 0.704）——这与「主路径必须走模型、
正则只作兜底」的判断一致，也说明规则兜底不能替代模型。合成金标上两种算法差距不大
（0.825 vs 0.833），换向量检索的主要收益是**与开题报告口径一致**且为语义后端留好接缝。
语义嵌入后端只需给 :func:`find_similar_decisions` 传 `embedding_fn`，检索入口与排序逻辑不变。

说明：本模块的相似度用于「提示可能关联的历史决议」，不参与自动判决，
所有结论仍需人工确认——与开题报告"机器产出须经管理层确认"的原则一致。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from .domain import ActionItem, Decision, Meeting
from .repository import (
    effective_status,
    list_actions,
    list_all_decisions,
    list_decisions,
)


@dataclass
class TraceResult:
    """一条待办的完整溯源链。"""

    action_id: int
    task: str
    owner: str
    deadline: date | None
    status: str
    progress: int
    decision_content: str = ""
    decision_confirmed: bool = False
    extractor: str = ""
    source_text: str = ""
    speaker: str = ""
    start_time: str = ""
    meeting_id: int | None = None
    meeting_title: str = ""


@dataclass
class ReviewReport:
    """跨会议进度回顾报告。"""

    previous_meeting_id: int | None = None
    previous_meeting_title: str = ""
    total: int = 0
    done: int = 0
    ongoing: int = 0
    overdue: int = 0
    pending_confirm: int = 0
    open_items: list[dict] = field(default_factory=list)
    text: str = ""


# ---------------------------------------------------------------------------
# 检索
# ---------------------------------------------------------------------------

def search_decisions(
    db: Session,
    *,
    keyword: str = "",
    owner: str = "",
    since: date | None = None,
    until: date | None = None,
    limit: int = 200,
) -> list[dict]:
    """按关键词 / 责任人 / 时间范围检索历史决策，返回带会议上下文的记录。"""
    rows: list[dict] = []
    meetings = {m.id: m for m in db.scalars(select(Meeting)).all()}

    for decision in list_all_decisions(db):
        meeting = meetings.get(decision.meeting_id)
        actions = list(decision.actions)
        owners = {a.owner for a in actions}
        if owner and owner not in owners:
            continue
        if since and meeting is not None and meeting.created_at.date() < since:
            continue
        if until and meeting is not None and meeting.created_at.date() > until:
            continue
        if keyword and keyword not in (decision.content + decision.source_text):
            continue
        rows.append({
            "decision_id": decision.id,
            "content": decision.content,
            "source_text": decision.source_text,
            "confirmed": decision.confirmed,
            "extractor": decision.extractor,
            "speaker": decision.speaker,
            "meeting_id": decision.meeting_id,
            "meeting_title": meeting.title if meeting else "",
            "created_at": meeting.created_at if meeting else None,
            "owners": sorted(o for o in owners if o),
            "actions": [a.content for a in actions],
        })
        if len(rows) >= limit:
            break
    rows.sort(key=lambda r: (r["created_at"] or date.min), reverse=True)
    return rows


def search_actions(
    db: Session,
    *,
    keyword: str = "",
    owner: str = "",
    status: str = "",
    overdue_only: bool = False,
    limit: int = 500,
) -> list[dict]:
    """检索待办：支持关键词 / 负责人 / 状态 / 仅逾期。"""
    today = date.today()
    out: list[dict] = []
    for action in list_actions(db):
        eff = effective_status(action, today)
        if owner and action.owner != owner:
            continue
        if status and eff != status:
            continue
        if overdue_only and eff != "已逾期":
            continue
        if keyword and keyword not in action.content:
            continue
        out.append({
            "action_id": action.id,
            "content": action.content,
            "owner": action.owner,
            "department": action.department,
            "deadline": action.deadline,
            "status": eff,
            "progress": action.progress,
            "priority": action.priority,
            "risk_level": action.risk_level,
            "decision_id": action.decision_id,
        })
        if len(out) >= limit:
            break
    return out


def list_owners(db: Session) -> list[str]:
    owners = {a.owner for a in list_actions(db) if a.owner and a.owner != "未指定"}
    return sorted(owners)


# ---------------------------------------------------------------------------
# 溯源
# ---------------------------------------------------------------------------

def trace_action(db: Session, action_id: int) -> TraceResult | None:
    """由待办逐级回溯到决策、来源片段与说话人。"""
    action = db.get(ActionItem, action_id)
    if action is None:
        return None
    decision = db.get(Decision, action.decision_id) if action.decision_id else None
    meeting = db.get(Meeting, decision.meeting_id) if decision else None
    segment = decision.source_segment if decision else None
    return TraceResult(
        action_id=action.id,
        task=action.content,
        owner=action.owner,
        deadline=action.deadline,
        status=effective_status(action),
        progress=action.progress or 0,
        decision_content=decision.content if decision else "",
        decision_confirmed=bool(decision.confirmed) if decision else False,
        extractor=decision.extractor if decision else "",
        source_text=decision.source_text if decision else "",
        speaker=(segment.speaker if segment else (decision.speaker if decision else "")),
        start_time=segment.start_time if segment else "",
        meeting_id=meeting.id if meeting else None,
        meeting_title=meeting.title if meeting else "",
    )


# ---------------------------------------------------------------------------
# 跨会议进度回顾
# ---------------------------------------------------------------------------

def build_review_report(db: Session, meeting_id: int) -> ReviewReport:
    """生成「上次会议进度回顾」：针对指定会议之前的一场会议汇总待办执行情况。"""
    meetings = list(db.scalars(select(Meeting).order_by(Meeting.created_at.desc())).all())
    current_idx = next((i for i, m in enumerate(meetings) if m.id == meeting_id), None)
    previous = None
    if current_idx is not None and current_idx + 1 < len(meetings):
        previous = meetings[current_idx + 1]

    report = ReviewReport()
    if previous is None:
        # 没有更早的会议：退化为全局未闭环事项回顾
        actions = list_actions(db)
        report.previous_meeting_title = "（历史全部会议）"
    else:
        report.previous_meeting_id = previous.id
        report.previous_meeting_title = previous.title
        actions = list_actions(db, meeting_id=previous.id)

    today = date.today()
    for action in actions:
        eff = effective_status(action, today)
        report.total += 1
        if eff == "已完成":
            report.done += 1
        elif eff == "已逾期":
            report.overdue += 1
        elif eff == "进行中":
            report.ongoing += 1
        else:
            report.pending_confirm += 1
        if eff != "已完成":
            report.open_items.append({
                "task": action.content,
                "owner": action.owner,
                "deadline": action.deadline,
                "status": eff,
                "progress": action.progress or 0,
            })

    report.text = _render_review(report)
    return report


def _render_review(report: ReviewReport) -> str:
    if report.total == 0:
        return f"【上次会议回顾】{report.previous_meeting_title}：未检索到待办事项，无需回顾。"
    lines = [
        f"【上次会议回顾】{report.previous_meeting_title}",
        f"待办合计 {report.total} 项：已完成 {report.done} 项、进行中 {report.ongoing} 项、"
        f"逾期 {report.overdue} 项、待确认 {report.pending_confirm} 项。",
    ]
    if report.open_items:
        lines.append("未闭环事项：")
        for item in report.open_items[:20]:
            deadline = item["deadline"] or "未设"
            lines.append(
                f"  · {item['task']}（负责人：{item['owner']}｜截止：{deadline}｜"
                f"状态：{item['status']}｜进度：{item['progress']}%）"
            )
    else:
        lines.append("所有待办均已闭环。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 决议相似匹配（跨会议重复 / 冲突议题提示）
# ---------------------------------------------------------------------------

_CN_STOPWORDS = set("的了和与及或在是为对把被这那将已并等问题情况工作事项内容方面进行一个我们他们请要")


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[\u4e00-\u9fff]{2,}", text or ""))
    bigrams: set[str] = set()
    for token in tokens:
        for i in range(len(token) - 1):
            bigrams.add(token[i:i + 2])
    return {t for t in (tokens | bigrams) if t not in _CN_STOPWORDS}


def jaccard_similarity(a: str, b: str) -> float:
    """两段文本的二字符元组词袋 Jaccard 相似度（对整句，保留原语义）。"""
    sa, sb = _tokenize(a), _tokenize(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# ---------------------------------------------------------------------------
# 向量检索（TF-IDF 向量空间模型 + 余弦相似度，纯标准库、离线可运行）
# ---------------------------------------------------------------------------

# 向量化特征与词袋同源：连续汉字整串 + 其二字组。
_FEATURE_TOKEN = re.compile(r"[\u4e00-\u9fff]{2,}")

# 默认口径与各口径阈值：均由 E4 金标对照实验在阈值网格上取 F1 最优点标定
# （jaccard 0.19 → F1 0.825；vector 0.22 → F1 0.833），
# 见 evaluation/similarity_comparison.py 与 evaluation/last_similarity_comparison.json。
DEFAULT_SIMILARITY_METHOD = "vector"
DEFAULT_THRESHOLDS = {"jaccard": 0.19, "vector": 0.22}


def _features(text: str) -> list[str]:
    """向量化特征：连续汉字整串 + 二字组（与词袋口径同源，便于两种方法对照）。"""
    feats: list[str] = []
    for token in _FEATURE_TOKEN.findall(text or ""):
        feats.append(token)
        feats.extend(token[i:i + 2] for i in range(len(token) - 1))
    return feats


def _normalize(vector: dict[str, float]) -> dict[str, float]:
    """L2 归一化；零向量返回空字典。"""
    norm = math.sqrt(sum(weight * weight for weight in vector.values()))
    if norm <= 0.0:
        return {}
    return {feat: weight / norm for feat, weight in vector.items()}


def _dot(a: dict[str, float], b: dict[str, float]) -> float:
    """稀疏向量点积（两个向量都已 L2 归一化时即余弦相似度）。"""
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(feat, 0.0) for feat, weight in a.items())


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """通用余弦相似度（供 :func:`find_similar_decisions` 的语义嵌入后端复用）。"""
    if len(vec_a) != len(vec_b):
        raise ValueError("向量维度不一致")
    dot = sum(float(x) * float(y) for x, y in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(x) ** 2 for x in vec_a))
    norm_b = math.sqrt(sum(float(y) ** 2 for y in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class VectorIndex:
    """TF-IDF 向量空间索引（余弦相似度），纯标准库实现、可离线运行。

    权重取 ``(1 + log tf) × idf`` 并做 L2 归一化；IDF 用平滑式
    ``ln((1 + N) / (1 + df)) + 1``，既避免未见特征除零，也避免高频通用词权重过高。
    查询向量只保留索引中已出现的特征——未见特征不可能命中任何文档，保留它们
    只会虚增查询模长、整体压低得分。
    """

    idf: dict[str, float] = field(default_factory=dict)
    vectors: dict[str, dict[str, float]] = field(default_factory=dict)
    size: int = 0

    @classmethod
    def build(cls, documents: dict[str, str]) -> "VectorIndex":
        """由 ``{文档 id: 文本}`` 构建索引。"""
        df: dict[str, int] = {}
        counts_by_doc: dict[str, dict[str, int]] = {}
        for doc_id, text in documents.items():
            counts: dict[str, int] = {}
            for feat in _features(text):
                counts[feat] = counts.get(feat, 0) + 1
            counts_by_doc[doc_id] = counts
            for feat in counts:
                df[feat] = df.get(feat, 0) + 1
        total = max(len(counts_by_doc), 1)
        idf = {feat: math.log((1 + total) / (1 + count)) + 1.0 for feat, count in df.items()}
        vectors = {
            doc_id: _normalize({f: (1.0 + math.log(c)) * idf[f] for f, c in counts.items()})
            for doc_id, counts in counts_by_doc.items()
        }
        return cls(idf=idf, vectors=vectors, size=total)

    def vector_for(self, text: str) -> dict[str, float]:
        """把查询文本映射到同一特征空间（只保留索引中出现的特征）。"""
        counts: dict[str, int] = {}
        for feat in _features(text):
            if feat in self.idf:
                counts[feat] = counts.get(feat, 0) + 1
        return _normalize({f: (1.0 + math.log(c)) * self.idf[f] for f, c in counts.items()})

    def similarities(self, query: str) -> dict[str, float]:
        """返回查询与全部文档的余弦相似度（按相似度降序）。"""
        query_vector = self.vector_for(query)
        if not query_vector:
            return {}
        scored = {doc_id: _dot(query_vector, vec) for doc_id, vec in self.vectors.items()}
        return dict(sorted(scored.items(), key=lambda item: item[1], reverse=True))


def vector_similarity(a: str, b: str, corpus: Sequence[str] | None = None) -> float:
    """两段文本的 TF-IDF 余弦相似度。

    ``corpus`` 为 IDF 统计语料；缺省时以这两段文本自身为语料，仅适用于对照与小样例，
    正式检索请走 :class:`VectorIndex`。
    """
    if corpus:
        index = VectorIndex.build({str(i): text for i, text in enumerate(corpus)})
        return _dot(index.vector_for(a), index.vector_for(b))
    index = VectorIndex.build({"a": a, "b": b})
    return _dot(index.vector_for(a), index.vector_for(b))


# -- 任务核心抽取（相似度比较的对象）----------------------------------------

# 说话人 / 部门前缀：行首至首个冒号
_SPEAKER_PREFIX = re.compile(r"^[^：:]{1,10}[：:]")
# 时间短语：**按整词匹配**，长的在前，避免把「下周」削成「一」这类误删
_TIME_PHRASE = re.compile(
    r"(?:"
    r"[\d〇零一二三四五六七八九十]+\s*(?:个)?\s*[天日周月年]\s*(?:之内|以内|之前|以前|前)?"
    r"|[\d〇零一二三四五六七八九十]+\s*月\s*[\d〇零一二三四五六七八九十]*\s*日?"
    r"|(?:这|本|下|上|同)?(?:周|星期|礼拜)[一二三四五六日天末]?\s*(?:之内|以内|之前|以前|前)?"
    r"|(?:这|本|下|上)?(?:个)?月\s*(?:底|初|中)?\s*(?:之内|以内|之前|以前|前)?"
    r"|(?:今|明|后)\s*[天日]\s*(?:之内|以内|之前|以前|前)?"
    r"|年底|年初|月底|月初|月末|截止|尽快|最晚|之内|以内|以前|之前"
    r")"
)
# 人名标记：「由X负责」「X牵头」中的 X（限 2–3 字，且要求有明确标记词）
_PERSON_MARK = re.compile(r"由[\u4e00-\u9fff]{2,3}(?=负责|牵头|跟进|处理)")
# 句末 / 语气尾巴
_TAIL = re.compile(r"(这件事|这个事情|辛苦你|麻烦你|抓紧办|要有结果|落实到位|排好|做好)$")

# 动作动词：仅在没有模型时用于从整句里「猜」任务核心的锚点
_ACTION_VERB = re.compile(
    r"(整理|核对|评估|修订|编制|清点|跟进|对接|汇总|组织|更新|迁移|梳理|上线|"
    r"培训|采购|验收|提交|交付|完成|落实|推进|确认|制定|评审)"
)


def _task_core_by_rule(text: str) -> str:
    """规则兜底：从整句剥离前缀 / 时间 / 人名，尽力逼近任务核心。

    ⚠️ 手写正则脆弱，**仅作 BIO 模型不可用时的兜底**。实测中曾出现
    「李婷」→「李」、「下周」→「一前」等误删，故此处所有模式均要求
    匹配**完整词**（带量词或标记词），不做裸单字匹配。
    """
    t = _SPEAKER_PREFIX.sub("", text or "")
    t = _PERSON_MARK.sub("由", t)
    t = _TIME_PHRASE.sub("", t)
    t = re.sub(r"[，,。.；;、！!？?：:\s]", "", t)
    t = _TAIL.sub("", t)
    return t


# 任务核心抽取器：模块级缓存（模型加载约 6 s，绝不能每次调用都重建）
_CORE_EXTRACTOR = None
_CORE_EXTRACTOR_RESOLVED = False


def _get_core_extractor():
    """惰性取得并缓存 BIO 抽取器；不可用时返回 ``None``（只探测一次）。"""
    global _CORE_EXTRACTOR, _CORE_EXTRACTOR_RESOLVED
    if _CORE_EXTRACTOR_RESOLVED:
        return _CORE_EXTRACTOR
    _CORE_EXTRACTOR_RESOLVED = True
    try:
        from .annotation.extractor import BioElementExtractor

        extractor = BioElementExtractor(context_window=0)
        if extractor.available:
            _CORE_EXTRACTOR = extractor
    except Exception:  # pragma: no cover - 未装 torch / 未训练 → 走规则兜底
        _CORE_EXTRACTOR = None
    return _CORE_EXTRACTOR


def task_core(text: str) -> str:
    """取得用于相似度比较的**任务核心**（BIO 模型优先，规则兜底，最后整句）。

    这是本次改进的关键：跨会议追踪要识别的「同一件事的不同表述」，差异集中在
    负责人 / 截止时间 / 说话人前缀上，因此**这些字段必须排除在相似度之外**，
    否则它们的差异会把并集撑大、把真实相似度压到阈值下方（整句口径的漏召对照
    数据见 `evaluation/last_similarity_comparison.json` 的 `whole_sentence` 口径）。
    """
    if not text:
        return ""
    extractor = _get_core_extractor()
    if extractor is not None:
        try:
            from .domain import SegmentPayload

            payloads = extractor.extract(
                [SegmentPayload(start_time="", end_time="", text=text)]
            )
            for payload in payloads:
                # 模型标出的 TASK 跨度即任务核心
                if (payload.task or "").strip():
                    return payload.task.strip()
        except Exception:  # pragma: no cover - 单条失败不拖垮整批
            pass
    # 兜底：规则剥离
    core = _task_core_by_rule(text)
    return core or text


def find_similar_decisions(
    db: Session,
    content: str,
    *,
    exclude_meeting_id: int | None = None,
    threshold: float | None = None,
    limit: int = 5,
    method: str | None = None,
    embedding_fn: Callable[[str], Sequence[float]] | None = None,
) -> list[dict]:
    """在当前决议之外检索语义相近的历史决议，用于提示重复或延续议题。

    比较对象为**任务核心**（见 :func:`task_core`），而非整句——这样「同一件事、
    不同负责人 / 截止时间 / 说话人」的跨会议表述才能被正确召回（整句口径的漏召
    对照数据见 `evaluation/last_similarity_comparison.json`）。

    ``method`` 取 ``"vector"``（默认，TF-IDF 向量空间余弦，见 :class:`VectorIndex`）
    或 ``"jaccard"``（词袋，对照口径）；``threshold=None`` 时按口径取
    :data:`DEFAULT_THRESHOLDS`。传入 ``embedding_fn``（文本 → 句向量）时，vector 口径
    改用**语义嵌入**余弦，此时建议显式给出 ``threshold``（其取值语义与 TF-IDF 不同）。

    返回项与排序口径保持不变（相似度降序取前 ``limit`` 条），因此上层界面无需改动。
    """
    resolved_method = (method or DEFAULT_SIMILARITY_METHOD).strip().lower()
    if resolved_method not in DEFAULT_THRESHOLDS:
        raise ValueError(f"未知相似度口径：{method!r}（可选 {sorted(DEFAULT_THRESHOLDS)}）")
    cutoff = DEFAULT_THRESHOLDS[resolved_method] if threshold is None else float(threshold)

    meetings = {m.id: m for m in db.scalars(select(Meeting)).all()}
    query_core = task_core(content)

    # 决策表未单独存 task（仅 content / source_text），故现算任务核心；
    # content 为空时退回 source_text（原文依据），避免空核导致漏召。
    candidates: list[tuple[Decision, str]] = []
    for decision in list_all_decisions(db):
        if exclude_meeting_id is not None and decision.meeting_id == exclude_meeting_id:
            continue
        candidates.append((decision, task_core(decision.content or decision.source_text or "")))

    scores: dict[str, float] = {}
    if resolved_method == "vector":
        if embedding_fn is not None:
            query_vector = embedding_fn(query_core)
            scores = {
                str(index): cosine_similarity(query_vector, embedding_fn(core))
                for index, (_, core) in enumerate(candidates)
            }
        else:
            index = VectorIndex.build({str(i): core for i, (_, core) in enumerate(candidates)})
            scores = index.similarities(query_core)
    else:
        scores = {
            str(index): jaccard_similarity(query_core, core)
            for index, (_, core) in enumerate(candidates)
        }

    scored: list[tuple[float, dict]] = []
    for index, (decision, _) in enumerate(candidates):
        score = scores.get(str(index), 0.0)
        if score >= cutoff:
            meeting = meetings.get(decision.meeting_id)
            scored.append((score, {
                "decision_id": decision.id,
                "content": decision.content,
                "similarity": round(score, 3),
                "confirmed": decision.confirmed,
                "meeting_id": decision.meeting_id,
                "meeting_title": meeting.title if meeting else "",
                "method": resolved_method,
            }))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:limit]]


def upcoming_deadlines(db: Session, days: int = 3) -> list[dict]:
    """未来 N 天内到期且未完成的待办（用于看板预警）。"""
    today = date.today()
    horizon = today + timedelta(days=days)
    out: list[dict] = []
    for action in list_actions(db):
        if action.deadline is None or action.status == "已完成":
            continue
        if today < action.deadline <= horizon:
            out.append({
                "action_id": action.id,
                "content": action.content,
                "owner": action.owner,
                "deadline": action.deadline,
                "days_left": (action.deadline - today).days,
            })
    out.sort(key=lambda item: item["deadline"])
    return out
