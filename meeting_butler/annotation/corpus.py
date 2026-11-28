"""标注语料的读写、校验、划分与统计。

开题报告「研究方法（3）」要求「构建标注语料」，本模块提供语料的完整
生命周期管理：

```
原始会议文本 ──► 标注(JSONL) ──► 校验 ──► train/dev/test 划分 ──► 训练
                    ▲                                              │
                    └────────── 人工校对（Span 级） ◄───────────────┘
```

存储格式
--------
每行一条 JSON（JSONL），字段与 :class:`TaggedSample.to_json` 一致::

    {"text": "陈琳负责整理采购清单，下周五前提交。",
     "tags": ["B-PERSON", "I-PERSON", "O", ...],
     "spans": [[0, 2, "PERSON"], [4, 10, "TASK"], [11, 15, "TIME"]]}

选择 JSONL 而非 CoNVO 制表格式的理由：会议文本含中文标点与口语停顿，
制表/空格分隔易被污染；JSONL 一行一样本，天然支持增量追加与断点续标。

语料来源
--------
开题报告可行性分析指出「人工标注工作量较大是本课题的主要风险，拟先以
公开语料完成模型预训练与流程验证，再以小规模人工标注数据做领域适配」。
本模块的 :func:`build_seed_corpus` 依据**标注规范**自动合成一批种子样本，
用于流程验证与冷启动；:func:`load_corpus` / :func:`save_corpus` 负责真实
人工语料的读写，两者格式完全一致，可直接混合训练。
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .design import (
    ELEMENT_ENTITY_TYPES,
    Span,
    TaggedSample,
    build_tag_sequence,
    decode_bio,
    entity_counts,
    is_well_formed,
    label_counts,
    validate_bio_sequence,
)

#: 内置语料默认落盘位置（相对项目 data/ 目录）
DEFAULT_CORPUS_NAME = "decision_corpus.jsonl"


# ---------------------------------------------------------------------------
# 读写
# ---------------------------------------------------------------------------

def load_corpus(path: str | Path) -> list[TaggedSample]:
    """从 JSONL 读取语料；文件不存在时返回空列表（不抛错，便于首次运行）。"""
    p = Path(path)
    if not p.exists():
        return []
    samples: list[TaggedSample] = []
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{p.name} 第 {line_no} 行不是合法 JSON：{error}") from error
        sample = TaggedSample.from_json(payload)
        # 标签与跨度不一致时以跨度为准重建，保证语料内部自洽
        expected = build_tag_sequence(sample.text, sample.spans)
        if list(sample.tags) != expected:
            sample.tags = expected
        samples.append(sample)
    return samples


def save_corpus(samples: list[TaggedSample], path: str | Path, *, validate: bool = True) -> int:
    """把语料写为 JSONL，返回写入条数。

    ``validate=True`` 时先做合规性检查，存在非法标签序列即抛错——语料是
    模型的唯一监督信号，宁可在写盘时失败，也不让脏数据进入训练。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if validate:
        problems = audit_corpus(samples)
        hard = [item for item in problems if item["level"] == "error"]
        if hard:
            detail = "; ".join(f"样本#{item['index']}: {item['message']}" for item in hard[:5])
            raise ValueError(f"语料存在 {len(hard)} 处错误，已拒绝写入：{detail}")
    with p.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_json(), ensure_ascii=False) + "\n")
    return len(samples)


def append_corpus(sample: TaggedSample, path: str | Path) -> None:
    """追加单条样本（标注工具逐条保存用）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(sample.to_json(), ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 校验与统计
# ---------------------------------------------------------------------------

def audit_corpus(samples: list[TaggedSample]) -> list[dict]:
    """逐条审计语料，返回问题清单。

    level 为 ``error`` 表示硬错误（标签非法、跨度越界），``warn`` 表示
    可疑但不致命（如全 O 样本、单类型实体缺失）。
    """
    issues: list[dict] = []
    for index, sample in enumerate(samples):
        if not sample.text.strip():
            issues.append({"index": index, "level": "error", "message": "文本为空"})
            continue
        if len(sample.text) != len(sample.tags):
            issues.append({
                "index": index, "level": "error",
                "message": f"文本长度 {len(sample.text)} ≠ 标签长度 {len(sample.tags)}",
            })
            continue
        for problem in validate_bio_sequence(sample.tags):
            issues.append({"index": index, "level": "error", "message": problem})
        if not sample.spans:
            issues.append({"index": index, "level": "warn", "message": "无任何实体（全 O）"})
    return issues


def corpus_statistics(samples: list[TaggedSample]) -> dict:
    """汇总语料规模、标签分布与实体分布（供报告「语料构建」小节引用）。"""
    tag_total: Counter[str] = Counter()
    ent_total: Counter[str] = Counter()
    chars = 0
    length_buckets: Counter[str] = Counter()

    for sample in samples:
        chars += len(sample.text)
        tag_total.update(label_counts(sample.tags))
        ent_total.update(entity_counts(sample.tags))
        n = len(sample.text)
        if n <= 20:
            length_buckets["≤20字"] += 1
        elif n <= 40:
            length_buckets["21–40字"] += 1
        else:
            length_buckets["＞40字"] += 1

    total_entities = sum(ent_total.values())
    return {
        "samples": len(samples),
        "chars": chars,
        "avg_len": round(chars / len(samples), 2) if samples else 0.0,
        "labels": dict(tag_total),
        "entities": dict(ent_total),
        "entity_total": total_entities,
        "entity_per_sample": round(total_entities / len(samples), 3) if samples else 0.0,
        "length_buckets": dict(length_buckets),
        "well_formed": sum(1 for s in samples if is_well_formed(s.tags)),
    }


def split_corpus(
    samples: list[TaggedSample],
    *,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[TaggedSample], list[TaggedSample], list[TaggedSample]]:
    """按比例划分 train / dev / test。

    固定 ``seed`` 保证评测可复现——报告要求「给出评测结果」，指标若因每次
    划分不同而漂移，结论就不可信。
    """
    if dev_ratio < 0 or test_ratio < 0 or dev_ratio + test_ratio >= 1:
        raise ValueError("dev_ratio 与 test_ratio 需非负且之和小于 1")
    pool = list(samples)
    random.Random(seed).shuffle(pool)
    n = len(pool)
    n_test = int(round(n * test_ratio))
    n_dev = int(round(n * dev_ratio))
    test = pool[:n_test]
    dev = pool[n_test:n_test + n_dev]
    train = pool[n_test + n_dev:]
    return train, dev, test


# ---------------------------------------------------------------------------
# 种子语料合成（依标注规范生成，用于流程验证与冷启动）
# ---------------------------------------------------------------------------
# 说明：这些句子由标注规范驱动合成，覆盖口语化的多样表达。
# 其作用是让「标注 → 训练 → 评测」链路可以端到端跑通，
# 真实领域适配仍需人工标注语料。

_OWNERS = [
    # 人名池按**字数**分层，且用字尽量分散。
    #
    # 两处都是踩过坑之后补的：
    # 1. 补充人名用字是为了让「人名槽位」不依赖具体字——字符级模型只有见过
    #    足够多不同姓氏与名字用字，才会把「句首两三个字 + 逗号」这一结构特征
    #    学出来，而不是记住某几个字；
    # 2. **必须有 3 字人名**。早期 24 个人名清一色 2 字，模型据此学到「人名
    #    就是 2 个字」，遇到 3 字人名（谢文轩、王文轩）直接判错——有时标成
    #    TASK，有时只截取后两字，表现完全随机。汉语人名 2 字 3 字各占相当
    #    比例，只放 2 字属于语料覆盖缺口。
    "陈琳", "王强", "张敏", "赵磊", "李婷", "周航", "吴倩", "郑昊", "孙萌", "何鑫",
    "刘洋", "杨帆", "黄磊", "潘宇", "高翔", "罗颖", "冯超", "曹慧", "邓凯", "韩雪",
    "唐杰", "沈璐", "蒋涛", "白露", "朱明", "许文", "崔浩", "杜鹃", "侯磊", "史静",
    "童飞", "邵斌",
    "王建国", "张伟民", "刘志强", "陈美玲", "赵雅静", "周文博", "吴建华", "孙立忠",
    "郑文龙", "何丽娟", "许文涛", "潘志远",
]

_TASKS = [
    "整理采购清单", "提交投标文件", "完成系统上线", "汇总季度报表", "对接供应商",
    "修订合同条款", "排查线上故障", "编制预算方案", "梳理客户反馈", "更新技术文档",
    "跟进项目进度", "组织需求评审", "核对发票信息", "完成数据迁移", "制定培训计划",
    "评估安全风险", "上线新版本", "清点库存台账", "准备验收材料", "确认交付节点",
]

# 短名词宾语：真实会议里任务常写成「把 X 做一下」，「X」是 2–4 字的名词短语。
# 只放长动词短语会让模型把「采购清单」这类短宾语漏掉或错并到前文，
# 因此单独补一批短宾语，并用「动词 + 宾语」两种语序混合出现。
_SHORT_OBJECTS = [
    "采购清单", "投标文件", "季度报表", "合同条款", "预算方案",
    "技术文档", "项目进度", "需求评审", "发票信息", "培训计划",
    "安全风险", "库存台账", "验收材料", "交付节点", "客户反馈",
]

_TIMES = [
    "下周五前", "本周三前", "三天内", "8月15日", "下周一前",
    "本周内", "十天内", "月底前", "下周三下班前", "明天之内",
]

# 动词短语池：与 _TASKS 组合成「把…做好」「…一下」等口语化表达，
# 让模型见过「动作词不在固定名词短语里」的情形（真实会议中极常见）。
_TASK_VERBS = [
    "整理好", "提交上去", "落实到位", "汇总一下", "对接清楚",
    "修订出来", "排查干净", "编制完成", "梳理清楚", "更新上去",
    "跟进一下", "组织起来", "核对无误", "迁移完成", "排好",
]

# 称呼式前缀：会议里最常见的是「姓名，你…」，PERSON 出现在句首。
# 这一模板是规则词表最容易漏掉的形式，也是本模型相对规则路径的价值所在。
_VOCATIVE = ["你", "麻烦你", "尽快", "辛苦你", ""]

# 称呼式句式的骨架：把 PERSON/TASK/TIME 三个槽位以不同语序组合，
# 覆盖「称呼在前」「时间在前」「时间在后」等真实口语顺序。
_VOCATIVE_TEMPLATES = [
    "{owner}，{voc}把{task}{verb}。",
    "{owner}，{voc}{when}把{task}{verb}。",
    "{owner}，这件事{voc}在{when}把{task}{verb}。",
    "{owner}，{when}把{task}{verb}，别拖了。",
    "{owner}，这个{task}麻烦你{deadline}{verb}。",
    "{owner}，{task}就交给你了，{when}前{verb}。",
    "{owner}，接下来{voc}重点把{task}{verb}。",
]

#: 短宾语模板：TASK 只占 2–4 字，逼模型学会「宾语就是 TASK，不吞并前后修饰」。
_SHORT_OBJECT_TEMPLATES = [
    "{owner}，{when}把{obj}整理出来。",
    "{owner}，你负责{obj}，{when}交给我。",
    "{owner}，{obj}这件事{voc}抓紧办，{when}要有结果。",
    "{owner}，{when}把{obj}发我一下。",
    "{obj}由{owner}牵头，{when}完成。",
]

# 纯议论/决议句（有决策意味但不含具体待办）：负样本，避免把讨论写成待办
_DECISION_ONLY = [
    "这个季度继续用原来的供应商。",
    "方向就先按这个思路走。",
    "预算的口径我们统一一下理解。",
    "大家对这个结论没有异议。",
    "先按现有方案推进，细节后面再议。",
]

# 长上下文前导句：本身不含任何实体，纯粹充当「实体之前的上下文」。
#
# 为什么必须专门合成这一类样本：抽取器面向的是会议流式转写，一条锁定片段
# 往往接在一段背景陈述之后，实体因此落在**文本中段**而非句首。若训练语料
# 里三要素永远紧贴句首出现，模型就会退化成「只在开头找实体」——实测表现
# 为把上下文拼进来之后整句 PERSON 全部丢失，这是本模块修过的一处真实缺陷。
# 补上这一族样本后，「实体出现在第 10 个字以后」成为训练分布内的情形。
_CONTEXT_LEAD = [
    "我们先把上周的情况过一遍。",
    "关于这件事我先补充几句。",
    "大家注意，这次时间比较紧。",
    "刚才说的那个方案先放一放。",
    "我先说说背景。",
    "开会前我提一句。",
    "这个季度整体压力不小。",
    "前面的事情我们就不重复了。",
]

# 说话人前缀（会议转写中常见的「说话人：」形式），用于增加上下文多样性。
#
# 刻意**不使用**责任人姓名池中的名字，只用职务 / 角色 / 部门等泛称。
# 这是本模块修过的又一处真实缺陷：早期前缀写成「陈琳：」「王强：」，而这两个
# 名字同时又在责任人池里，于是它们在全语料中以「未标注前缀」身份出现 80 余次、
# 以「标注责任人」身份仅出现十余次。模型据此学到的是「陈琳 / 王强 后面跟冒号
# → 不是人」，结果把这两个名字本身判丢（实测「陈琳，投标文件由你牵头」识别
# 不出责任人）。泛称在标注规范里本就明确不属于 PERSON（规范第 3 条：部门 /
# 职务 / 泛称不标注），因此这一类样本既贴近真实转写，又不会与责任人标签
# 争抢同一个字符串。
_SPEAKERS = ["主持人：", "会议记录：", "项目组：", "技术部：", "行政部：", ""]

# 不完整样本：只有部分要素（训练模型学会「缺失要素」不硬猜）
_NOISE_PREFIX = ["关于这件事，", "我补充一下，", "另外，", "还有一点，", "大家注意，"]
_IRRELEVANT = [
    "上周的天气不太好。", "我们先休息十分钟。", "这个方案我再想想。",
    "会议室空调有点冷。", "刚才那份材料我看过了。", "大家还有什么疑问吗？",
    "这个思路挺有意思的。", "我先说说背景情况。", "上次的数据我回去再核对。",
]


def _make_sample(text: str, spans: list[Span]) -> TaggedSample:
    tags = build_tag_sequence(text, spans)
    return TaggedSample(text=text, tags=tags, spans=spans)


def _locate(
    text: str,
    piece: str,
    entity: str,
    *,
    occurrence: int = 0,
    start_at: int = 0,
) -> Span | None:
    """在文本中定位片段并构造跨度（避免手工数下标出错）。

    ``start_at`` 指定搜索起点：长上下文样本的实体都在后一句，而前导句可能
    偶含同形字串（例如前导句与任务名共用某个词），限定起点可避免把跨度
    定位到前导句里，产出「看起来合法、实际错位」的标注。
    """
    start = start_at - 1
    for _ in range(occurrence + 1):
        start = text.find(piece, start + 1)
        if start < 0:
            return None
    if start < 0:
        return None
    return Span(start, start + len(piece), entity)


def slot_pools() -> dict[str, list[str]]:
    """返回合成语料使用的四个槽位词表（副本，修改不影响生成器）。

    用途：构造**未登录槽位**评测集时需要把词表切成互不相交的两半
    （一半只进训练语料、一半只进测试语料），从而衡量模型对「没见过的人名 /
    任务名 / 时间说法」的泛化能力。直接读私有常量会让实验脚本依赖实现细节，
    故在此提供一个显式访问器。
    """
    return {
        "owners": list(_OWNERS),
        "tasks": list(_TASKS),
        "short_objects": list(_SHORT_OBJECTS),
        "times": list(_TIMES),
    }


def build_seed_corpus(
    count: int = 400,
    *,
    seed: int = 42,
    owners: list[str] | None = None,
    tasks: list[str] | None = None,
    short_objects: list[str] | None = None,
    times: list[str] | None = None,
) -> list[TaggedSample]:
    """按标注规范合成种子语料。

    四个槽位词表默认取模块内置常量；显式传入可替换之，用于构造
    **词表留出**（held-out vocabulary）评测集：训练语料与测试语料的槽位
    取值完全不重叠，句子模板与动词表保持一致——这正是真实会议的情形
    （人是新人、事是新事，说法还是那套说法）。词表经 :func:`slot_pools`
    获取。

    模板覆盖以下句式族：

    1. **完整三要素**「{PERSON}负责{TASK}，{TIME}前提交。」；
    2. **缺 TIME**「{PERSON}负责{TASK}。」——训练模型不臆造时间；
    3. **缺 PERSON**「{TASK}要在{TIME}完成。」——训练模型不臆造责任人；
    4. **称呼式祈使句**「{PERSON}，你{TIME}前把{TASK}{动词}。」——真实会议
       最高频的形式，也是规则词表最容易漏掉的一类；
    5. **短宾语**「{PERSON}，{TIME}把{短宾语}发我一下。」——抑制 TASK
       吞并前后修饰成分；
    6. **长上下文**「{前导句}{PERSON}，你{TIME}前把{TASK}{动词}。」——
       实体落在文本中段，对应抽取器把上下文拼进当前句的真实输入形态；
    7. **复合句 / 无实体干扰句 / 纯决议句**——负样本，抑制过度抽取。

    合成句中的三要素位置由 :func:`_locate` 定位，因此标签权威可信。
    """
    rng = random.Random(seed)
    samples: list[TaggedSample] = []
    seen: set[str] = set()

    # 槽位词表：默认取内置常量，实验脚本可传入留出词表
    owner_pool = list(owners) if owners else list(_OWNERS)
    task_pool = list(tasks) if tasks else list(_TASKS)
    object_pool = list(short_objects) if short_objects else list(_SHORT_OBJECTS)
    time_pool = list(times) if times else list(_TIMES)
    for name, pool in (
        ("owners", owner_pool), ("tasks", task_pool),
        ("short_objects", object_pool), ("times", time_pool),
    ):
        if len(pool) < 2:
            raise ValueError(f"槽位词表 {name} 至少需要 2 个取值（复合句需从池中换一个），当前 {len(pool)} 个")

    guard = 0
    # 长上下文族权重给到 16：它修补的是「实体不在句首就识别不出」这一
    # 致命的分布缺口，权重过低不足以扭转模型已经形成的句首偏好。
    while len(samples) < count and guard < count * 40:
        guard += 1
        kind = rng.choices(
            ["full", "no_time", "no_owner", "noise", "compound", "vocative", "short", "decision", "context"],
            weights=[18, 10, 10, 12, 10, 20, 14, 6, 16],
        )[0]

        speaker = rng.choice(_SPEAKERS)
        owner = rng.choice(owner_pool)
        task = rng.choice(task_pool)
        when = rng.choice(time_pool)
        verb = rng.choice(_TASK_VERBS)
        obj = rng.choice(object_pool)
        # 实体搜索起点：长上下文样本要把前导句排除在搜索范围外
        lead_len = 0
        # 复合句的第二个时间（其余句式与 when 相同）：用于让 TIME 槽位
        # 定位到正文中真实出现的那一个，而不是模板外未被使用的 when
        when_override: str | None = None

        if kind == "full":
            body = rng.choice([
                f"{owner}负责{task}，{when}提交。",
                f"{owner}牵头{task}，{when}完成。",
                f"由{owner}负责{task}，{when}务必完成。",
                f"{owner}这边负责{task}，最晚{when}。",
            ])
            entity_order = ["PERSON", "TASK", "TIME"]
        elif kind == "no_time":
            body = rng.choice([
                f"{owner}负责{task}。",
                f"{owner}牵头{task}，尽快推进。",
                f"由{owner}负责{task}。",
            ])
            entity_order = ["PERSON", "TASK"]
        elif kind == "no_owner":
            body = rng.choice([
                f"{task}要在{when}完成。",
                f"{task}，{when}必须交付。",
                f"{task}需要{when}做完。",
            ])
            entity_order = ["TASK", "TIME"]
        elif kind == "vocative":
            # 口语化的「称呼 + 祈使」句式：PERSON 在句首，TASK 跨在动词上。
            # 例如「陈琳，你下周五前把采购清单整理好发给张总」。
            # TASK 取「把……{verb}」中的名词短语，此处用 task 本体作跨度。
            prefix = rng.choice(_VOCATIVE)
            body = rng.choice(_VOCATIVE_TEMPLATES).format(
                owner=owner, voc=prefix, task=task, verb=verb,
                when=when, deadline=when,
            )
            entity_order = ["PERSON", "TASK", "TIME"]
        elif kind == "short":
            # 短宾语句式：TASK 只有 2–4 字，用于抑制「吞并前后修饰」的倾向。
            body = rng.choice(_SHORT_OBJECT_TEMPLATES).format(
                owner=owner, obj=obj, when=when, voc=rng.choice(_VOCATIVE),
            )
            # 该分支的 TASK 是 obj 而不是 task，用局部变量覆盖以便统一定位
            task = obj
            entity_order = ["PERSON", "TASK", "TIME"]
        elif kind == "compound":
            task2 = rng.choice([t for t in task_pool if t != task])
            when2 = rng.choice([t for t in time_pool if t != when])
            body = f"{owner}负责{task}，另外{task2}由{rng.choice(owner_pool)}跟进，{when2}完成。"
            entity_order = ["PERSON", "TASK", "PERSON2", "TASK2", "TIME"]
            when_override = when2
        elif kind == "context":
            # 长上下文句式：先一段不含实体的背景陈述，再是含三要素的祈使句。
            # 这是抽取器推理时的真实输入形态（上下文 + 当前句），必须进训练分布。
            lead = rng.choice(_CONTEXT_LEAD)
            lead_len = len(lead)
            body = lead + rng.choice(_VOCATIVE_TEMPLATES).format(
                owner=owner, voc=rng.choice(_VOCATIVE), task=task, verb=verb,
                when=when, deadline=when,
            )
            entity_order = ["PERSON", "TASK", "TIME"]
        elif kind == "decision":
            # 纯决议句：只有 PERSON（发言人）没有 TASK，训练模型不要把议论当待办
            body = rng.choice(_DECISION_ONLY)
            entity_order = []
        else:
            body = rng.choice(_IRRELEVANT)
            entity_order = []

        text = speaker + body
        if text in seen:
            continue
        # 实体只可能出现在前导句之后，定位起点相应后移
        search_from = len(speaker) + lead_len

        spans: list[Span] = []
        if entity_order:
            # 逐要素定位；同名要素（compound 的两个 PERSON）按出现次序取用
            occurrence: dict[str, int] = {}
            ok = True
            for slot in entity_order:
                base = slot.rstrip("0123456789")
                etype = {"PERSON": "PERSON", "TASK": "TASK", "TIME": "TIME"}[base]
                piece = {"PERSON": owner if base == "PERSON" else None,
                         "TASK": task if base == "TASK" else None,
                         "TIME": when if base == "TIME" else None}[base]
                if base == "PERSON" and slot == "PERSON2":
                    piece = body.split("由")[-1].split("跟进")[0] if "由" in body else owner
                if base == "TASK" and slot == "TASK2":
                    seg = body.split("另外")[-1] if "另外" in body else body
                    piece = seg.split("由")[0] if "由" in seg else task
                if base == "TIME" and when_override:
                    # 复合句正文用的是 when2，若不覆盖，TIME 槽位会去找一个
                    # 正文里根本不存在的 when，导致整条样本被丢弃
                    piece = when_override
                if not piece:
                    ok = False
                    break
                idx = occurrence.get(piece, 0)
                span = _locate(text, piece, etype, occurrence=idx, start_at=search_from)
                if span is None:
                    ok = False
                    break
                occurrence[piece] = idx + 1
                spans.append(span)
            if not ok:
                continue
            # compound 的两个 PERSON/TASK 可能定位到同一处，去重后重建
            spans = _dedupe_spans(spans)
            if len({s.entity for s in spans}) < 2 and entity_order:
                continue

        sample = _make_sample(text, spans)
        seen.add(text)
        samples.append(sample)

    return samples


def _dedupe_spans(spans: list[Span]) -> list[Span]:
    """去除完全重复的跨度，并按位置排序（保证 build_tag_sequence 不因重叠报错）。"""
    unique: dict[tuple[int, int, str], Span] = {}
    for span in spans:
        unique[(span.start, span.end, span.entity)] = span
    ordered = sorted(unique.values(), key=lambda s: (s.start, s.end))
    # 丢弃与前者重叠的跨度（同位置不同类型时保留先出现的）
    kept: list[Span] = []
    for span in ordered:
        if kept and span.start < kept[-1].end:
            continue
        kept.append(span)
    return kept


def write_seed_corpus(path: str | Path, count: int = 400, *, seed: int = 42) -> int:
    """合成并落盘种子语料，返回条数。"""
    return save_corpus(build_seed_corpus(count, seed=seed), path)


def default_corpus_path() -> Path:
    """默认语料路径（``data/decision_corpus.jsonl``）。"""
    from ..config import DATA_DIR

    return DATA_DIR / DEFAULT_CORPUS_NAME


def load_or_build_corpus(path: str | Path | None = None, *, count: int = 400) -> list[TaggedSample]:
    """加载语料；不存在则合成种子语料并落盘后返回。"""
    target = Path(path) if path else default_corpus_path()
    samples = load_corpus(target)
    if samples:
        return samples
    samples = build_seed_corpus(count)
    save_corpus(samples, target)
    return samples


__all__ = [
    "DEFAULT_CORPUS_NAME",
    "load_corpus",
    "save_corpus",
    "append_corpus",
    "audit_corpus",
    "corpus_statistics",
    "split_corpus",
    "build_seed_corpus",
    "slot_pools",
    "write_seed_corpus",
    "default_corpus_path",
    "load_or_build_corpus",
    "Span",
    "TaggedSample",
    "decode_bio",
    "ELEMENT_ENTITY_TYPES",
]
