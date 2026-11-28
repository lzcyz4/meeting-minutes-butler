"""评估 — 决议相似匹配的对照实验（实验矩阵 E4）。

对应开题报告「三、研究内容 4．系统集成与对比测试」与「四、研究方法 1．实验对比分析法」，
以及研究内容 3「跨会议追踪」中的相似议题提示能力。

本脚本做三件事：

1. **构造并落盘金标集**（``evaluation/similarity_gold.json``，150 对，四类样本）。
   构造规则与随机种子随文件固化，任何人可复现出逐字节相同的金标集；
2. **对照四条检索口径**（整句/任务核心 × 词袋 Jaccard/TF-IDF 向量余弦），
   在阈值网格上扫 P/R/F1，报告各口径的最优阈值与分类型召回；
3. **落盘实测结果**（``evaluation/last_similarity_comparison.json``）供论文与答辩引用。

不依赖 torch：无模型环境下 ``task_core`` 自动走规则兜底，脚本用
``--core rule`` 可强制固定该口径，保证实验在任意机器上可复现。

    python evaluation/similarity_comparison.py --rebuild-gold
    python evaluation/similarity_comparison.py --core rule
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from meeting_butler.tracking import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    VectorIndex,
    _dot,
    _get_core_extractor,
    _task_core_by_rule,
    jaccard_similarity,
    task_core,
)

try:  # 让中文表格在 Windows 控制台按 UTF-8 输出
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass

GOLD_PATH = Path(__file__).resolve().parent / "similarity_gold.json"
RESULT_PATH = Path(__file__).resolve().parent / "last_similarity_comparison.json"

GOLD_VERSION = 1
GOLD_SEED = 20261013

# ---------------------------------------------------------------------------
# 金标集构造（规则固定、随机种子固定 → 可复现）
# ---------------------------------------------------------------------------

SPEAKERS = ["项目组", "技术部", "采购部", "行政部", "财务部", "信息部"]
OWNERS = ["陈琳", "张敏", "王强", "李婷", "杨帆", "赵磊", "周航", "孙倩"]
TIMES = ["月底前", "本周内", "下周一前", "三天内", "下个月底", "周五下班前", "下季度初"]

# 任务池：会议里高频的「动作 + 对象」型待办
TASKS = [
    "对接供应商", "采购清单整理", "订单模块联调", "供应商主数据清洗",
    "季度对账", "库存台账清点", "合同条款修订", "结算流程审批",
    "开标流程推进", "招标文件核对", "发票信息核对", "客户联系人信息维护",
    "食堂菜品调整", "差旅报销制度修订", "会议室预订系统上线", "员工培训计划制定",
]

# 同义不同词（字面几乎不共现，语义相同）——专门用来暴露词面方法的召回上限
PARAPHRASE = [
    ("对接供应商", "跟供货方接洽"),
    ("采购清单整理", "把要买的东西列清楚"),
    ("订单模块联调", "订单那块儿前后端一起调通"),
    ("供应商主数据清洗", "把供应商资料里的错漏订正一遍"),
    ("季度对账", "把这季度的账核一遍"),
    ("库存台账清点", "盘库"),
    ("合同条款修订", "改一下协议条文"),
    ("结算流程审批", "走一下结算的审批"),
    ("开标流程推进", "把开标的事往前推"),
    ("招标文件核对", "把标书内容对一遍"),
    ("发票信息核对", "查验票据上的信息"),
    ("食堂菜品调整", "换一换食堂的菜"),
    ("差旅报销制度修订", "改改出差的报销规则"),
    ("会议室预订系统上线", "把订会议室的系统投用"),
    ("员工培训计划制定", "定个培训安排"),
]

# 困难负例：共享主题词，但动作/任务不同（同一话题下的不同待办）
HARD_NEGATIVES = [
    ("季度对账", "季度预算编制"),
    ("供应商主数据清洗", "供应商付款申请"),
    ("订单模块联调", "订单模块需求评审"),
    ("招标文件核对", "招标文件归档"),
    ("员工培训计划制定", "员工培训预算申请"),
    ("合同条款修订", "合同签署流程"),
    ("库存台账清点", "库存预警阈值设置"),
    ("会议室预订系统上线", "会议室使用规范修订"),
    ("发票信息核对", "发票开具申请"),
    ("采购清单整理", "采购比价流程"),
    ("结算流程审批", "结算单打印"),
    ("对接供应商", "供应商评价表填报"),
    ("客户联系人信息维护", "客户回访安排"),
    ("差旅报销制度修订", "差旅票据粘贴规范"),
    ("开标流程推进", "开标记录整理"),
]

_TEMPLATE_A = [
    "{speaker}：{task}要在{time}完成。",
    "{owner}，{task}这件事{time}给我答复。",
    "{speaker}那边负责把{task}落地，最晚{time}。",
]
_TEMPLATE_B = [
    "{speaker}：{task}最好{time}之前做完。",
    "{owner}，{task}{time}前提交书面结果。",
    "请{speaker}把{task}安排下去，{time}要有结论。",
]


def build_gold(seed: int = GOLD_SEED) -> dict:
    """按固定规则与种子构造 150 对金标。"""
    rng = random.Random(seed)
    pairs: list[dict] = []

    def add(kind: str, label: int, text_a: str, text_b: str, note: str) -> None:
        pairs.append({
            "id": len(pairs) + 1,
            "kind": kind,
            "label": label,
            "a": text_a,
            "b": text_b,
            "note": note,
        })

    # 1) 任务同、要素异（正例 60）：同一任务换说话人 / 负责人 / 截止时间与句式
    for index in range(60):
        task = TASKS[index % len(TASKS)]
        speaker_a, speaker_b = rng.sample(SPEAKERS, 2)
        owner_a, owner_b = rng.sample(OWNERS, 2)
        time_a, time_b = rng.sample(TIMES, 2)
        text_a = rng.choice(_TEMPLATE_A).format(
            speaker=speaker_a, owner=owner_a, task=task, time=time_a
        )
        text_b = rng.choice(_TEMPLATE_B).format(
            speaker=speaker_b, owner=owner_b, task=task, time=time_b
        )
        add("same_task_diff_elements", 1, text_a, text_b,
            "同一任务，换说话人/负责人/截止时间与句式")

    # 2) 同义不同词（正例 15）：语义相同、字面几乎不共现
    for task, paraphrase in PARAPHRASE:
        speaker = rng.choice(SPEAKERS)
        owner = rng.choice(OWNERS)
        time = rng.choice(TIMES)
        add("paraphrase", 1,
            f"{speaker}：{task}要在{time}完成。",
            f"{owner}，{paraphrase}这件事{time}前给我答复。",
            "语义相同、字面不共现（词面方法的召回上限）")

    # 3) 困难负例（负例 45）：共享主题词但任务不同
    for index in range(45):
        left, right = HARD_NEGATIVES[index % len(HARD_NEGATIVES)]
        speaker_a, speaker_b = rng.sample(SPEAKERS, 2)
        time_a, time_b = rng.sample(TIMES, 2)
        add("hard_negative", 0,
            f"{speaker_a}：{left}要在{time_a}完成。",
            f"{speaker_b}：{right}要在{time_b}完成。",
            "共享主题词、动作不同（不应召回）")

    # 4) 无关负例（负例 30）：主题与动作均无关
    used: set[tuple[str, str]] = set()
    while len([p for p in pairs if p["kind"] == "unrelated_negative"]) < 30:
        left, right = rng.sample(TASKS, 2)
        if (left, right) in used or (right, left) in used:
            continue
        used.add((left, right))
        time_a, time_b = rng.sample(TIMES, 2)
        add("unrelated_negative", 0,
            f"{rng.choice(SPEAKERS)}：{left}要在{time_a}完成。",
            f"{rng.choice(SPEAKERS)}：{right}要在{time_b}完成。",
            "主题与动作均无关（不应召回）")

    by_kind: dict[str, int] = {}
    for pair in pairs:
        by_kind[pair["kind"]] = by_kind.get(pair["kind"], 0) + 1
    return {
        "version": GOLD_VERSION,
        "seed": seed,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "construction": (
            "四类样本按固定规则与随机种子合成："
            "same_task_diff_elements（任务同、说话人/负责人/截止时间与句式不同，正例 60）、"
            "paraphrase（语义相同、字面几乎不共现，正例 15）、"
            "hard_negative（共享主题词但动作不同，负例 45）、"
            "unrelated_negative（主题动作均无关，负例 30）。"
            "全部由 evaluation/similarity_comparison.py 的 build_gold() 确定性生成，"
            "重新生成可逐字段复现。"
        ),
        "statistics": {
            "total": len(pairs),
            "positives": sum(1 for p in pairs if p["label"] == 1),
            "negatives": sum(1 for p in pairs if p["label"] == 0),
            "by_kind": by_kind,
        },
        "pairs": pairs,
    }


def load_gold(path: Path = GOLD_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 口径实现（全部在 task_core / 整句两种比较对象上对照）
# ---------------------------------------------------------------------------

def core_of(text: str, mode: str) -> str:
    """按指定口径取比较对象：``auto`` 走生产实现，``rule`` 强制规则兜底。"""
    if mode == "rule":
        return _task_core_by_rule(text) or text
    return task_core(text) or text


def score_pairs(pairs: list[dict], *, target: str, method: str, core_mode: str) -> list[float]:
    """返回每对样本的相似度。``target`` 取 ``core`` 或 ``whole``。"""
    if target == "core":
        left = [core_of(pair["a"], core_mode) for pair in pairs]
        right = [core_of(pair["b"], core_mode) for pair in pairs]
    else:
        left = [pair["a"] for pair in pairs]
        right = [pair["b"] for pair in pairs]

    if method == "vector":
        index = VectorIndex.build(
            {f"l{index}": text for index, text in enumerate(left)}
            | {f"r{index}": text for index, text in enumerate(right)}
        )
        vectors_left = [index.vector_for(text) for text in left]
        vectors_right = [index.vector_for(text) for text in right]
        return [_dot(vec_l, vec_r) for vec_l, vec_r in zip(vectors_left, vectors_right)]
    return [jaccard_similarity(text_l, text_r) for text_l, text_r in zip(left, right)]


def prf_at(scores: list[float], labels: list[int], threshold: float) -> dict:
    tp = fp = fn = 0
    for score, label in zip(scores, labels):
        predicted = 1 if score >= threshold else 0
        if predicted == 1 and label == 1:
            tp += 1
        elif predicted == 1 and label == 0:
            fp += 1
        elif predicted == 0 and label == 1:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": round(threshold, 3),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
    }


def sweep(scores: list[float], labels: list[int]) -> dict:
    """在阈值网格上扫描，返回最优 F1 阈值与全网格曲线。"""
    grid = [round(0.05 + 0.01 * step, 3) for step in range(91)]
    curve = [prf_at(scores, labels, threshold) for threshold in grid]
    best = max(curve, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
    return {"best": best, "curve": curve}


def kind_recall(pairs: list[dict], scores: list[float], threshold: float) -> dict:
    """按样本类型统计召回与误召（正例看召回、负例看误召，口径互不混淆）。"""
    stats: dict[str, dict[str, int]] = {}
    for pair, score in zip(pairs, scores):
        bucket = stats.setdefault(pair["kind"], {
            "total": 0, "positive": 0, "negative": 0,
            "recalled": 0, "missed": 0, "false_hit": 0,
        })
        bucket["total"] += 1
        hit = score >= threshold
        if pair["label"] == 1:
            bucket["positive"] += 1
            bucket["recalled" if hit else "missed"] += 1
        else:
            bucket["negative"] += 1
            if hit:
                bucket["false_hit"] += 1
    return stats


CONDITIONS = [
    ("jaccard_whole", "整句", "jaccard"),
    ("jaccard_core", "任务核心", "jaccard"),
    ("vector_whole", "整句", "vector"),
    ("vector_core", "任务核心", "vector"),
]


def render_table(results: dict) -> str:
    lines = [
        f"{'口径':<34}{'最优阈值':>8}{'精确':>9}{'召回':>9}{'F1':>9}{'TP':>5}{'FP':>5}{'FN':>5}",
        "-" * 88,
    ]
    for key, _, _ in CONDITIONS:
        row = results[key]
        best = row["best"]
        lines.append(
            f"{row['label']:<34}{best['threshold']:>8.2f}{best['precision']:>9.3f}"
            f"{best['recall']:>9.3f}{best['f1']:>9.3f}{best['tp']:>5}{best['fp']:>5}{best['fn']:>5}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="决议相似匹配对照实验（实验矩阵 E4）")
    parser.add_argument("--rebuild-gold", action="store_true", help="重新生成金标集")
    parser.add_argument("--core", choices=["auto", "rule"], default="auto",
                        help="任务核心抽取口径：auto=生产实现，rule=强制规则兜底")
    parser.add_argument("--json", type=str, default=str(RESULT_PATH), help="结果落盘路径")
    args = parser.parse_args(argv)

    if args.rebuild_gold or not GOLD_PATH.exists():
        gold = build_gold()
        GOLD_PATH.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已生成金标集：{GOLD_PATH}")
    gold = load_gold()

    pairs = gold["pairs"]
    labels = [pair["label"] for pair in pairs]
    effective_core = "rule" if args.core == "rule" else (
        "bio" if _get_core_extractor() is not None else "rule"
    )

    print("=== 决议相似匹配对照实验（E4） ===")
    print(f"金标 {gold['statistics']['total']} 对"
          f"（正例 {gold['statistics']['positives']} / 负例 {gold['statistics']['negatives']}）"
          f"｜任务核心口径 {effective_core}｜金标种子 {gold['seed']}")
    print()

    results: dict[str, dict] = {}
    for key, target_label, method in CONDITIONS:
        target = "core" if key.endswith("_core") else "whole"
        scores = score_pairs(pairs, target=target, method=method, core_mode=args.core)
        swept = sweep(scores, labels)
        results[key] = {
            "label": f"{target_label} + {'TF-IDF 向量余弦' if method == 'vector' else '词袋 Jaccard'}",
            "target": target,
            "method": method,
            "best": swept["best"],
            "scores": [round(score, 4) for score in scores],
            "kind_at_best": kind_recall(pairs, scores, swept["best"]["threshold"]),
            "curve": swept["curve"],
        }

    print(render_table(results))
    print()
    default_row = results["vector_core"]["best"]
    print(f"生产默认口径 vector（任务核心 + TF-IDF 余弦）最优阈值 {default_row['threshold']:.2f}"
          f"：P={default_row['precision']:.3f} R={default_row['recall']:.3f} F1={default_row['f1']:.3f}")
    print(f"当前 DEFAULT_THRESHOLDS = {DEFAULT_THRESHOLDS}")
    print()
    print("分类型命中（vector + 任务核心，@最优阈值）:")
    for kind, data in results["vector_core"]["kind_at_best"].items():
        print(
            f"  {kind:<26} 正例 {data['positive']:>3} 只召回 {data['recalled']:>3}"
            f"｜负例 {data['negative']:>3} 只误召 {data['false_hit']:>3}"
        )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "gold": {
            "path": str(GOLD_PATH.relative_to(ROOT)),
            "version": gold["version"],
            "seed": gold["seed"],
            "statistics": gold["statistics"],
        },
        "config": {
            "core_mode": args.core,
            "core_mode_effective": effective_core,
            "default_thresholds": DEFAULT_THRESHOLDS,
        },
        "conditions": {
            key: {
                "label": row["label"],
                "target": row["target"],
                "method": row["method"],
                "best": row["best"],
                "kind_at_best": row["kind_at_best"],
            }
            for key, row in results.items()
        },
        "note": (
            "比较对象为 task_core 时，与生产检索口径一致；整句口径用于量化"
            "「改为任务核心」带来的提升。正例含 paraphrase 类（语义相同、字面不共现），"
            "该类是词面方法的召回上限所在。"
        ),
    }
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"结果已落盘：{args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
