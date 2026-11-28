"""评估 — BIO 抽取模型在**真实会议转写**上的表现（领域差距实测）。

数据：`data/annotation/real_meeting_annotated.jsonl`（46 条真实会议口语转写，
讯飞 RTASR 对 AliMeeting 片段的转写；**AI 辅助标注、未经人工复核**）。
模型：`data/bio_extractor`（字符级 BiLSTM-CRF，训练于合成种子语料）。

对照口径：
* **实体级严格匹配**（exact span match），与训练评测口径一致；
* 另给「句子级 TASK 有无判定」与「预测跨度/金标跨度长度比」，用于量化
  `tracking.py` 中记录的「真实长句上边界不完整」现象。

用法：python evaluation/bio_real_transcript_eval.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meeting_butler.annotation.design import ELEMENT_ENTITY_TYPES, Span, TaggedSample
from meeting_butler.annotation.model import load_tagger

CORPUS = ROOT / "data" / "annotation" / "real_meeting_annotated.jsonl"


def load_samples(path: Path | None = None) -> list[TaggedSample]:
    corpus = path or CORPUS
    samples = []
    with open(corpus, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                samples.append(TaggedSample.from_json(json.loads(line)))
    return samples


def span_key(span: Span) -> tuple[int, int, str]:
    return (span.start, span.end, span.entity)


def evaluate(samples: list[TaggedSample]) -> dict:
    tagger = load_tagger()
    if tagger is None:
        raise SystemExit("BIO 模型不可用（缺 torch 或模型文件），无法评测。")

    gold_all: list[Span] = []
    pred_all: list[Span] = []
    per_type = {etype: {"tp": 0, "fp": 0, "fn": 0} for etype in ELEMENT_ENTITY_TYPES}
    overlap = {etype: {"tp": 0, "fp": 0, "fn": 0} for etype in ELEMENT_ENTITY_TYPES}
    task_sentence = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    lengths: list[tuple[int, int]] = []

    def overlaps(a: Span, b: Span) -> bool:
        return a.start < b.end and b.start < a.end

    predictions = tagger.predict([sample.text for sample in samples])
    for sample, pred in zip(samples, predictions):
        gold = list(sample.spans)
        produced = list(pred.span_pairs)
        gold_all.extend(gold)
        pred_all.extend(produced)
        gold_keys = {span_key(s) for s in gold}
        pred_keys = {span_key(s) for s in produced}
        for etype in ELEMENT_ENTITY_TYPES:
            g = {k for k in gold_keys if k[2] == etype}
            p = {k for k in pred_keys if k[2] == etype}
            per_type[etype]["tp"] += len(g & p)
            per_type[etype]["fp"] += len(p - g)
            per_type[etype]["fn"] += len(g - p)
            # 区域重叠口径：预测与金标只要位置有交集即算命中（区分"找错位置"与"边界不准"）
            gold_spans = [s for s in gold if s.entity == etype]
            pred_spans = [s for s in produced if s.entity == etype]
            matched_gold = set()
            for pred_span in pred_spans:
                hit = next((i for i, gs in enumerate(gold_spans) if overlaps(pred_span, gs)), None)
                if hit is None:
                    overlap[etype]["fp"] += 1
                else:
                    overlap[etype]["tp"] += 1
                    matched_gold.add(hit)
            overlap[etype]["fn"] += len(gold_spans) - len(matched_gold)
        # 句子级 TASK 有无判定
        has_gold_task = any(s.entity == "TASK" for s in gold)
        has_pred_task = any(s.entity == "TASK" for s in produced)
        if has_gold_task and has_pred_task:
            task_sentence["tp"] += 1
        elif not has_gold_task and has_pred_task:
            task_sentence["fp"] += 1
        elif has_gold_task and not has_pred_task:
            task_sentence["fn"] += 1
        else:
            task_sentence["tn"] += 1
        # 边界长度对比（只对同类型且起点相近的配对做粗粒度统计）
        for g in gold:
            if g.entity != "TASK":
                continue
            candidates = [p for p in produced if p.entity == "TASK"]
            if candidates:
                nearest = min(candidates, key=lambda p: abs(p.start - g.start))
                lengths.append((g.end - g.start, nearest.end - nearest.start))

    def prf(tp: int, fp: int, fn: int) -> dict:
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn,
                "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}

    total = {"tp": sum(v["tp"] for v in per_type.values()),
             "fp": sum(v["fp"] for v in per_type.values()),
             "fn": sum(v["fn"] for v in per_type.values())}
    overlap_total = {"tp": sum(v["tp"] for v in overlap.values()),
                     "fp": sum(v["fp"] for v in overlap.values()),
                     "fn": sum(v["fn"] for v in overlap.values())}
    task_prf = prf(task_sentence["tp"], task_sentence["fp"], task_sentence["fn"])
    all_o = sum(1 for s in samples if not s.spans)
    all_o_baseline = round(all_o / len(samples), 4) if samples else 0.0
    lengths_ratio = (
        round(sum(p / g for g, p in lengths if g) / len(lengths), 4) if lengths else None
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "corpus": {
            "path": str(CORPUS.relative_to(ROOT)),
            "samples": len(samples),
            "with_entities": sum(1 for s in samples if s.spans),
            "all_o": sum(1 for s in samples if not s.spans),
            "gold_entities": {
                etype: sum(1 for s in samples for span in s.spans if span.entity == etype)
                for etype in ELEMENT_ENTITY_TYPES
            },
            "annotator": "AI 辅助标注（按 design.py 规范），未经人工复核",
        },
        "model": "char-level BiLSTM-CRF（data/bio_extractor，合成种子语料训练）",
        "aggregate": prf(total["tp"], total["fp"], total["fn"]),
        "per_type": {etype: prf(**v) for etype, v in per_type.items()},
        "overlap_aggregate": prf(overlap_total["tp"], overlap_total["fp"], overlap_total["fn"]),
        "overlap_per_type": {etype: prf(**v) for etype, v in overlap.items()},
        "task_sentence_level": {**task_prf, "accuracy": round(
            (task_sentence["tp"] + task_sentence["tn"]) / len(samples), 4),
            "all_o_baseline_accuracy": all_o_baseline},
        "span_length_ratio": lengths_ratio,
        "note": "真实转写含大量口语填充词与长句；模型在短句合成语料上训练，"
                "边界不完整现象见 tracking.py 的「训练域限制」记录。PERSON 金标为 0，"
                "因为该会议全程用职务/泛称指代，未出现具名责任人。",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BIO 模型真实转写评测")
    parser.add_argument("--json", default=str(ROOT / "evaluation" / "last_bio_real.json"))
    parser.add_argument("--corpus", default=str(CORPUS), help="标注集路径（默认人工复核后的正式集）")
    args = parser.parse_args(argv)

    samples = load_samples(Path(args.corpus))
    result = evaluate(samples)
    result["corpus"]["path"] = str(Path(args.corpus))
    Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    agg = result["aggregate"]
    print(f"语料：{result['corpus']['samples']} 条真实转写（含实体 {result['corpus']['with_entities']} 条，全 O {result['corpus']['all_o']} 条）")
    print(f"金标实体：{result['corpus']['gold_entities']}")
    print()
    print("| 口径 | TASK | PERSON | TIME | 总体(micro) |")
    print("|---|---|---|---|---|")
    row = [f"{result['per_type'][etype]['f1']:.2%}" for etype in ELEMENT_ENTITY_TYPES]
    print(f"| F1 | {row[0]} | {row[1]} | {row[2]} | {agg['f1']:.2%} |")
    row_p = [f"{result['per_type'][etype]['precision']:.2%}" for etype in ELEMENT_ENTITY_TYPES]
    row_r = [f"{result['per_type'][etype]['recall']:.2%}" for etype in ELEMENT_ENTITY_TYPES]
    print(f"| 精确率 | {row_p[0]} | {row_p[1]} | {row_p[2]} | {agg['precision']:.2%} |")
    print(f"| 召回率 | {row_r[0]} | {row_r[1]} | {row_r[2]} | {agg['recall']:.2%} |")
    ov = result["overlap_per_type"]
    ov_agg = result["overlap_aggregate"]
    print(f"| F1（区域重叠口径） | {ov['TASK']['f1']:.2%} | {ov['PERSON']['f1']:.2%} | "
          f"{ov['TIME']['f1']:.2%} | {ov_agg['f1']:.2%} |")
    print()
    print(f"句子级 TASK 有无判定：准确率 {result['task_sentence_level']['accuracy']:.2%}"
          f"（P {result['task_sentence_level']['precision']:.2%} / R {result['task_sentence_level']['recall']:.2%}）"
          f"｜全 O 基线准确率 {result['task_sentence_level']['all_o_baseline_accuracy']:.2%}")
    ratio = result["span_length_ratio"]
    print(f"预测跨度/金标跨度长度比：{ratio if ratio is not None else '无配对'}")
    print(f"结果已落盘：{args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
