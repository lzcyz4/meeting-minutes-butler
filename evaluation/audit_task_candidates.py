"""补充审核：在人工复核版基础上**只找漏标**（不删除、不缩短任何现有标注）。

口径：语义上像任务（动作/安排/要求/决定要做的事）就保留，即使口语表达零碎。
输出：
  data/annotation/review2_proposals.json   —— 现有跨度 + 候选新增跨度（含置信度与理由）
  data/annotation/review2_proposals.diff.txt —— 人可读清单（逐条：原文/新增候选/理由）
用法：python evaluation/audit_task_candidates.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meeting_butler.annotation.design import Span, TaggedSample, build_tag_sequence, validate_bio_sequence

CORPUS = ROOT / "data" / "annotation" / "real_meeting_annotated.jsonl"
OUT_JSON = ROOT / "data" / "annotation" / "review2_proposals.json"
OUT_DIFF = ROOT / "data" / "annotation" / "review2_proposals.diff.txt"

#: 候选新增：(下标, 锚点短语, 实体表层, 置信度, 理由)
#: 置信度：中 = 语义明确像任务；低 = 名词性/讨论性，是否需要由人判断
CANDIDATES: list[tuple[int, str, str, str, str]] = [
    (0, "得有个", "有个条幅的名字", "中", "条幅名字是待准备的物料，语义上是任务要求"),
    (5, "还有", "咱们公司什么创业从创业至今的一些资料之类的", "低", "要准备的资料类物料（无明确动作词）"),
    (11, "反正就是", "别堆在一块讲", "中", "对领导讲话安排的约束性要求（流程设计任务）"),
    (16, "就是就是", "分几个几个类型的奖", "低", "奖项设置是待定任务（无动作词）"),
    (23, "但是它", "有一些固定的奖是要发的", "中", "明确要发放的固定奖项（可执行）"),
    (24, "是不是要", "单独给他发", "中", "对绩效超额人员单独发奖（讨论中的规则）"),
    (28, "。对，", "奖他5万", "中", "发放金额的决定（动作+对象+金额）"),
    (30, "咱们先", "说说都都都有什么奖", "低", "讨论任务（先定奖项清单）"),
    (39, "为什么不", "送华为", "中", "奖品选型候选（你此前删除过，按新口径可考虑恢复）"),
    (41, "都", "大家都说一说", "低", "讨论任务（征求商品建议）"),
    (44, "设几个", "设几个", "低", "设定奖项数量（片段）"),
    (45, "。对对", "有个福利奖", "中", "设置福利奖（计划性任务）"),
]


def locate(text: str, anchor: str, surface: str) -> tuple[int, int] | None:
    base = text.find(anchor)
    if base < 0:
        return None
    start = text.find(surface, base)
    if start < 0:
        start = text.find(surface)
    if start < 0:
        return None
    return start, start + len(surface)


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="补充审核：只找漏标、不删除现有标注")
    parser.add_argument("--apply", action="store_true", help="把候选写回标注集（含备份）")
    parser.add_argument("--confidence", default="中", choices=["中", "中+低"],
                        help="采纳哪些置信度的候选（默认只采纳中置信）")
    args = parser.parse_args()

    samples: list[TaggedSample] = []
    with open(CORPUS, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                samples.append(TaggedSample.from_json(json.loads(line)))

    proposals: dict[int, list[dict]] = {}
    skipped: list[str] = []
    for index, anchor, surface, confidence, reason in CANDIDATES:
        text = samples[index].text
        located = locate(text, anchor, surface)
        if located is None:
            skipped.append(f"[{index}] 定位失败：{surface}")
            continue
        span = located
        existing = [(s.start, s.end) for s in samples[index].spans]
        if any(overlaps(span, e) for e in existing):
            skipped.append(f"[{index}] 与现有标注重叠，跳过：{surface}")
            continue
        proposals.setdefault(index, []).append({
            "start": span[0], "end": span[1], "entity": "TASK",
            "surface": surface, "confidence": confidence, "reason": reason,
        })

    # 构造「现有 + 候选」的完整跨度并校验
    merged: dict[int, list[Span]] = {}
    for index, sample in enumerate(samples):
        spans = [Span(s.start, s.end, s.entity) for s in sample.spans]
        spans += [Span(item["start"], item["end"], item["entity"]) for item in proposals.get(index, [])]
        spans.sort(key=lambda s: s.start)
        try:
            tags = build_tag_sequence(sample.text, spans)
            problems = validate_bio_sequence(tags)
        except ValueError as exc:
            skipped.append(f"[{index}] 合并后跨度非法：{exc}")
            continue
        if problems:
            skipped.append(f"[{index}] 合并后 BIO 校验失败：{problems[:2]}")
            continue
        merged[index] = spans

    lines = [f"补充审核（{datetime.now().isoformat(timespec='seconds')}）",
             f"原则：语义上像任务就保留；现有 {sum(len(s.spans) for s in samples)} 个标注**不删除、不缩短**",
             ""]
    added = 0
    for index in sorted(merged):
        new_items = proposals.get(index, [])
        if not new_items:
            continue
        added += len(new_items)
        lines.append(f"[{index}] {samples[index].text}")
        for item in new_items:
            lines.append(f"      + 【{item['confidence']}】TASK「{item['surface']}」"
                         f"  ← {item['reason']}")
        lines.append("")
    lines.append(f"候选新增 {added} 处（中置信 "
                 f"{sum(1 for v in proposals.values() for i in v if i['confidence'] == '中')} 处，"
                 f"低置信 {sum(1 for v in proposals.values() for i in v if i['confidence'] == '低')} 处）")
    if skipped:
        lines.append("")
        lines.append("跳过：")
        lines.extend(f"  - {item}" for item in skipped)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rule": "语义上像任务就保留；不删除、不缩短现有标注，只提议新增",
        "existing_entity_count": sum(len(s.spans) for s in samples),
        "proposals": [
            {
                "i": index,
                "text": samples[index].text,
                "existing_spans": [[s.start, s.end, s.entity] for s in samples[index].spans],
                "candidates": proposals.get(index, []),
            }
            for index in sorted(proposals)
        ],
        "skipped": skipped,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_DIFF.write_text("\n".join(lines), encoding="utf-8")
    print(f"候选新增 {added} 处｜跳过 {len(skipped)} 处")
    print(f"清单：{OUT_DIFF}")
    print(f"JSON：{OUT_JSON}")

    if args.apply:
        allowed = {"中", "低"} if args.confidence == "中+低" else {"中"}
        applied = 0
        updated: list[TaggedSample] = []
        for index, sample in enumerate(samples):
            spans = [Span(s.start, s.end, s.entity) for s in sample.spans]
            for item in proposals.get(index, []):
                if item["confidence"] in allowed:
                    spans.append(Span(item["start"], item["end"], item["entity"]))
                    applied += 1
            spans.sort(key=lambda s: s.start)
            tags = build_tag_sequence(sample.text, spans)
            if validate_bio_sequence(tags):
                raise SystemExit(f"[{index}] 写回前校验失败")
            meta = dict(sample.meta)
            if index in proposals:
                meta["review2_added"] = [
                    item["surface"] for item in proposals[index] if item["confidence"] in allowed
                ]
            updated.append(TaggedSample(text=sample.text, tags=tags, spans=spans, meta=meta))
        backup = CORPUS.with_name(f"{CORPUS.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
        backup.write_text(CORPUS.read_text(encoding="utf-8"), encoding="utf-8")
        with open(CORPUS, "w", encoding="utf-8") as handle:
            for sample in updated:
                handle.write(json.dumps(sample.to_json(), ensure_ascii=False) + "\n")
        print(f"\n已写回 {applied} 处候选（备份：{backup.name}）")
        print("下一步：python evaluation/bio_real_transcript_eval.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
