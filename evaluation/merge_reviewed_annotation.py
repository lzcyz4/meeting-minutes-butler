"""把网页复核结果合并回标注集（含校验与备份）。

用法：
    python evaluation/merge_reviewed_annotation.py --reviewed 路径/reviewed_annotation.json
    python evaluation/merge_reviewed_annotation.py --reviewed ... --dry-run   # 只校验不写入

行为：
* 按样本下标把复核后的跨度写回 `data/annotation/real_meeting_annotated.jsonl`；
* 用 `design.build_tag_sequence` 重新生成 BIO 标签，并用 `validate_bio_sequence` 校验，
  校验失败的样本**跳过并报告**（不静默写坏）；
* 复核过的样本写 `meta.reviewed = true`、复核时间与来源文件；
* 原文件自动备份为 `*.bak-<时间戳>`。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meeting_butler.annotation.design import (
    ELEMENT_ENTITY_TYPES,
    Span,
    TaggedSample,
    build_tag_sequence,
    validate_bio_sequence,
)

TARGET = ROOT / "data" / "annotation" / "real_meeting_annotated.jsonl"


def load_target(path: Path) -> list[TaggedSample]:
    samples: list[TaggedSample] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                samples.append(TaggedSample.from_json(json.loads(line)))
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="合并人工复核结果")
    parser.add_argument("--reviewed", required=True, help="网页导出的 reviewed_annotation.json")
    parser.add_argument("--target", default=str(TARGET), help="目标标注集路径")
    parser.add_argument("--dry-run", action="store_true", help="只校验，不写回")
    args = parser.parse_args(argv)

    target = Path(args.target)
    reviewed_path = Path(args.reviewed)
    if not reviewed_path.exists():
        print(f"未找到复核文件：{reviewed_path}")
        return 1
    samples = load_target(target)
    payload = json.loads(reviewed_path.read_text(encoding="utf-8-sig"))
    entries = {int(item["i"]): item for item in payload.get("samples", [])}

    now = datetime.now().isoformat(timespec="seconds")
    changed = 0
    reviewed_count = 0
    problems: list[str] = []
    before = {etype: 0 for etype in ELEMENT_ENTITY_TYPES}
    after = {etype: 0 for etype in ELEMENT_ENTITY_TYPES}
    for sample in samples:
        for span in sample.spans:
            before[span.entity] += 1

    for index, sample in enumerate(samples):
        entry = entries.get(index)
        if entry is None:
            for span in sample.spans:
                after[span.entity] += 1
            continue
        raw_spans = entry.get("spans") or []
        try:
            spans = [Span(int(a), int(b), str(t)) for a, b, t in raw_spans]
            if spans != sorted(spans, key=lambda s: s.start):
                raise ValueError("跨度未按起点排序")
            tags = build_tag_sequence(sample.text, spans)
        except ValueError as exc:
            problems.append(f"第 {index} 条跳过：{exc}｜{sample.text[:30]}…")
            for span in sample.spans:
                after[span.entity] += 1
            continue
        seq_problems = validate_bio_sequence(tags)
        if seq_problems:
            problems.append(f"第 {index} 条跳过：BIO 校验失败 {seq_problems[:2]}")
            for span in sample.spans:
                after[span.entity] += 1
            continue
        if spans != sample.spans:
            changed += 1
        meta = dict(sample.meta)
        if entry.get("reviewed"):
            meta["reviewed"] = True
            meta["reviewer"] = "人工复核"
            meta["reviewed_at"] = now
            meta["reviewed_file"] = reviewed_path.name
            reviewed_count += 1
        else:
            meta.setdefault("reviewed", False)
        updated = TaggedSample(text=sample.text, tags=tags, spans=spans, meta=meta)
        for span in updated.spans:
            after[span.entity] += 1
        samples[index] = updated

    print(f"复核文件：{reviewed_path}（含 {len(entries)} 条样本）")
    print(f"修改了跨度的样本：{changed} 条｜标记已复核：{reviewed_count} 条")
    print(f"实体数变化：{before} → {after}")
    if problems:
        print(f"\n⚠️ 有 {len(problems)} 条未合并（已保留原标注）：")
        for line in problems:
            print("  -", line)
    if args.dry_run:
        print("\n[dry-run] 未写入文件。")
        return 0 if not problems else 2

    backup = target.with_name(f"{target.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
    shutil.copy2(target, backup)
    with open(target, "w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_json(), ensure_ascii=False) + "\n")
    print(f"\n已写回：{target}\n备份：{backup}")
    print("下一步：python evaluation/bio_real_transcript_eval.py  # 重跑真实转写评测")
    return 0 if not problems else 2


if __name__ == "__main__":
    raise SystemExit(main())
