"""构建「真实会议转写」的 BIO 标注集（AI 辅助标注，需人工复核）。

来源：`data/uploads/demo_5min_meeting_transcript.json`（讯飞 RTASR 对 AliMeeting
`R8002_M8002_MS802` 15:00 起 300 s 片段的转写，属真实会议口语）。

标注规范：`meeting_butler/annotation/design.py`（字符级、TASK=动作核心+必要宾语、
PERSON 必须有具名自然人、TIME 用原文表面形式、宁漏不错）。

⚠️ 标注者：AI 辅助（按规范逐句判定），**未经人工复核**；用于暴露「合成语料训练的
模型在真实转写上的领域差距」，不作为最终人工标注语料使用。

用法：python evaluation/build_real_annotation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meeting_butler.annotation.design import Span, TaggedSample, build_tag_sequence, validate_bio_sequence

TRANSCRIPT = ROOT / "data" / "uploads" / "demo_5min_meeting_transcript.json"
OUTPUT = ROOT / "data" / "annotation" / "real_meeting_annotated.jsonl"

#: 每条：(段落下标, [(锚点短语, 实体表面文本, 实体类型), ...])
#: 锚点仅用于在原文中定位（处理同词多处出现）；实体文本必须是原文连续子串。
ANNOTATIONS: dict[int, list[tuple[str, str, str]]] = {
    0: [("肯定要", "拍个合影", "TASK")],
    1: [("还给", "放段小的VCR", "TASK")],
    2: [("就直接", "打在LED屏上面", "TASK"),
        ("就像", "做个背景墙", "TASK"),
        ("背景墙，", "收集一些咱们同事们平常工作的一些照片啊或者小视频", "TASK")],
    3: [("到时候", "放一下", "TASK")],
    4: [("他那就是", "人没到齐之前", "TIME"),
        ("之前", "放那些小的花絮", "TASK")],
    7: [("用不用", "请领导讲讲话", "TASK"),
        ("你得先", "提前", "TIME"),
        ("提前", "跟领导沟通好", "TASK")],
    10: [("那就", "请两位", "TASK")],
    11: [("比方先", "请这个领导讲一下", "TASK"),
         ("然后咱们", "交一个小节目", "TASK"),
         ("然后再", "请另一个领导", "TASK")],
    12: [("接着再", "弄个奖", "TASK"),
         ("就是", "抽奖之前", "TIME"),
         ("抽奖之前", "让领导讲", "TASK")],
    13: [("让领导颁更好一些，", "让领导颁奖", "TASK")],
    15: [("他们也也", "来个感言", "TASK")],
    16: [("咱们", "说一下奖品", "TASK")],
    18: [("你就是", "给奖品", "TASK"),
         ("别给钱", "别给钱", "TASK"),
         ("就可以", "给钱", "TASK"),
         ("就不用", "给奖品", "TASK")],
    24: [("是不是要", "单独给他发", "TASK")],
    30: [("那得", "弄出一个比例", "TASK")],
    36: [("可以", "送给家人", "TASK")],
    39: [("为什么不", "送华为", "TASK"),
         ("为什么要", "送iPad", "TASK")],
    43: [("你得考虑", "把男同志考虑进去", "TASK"),
         ("可以", "送给自己老公", "TASK")],
    44: [("就设123等奖", "设123等奖", "TASK")],
}


def load_segments() -> list[str]:
    with open(TRANSCRIPT, encoding="utf-8") as handle:
        data = json.load(handle)
    return [s["text"] for s in data["segments"] if s.get("is_final") and s.get("text", "").strip()]


def locate(text: str, anchor: str, surface: str) -> Span:
    base = text.find(anchor)
    if base < 0:
        raise ValueError(f"锚点未找到「{anchor}」于：{text[:40]}…")
    start = text.find(surface, base)
    if start < 0:
        start = text.find(surface)
    if start < 0:
        raise ValueError(f"实体未找到「{surface}」于：{text[:40]}…")
    return Span(start, start + len(surface), "TASK")


def build() -> list[TaggedSample]:
    texts = load_segments()
    samples: list[TaggedSample] = []
    for index, text in enumerate(texts):
        spans: list[Span] = []
        for anchor, surface, entity in ANNOTATIONS.get(index, []):
            if entity == "TASK":
                span = locate(text, anchor, surface)
            else:
                base = text.find(anchor)
                start = text.find(surface, base if base >= 0 else 0)
                if start < 0:
                    start = text.find(surface)
                span = Span(start, start + len(surface), entity)
            spans.append(span)
        spans.sort(key=lambda s: s.start)
        tags = build_tag_sequence(text, spans)
        problems = validate_bio_sequence(tags)   # 返回问题列表，空列表=合规
        if problems:
            raise ValueError(f"第 {index} 段 BIO 序列校验失败：{problems[:3]}｜{text[:40]}…")
        samples.append(TaggedSample(
            text=text, tags=tags, spans=spans,
            meta={
                "source": "demo_5min_meeting_transcript.json",
                "segment_index": index,
                "annotator": "AI 辅助标注（按 design.py 规范），未经人工复核",
                "date": "2026-11-17",
            },
        ))
    return samples


def main() -> int:
    samples = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_json(), ensure_ascii=False) + "\n")
    entity_counts = {"TASK": 0, "PERSON": 0, "TIME": 0}
    for sample in samples:
        for span in sample.spans:
            entity_counts[span.entity] += 1
    print(f"已写入 {OUTPUT}")
    print(f"样本 {len(samples)} 条｜实体统计：{entity_counts}")
    print(f"含实体样本 {sum(1 for s in samples if s.spans)} 条｜无实体样本 {sum(1 for s in samples if not s.spans)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
