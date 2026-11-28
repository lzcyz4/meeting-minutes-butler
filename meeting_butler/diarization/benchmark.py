"""流式处理层 — 说话人分离基准测试（含基线对比）。

对应开题报告「研究内容（4）系统集成与对比测试」：把说话人分离接到真实的
处理顺序上端到端跑一遍，并与两个基线对照，得到可写进报告的对比表：

```
仿真多说话人音频
   ↓ VAD 切分（模拟识别引擎给出的 final 片段边界与时间戳）
   ↓ AudioTimeline 取音 → 段级嵌入 → 在线聚类 → 匿名标签
   ↓ DER 评测（漏检 / 误报 / 混淆三分解）
```

**两个基线**（都不是稻草人，而是工程上真实会被采用的简化做法）：

* ``single``：**不做分离**，全场归为同一个说话人。这是「不实现说话人分离」
  时的自然状态，用来量化「做分离到底带来多少收益」；
* ``round_robin``：**按句子轮流换人**，假设会议严格交替发言。这是不做声学
  分析时最常见的近似（很多纪要工具就是这么按段落切分的），能正确处理
  「换人」但无法处理「同一个人连说两句」和「换人后隔一轮再回来」。

命令行入口：

```bash
python -m meeting_butler.diarization.benchmark            # 默认场景集
python -m meeting_butler.diarization.benchmark --seeds 3  # 每个场景跑 3 个随机种子
```
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np

from .cluster import ClusterConfig
from .diarizer import DiarizationConfig, SpeakerDiarizer
from .evaluate import DiarizationScore, compute_der, format_purity_table
from .embedding import EmbeddingConfig
from .features import FeatureConfig, pcm_to_float, speech_islands
from .simulate import Conversation, scripted_conversation
from .timeline import TimelineSegment


@dataclass(frozen=True)
class Scenario:
    """一个评测场景。"""

    name: str
    speakers: int
    turns: int
    snr_db: float | None
    seed: int = 42


#: 默认场景集：说话人数 × 信噪比两个维度的组合
DEFAULT_SCENARIOS: tuple[Scenario, ...] = (
    Scenario(name="2人·无噪声", speakers=2, turns=12, snr_db=None),
    Scenario(name="3人·无噪声", speakers=3, turns=15, snr_db=None),
    Scenario(name="4人·无噪声", speakers=4, turns=18, snr_db=None),
    Scenario(name="2人·信噪比20dB", speakers=2, turns=12, snr_db=20.0),
    Scenario(name="3人·信噪比20dB", speakers=3, turns=15, snr_db=20.0),
    Scenario(name="3人·信噪比10dB", speakers=3, turns=15, snr_db=10.0),
)


# ---------------------------------------------------------------------------
# 切分与分离
# ---------------------------------------------------------------------------

def segment_by_vad(
    waveform: np.ndarray,
    *,
    features: FeatureConfig | None = None,
    min_gap_ms: float = 300.0,
) -> list[TimelineSegment]:
    """用 VAD 把波形切成片段，模拟识别引擎回传的 final 片段边界。

    真实链路里边界由讯飞 RTASR 决定，离线评测无法复现其断句策略，因此用
    「VAD 语音岛」作为等价输入：两者都是「一段连续语音 + 毫秒级起止时间」，
    对下游的说话人判定而言信息量相同。
    """
    islands = speech_islands(
        waveform, features, min_gap_ms=min_gap_ms,
        min_island_ms=300.0, max_island_ms=8000.0,
    )
    rate = (features or FeatureConfig()).sample_rate
    return [
        TimelineSegment(
            start_ms=int(round(start * 1000.0 / rate)),
            end_ms=int(round(end * 1000.0 / rate)),
            speaker="",
        )
        for start, end in islands
    ]


def diarize_segments(
    waveform: np.ndarray,
    segments: list[TimelineSegment],
    *,
    config: DiarizationConfig | None = None,
    sample_rate: int = 16000,
) -> tuple[list[TimelineSegment], SpeakerDiarizer]:
    """对已切分的片段逐段判定说话人，返回假设标注与分离器（便于查看统计）。"""
    diarizer = SpeakerDiarizer(config or DiarizationConfig())
    hypothesis: list[TimelineSegment] = []
    current = "SPK-1"

    for segment in segments:
        first = int(round(segment.start_ms * sample_rate / 1000.0))
        last = int(round(segment.end_ms * sample_rate / 1000.0))
        pcm = np.asarray(waveform[first:last], dtype=np.float64)

        update = diarizer.assign(
            pcm, start_ms=segment.start_ms, end_ms=segment.end_ms,
        )
        if update.turn is not None:
            current = update.turn.label
        for event in update.merges:
            keep = f"SPK-{event.keep}"
            drop = f"SPK-{event.drop}"
            hypothesis = [
                TimelineSegment(item.start_ms, item.end_ms, keep)
                if item.speaker == drop else item
                for item in hypothesis
            ]
            if current == drop:
                current = keep
        hypothesis.append(TimelineSegment(segment.start_ms, segment.end_ms, current))

    return hypothesis, diarizer


# ---------------------------------------------------------------------------
# 基线
# ---------------------------------------------------------------------------

def baseline_single(segments: list[TimelineSegment]) -> list[TimelineSegment]:
    """基线一：不做分离，全场归为同一说话人。"""
    return [TimelineSegment(item.start_ms, item.end_ms, "SPK-1") for item in segments]


def baseline_round_robin(
    segments: list[TimelineSegment], speakers: int = 2,
) -> list[TimelineSegment]:
    """基线二：按句子轮流换人（假设严格交替发言）。"""
    if speakers <= 1:
        return baseline_single(segments)
    return [
        TimelineSegment(item.start_ms, item.end_ms, f"SPK-{index % speakers + 1}")
        for index, item in enumerate(segments)
    ]


# ---------------------------------------------------------------------------
# 场景评测
# ---------------------------------------------------------------------------

@dataclass
class ScenarioResult:
    scenario: Scenario
    segments: int
    detected_speakers: int
    reference_speech_ms: int
    processing_ms: float
    single: DiarizationScore
    round_robin: DiarizationScore
    acoustic: DiarizationScore
    purity_table: str


def run_scenario(
    scenario: Scenario,
    *,
    config: DiarizationConfig | None = None,
    speakers_for_round_robin: int = 2,
) -> ScenarioResult:
    """合成音频 → VAD 切分 → 三种方法各算一次 DER。"""
    conversation: Conversation = scripted_conversation(
        turns=scenario.turns, speakers=scenario.speakers,
        seed=scenario.seed, snr_db=scenario.snr_db,
    )
    segments = segment_by_vad(conversation.waveform)

    started = time.perf_counter()
    hypothesis, diarizer = diarize_segments(conversation.waveform, segments, config=config)
    processing_ms = (time.perf_counter() - started) * 1000.0

    reference = conversation.reference
    single = compute_der(reference, baseline_single(segments))
    round_robin = compute_der(
        reference, baseline_round_robin(segments, speakers_for_round_robin),
    )
    acoustic = compute_der(reference, hypothesis)

    return ScenarioResult(
        scenario=scenario,
        segments=len(segments),
        detected_speakers=diarizer.speaker_count,
        reference_speech_ms=conversation.speech_ms,
        processing_ms=processing_ms,
        single=single,
        round_robin=round_robin,
        acoustic=acoustic,
        purity_table=format_purity_table(acoustic),
    )


def run_scenarios(
    scenarios: tuple[Scenario, ...] = DEFAULT_SCENARIOS,
    *,
    config: DiarizationConfig | None = None,
) -> list[ScenarioResult]:
    return [run_scenario(scenario, config=config) for scenario in scenarios]


def render_table(results: list[ScenarioResult]) -> str:
    """把结果渲染成对齐的对比表。"""
    header = (
        f"{'场景':<18}{'片段':>5}{'检出':>5}"
        f"{'单说话人DER':>13}{'轮流换人DER':>13}{'声学聚类DER':>13}"
        f"{'漏检':>8}{'误报':>8}{'混淆':>8}"
    )
    lines = [header, "-" * len(header)]
    for result in results:
        lines.append(
            f"{result.scenario.name:<18}{result.segments:>5}{result.detected_speakers:>5}"
            f"{result.single.der * 100:>12.2f}%{result.round_robin.der * 100:>12.2f}%"
            f"{result.acoustic.der * 100:>12.2f}%"
            f"{result.acoustic.miss_rate * 100:>7.2f}%"
            f"{result.acoustic.false_alarm_rate * 100:>7.2f}%"
            f"{result.acoustic.confusion_rate * 100:>7.2f}%"
        )
    return "\n".join(lines)


def render_details(results: list[ScenarioResult]) -> str:
    """逐场景展开说话人纯度，便于定位是「哪一个人判错了」。"""
    blocks: list[str] = []
    for result in results:
        block = [
            f"【{result.scenario.name}】"
            f"参考说话人 {result.acoustic.speaker_count_reference} 人 / "
            f"系统输出 {result.acoustic.speaker_count_hypothesis} 人"
            f"｜片段 {result.segments} 段｜处理 {result.processing_ms:.0f} ms"
            f"｜映射 {result.acoustic.mapping or '—'}",
            result.purity_table,
        ]
        if result.acoustic.unmapped:
            block.append(f"未参与映射的系统标签：{result.acoustic.unmapped}")
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="说话人分离基准测试（含基线对比）")
    parser.add_argument("--seeds", type=int, default=1, help="每个场景重复的随机种子数")
    parser.add_argument("--speakers", type=int, default=0, help="只跑指定说话人数的场景（0=全部）")
    parser.add_argument("--details", action="store_true", help="额外打印说话人纯度明细")
    parser.add_argument("--json", type=str, default=None, help="把结果写入 JSON 文件")
    parser.add_argument("--spread-sigma", type=float, default=None,
                        help="判定阈值 = 内散度 × 该系数")
    parser.add_argument("--min-threshold", type=float, default=None,
                        help="判定阈值下限")
    parser.add_argument("--merge-factor", type=float, default=None,
                        help="合并门限 = 两者内散度之和 × 该系数")
    args = parser.parse_args(argv)

    scenarios: list[Scenario] = []
    for scenario in DEFAULT_SCENARIOS:
        if args.speakers and scenario.speakers != args.speakers:
            continue
        for offset in range(args.seeds):
            scenarios.append(Scenario(
                name=scenario.name if args.seeds == 1 else f"{scenario.name}#{offset + 1}",
                speakers=scenario.speakers,
                turns=scenario.turns,
                snr_db=scenario.snr_db,
                seed=scenario.seed + offset * 101,
            ))
    if not scenarios:
        print("没有匹配的场景。")
        return 1

    base_cluster = ClusterConfig()
    config = DiarizationConfig(
        embedding=EmbeddingConfig(features=FeatureConfig()),
        cluster=ClusterConfig(
            spread_sigma=(
                args.spread_sigma if args.spread_sigma is not None else base_cluster.spread_sigma
            ),
            min_threshold=(
                args.min_threshold if args.min_threshold is not None else base_cluster.min_threshold
            ),
            merge_factor=(
                args.merge_factor if args.merge_factor is not None else base_cluster.merge_factor
            ),
        ),
    )

    print("=== 说话人分离基准测试 ===")
    print(f"场景数 {len(scenarios)}｜自适应阈值 spread_sigma={config.cluster.spread_sigma} "
          f"min={config.cluster.min_threshold} merge_factor={config.cluster.merge_factor}")
    print()
    results = run_scenarios(tuple(scenarios), config=config)
    print(render_table(results))

    average = sum(result.acoustic.der for result in results) / len(results)
    average_single = sum(result.single.der for result in results) / len(results)
    average_rr = sum(result.round_robin.der for result in results) / len(results)
    print()
    print(
        f"平均 DER：单说话人 {average_single * 100:.2f}%"
        f"｜轮流换人 {average_rr * 100:.2f}%"
        f"｜声学聚类 {average * 100:.2f}%"
    )

    if args.details:
        print()
        print(render_details(results))

    if args.json:
        payload = [
            {
                "scenario": result.scenario.name,
                "speakers_reference": result.acoustic.speaker_count_reference,
                "speakers_detected": result.acoustic.speaker_count_hypothesis,
                "segments": result.segments,
                "processing_ms": round(result.processing_ms, 1),
                "der_single": round(result.single.der, 4),
                "der_round_robin": round(result.round_robin.der, 4),
                "der_acoustic": round(result.acoustic.der, 4),
                "miss_rate": round(result.acoustic.miss_rate, 4),
                "false_alarm_rate": round(result.acoustic.false_alarm_rate, 4),
                "confusion_rate": round(result.acoustic.confusion_rate, 4),
                "mapping": result.acoustic.mapping,
            }
            for result in results
        ]
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"结果已写入 {args.json}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
