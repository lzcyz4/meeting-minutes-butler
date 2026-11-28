"""评估 — 公开中文会议语料上的说话人分离 DER 实测（AliMeeting 测试集子集）。

对应开题报告「三、研究内容 1．说话人分离」与「研究内容 4．系统集成与对比测试」：
此前的 DER 只在自建的源-滤波器仿真语料上测得，本脚本改用**真实会议录音 + 官方
RTTM 参考标注**复测，使指标可与公开结果对标。

评测口径（三点都写进结果 JSON，避免误读）：

1. **单远端麦克风设定**：AliMeeting 为 8 通道 16 kHz 远场录音，本项目是单通道链路，
   故取第 0 通道（可用 ``--channel`` 改）；
2. **切分用 VAD 语音岛**：真实链路里片段边界由讯飞 RTASR 决定，离线评测无法复现其
   断句策略，故以「VAD 语音岛」作为等价输入（与 ``benchmark.segment_by_vad`` 一致）；
3. **重叠语音按单标签计帧**：帧级网格 + 250 ms 边界容差，重叠区不做双标签处理。

数据获取：``python evaluation/fetch_public_corpus.py --count 3``（AliMeeting 测试集子集，
落盘在 ``data/public_corpus/``，``data/`` 已被 .gitignore 忽略）。

    python evaluation/diarization_public_eval.py --limit 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from meeting_butler.diarization import DiarizationConfig, TimelineSegment, compute_der
from meeting_butler.diarization.batch_cluster import offline_diarize
from meeting_butler.diarization.benchmark import (
    baseline_single,
    diarize_segments,
    segment_by_vad,
)
from meeting_butler.diarization.features import pcm_to_float

CORPUS = ROOT / "data" / "public_corpus"
RESULT_PATH = Path(__file__).resolve().parent / "last_diarization_public.json"
SAMPLE_RATE = 16000

try:  # 中文表格在 Windows 控制台按 UTF-8 输出
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass


def read_waveform(path: Path, *, channel: int = 0, max_seconds: float = 0.0):
    """读 16 bit PCM wav；多通道取指定通道，返回 ``(float 波形, 采样率, 通道数, 实际秒数)``。"""
    with wave.open(str(path)) as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.getnframes()
        if max_seconds:
            frames = min(frames, int(max_seconds * rate))
        raw = handle.readframes(frames)
    if width != 2:
        raise ValueError(f"仅支持 16 bit PCM，实际 {width * 8} bit：{path.name}")
    data = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        data = data.reshape(-1, channels)[:, channel]
    return pcm_to_float(data.tobytes()), rate, channels, frames / float(rate)


def parse_rttm(text: str) -> list[TimelineSegment]:
    """解析 RTTM 文本的 SPEAKER 行 → 参考说话人时间轴（纯函数，便于单测）。"""
    turns: list[TimelineSegment] = []
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) < 9 or parts[0] != "SPEAKER":
            continue
        speaker = parts[7]
        if not speaker or speaker == "<NA>":
            continue
        start, duration = float(parts[3]), float(parts[4])
        if duration <= 0:
            continue
        turns.append(TimelineSegment(
            start_ms=int(round(start * 1000.0)),
            end_ms=int(round((start + duration) * 1000.0)),
            speaker=speaker,
        ))
    return sorted(turns, key=lambda item: item.start_ms)


def load_rttm(path: Path) -> list[TimelineSegment]:
    """读取 RTTM 文件并解析为参考时间轴。"""
    return parse_rttm(path.read_text(encoding="utf-8", errors="replace"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="公开语料说话人分离 DER 实测")
    parser.add_argument("--corpus", default=str(CORPUS), help="语料根目录（含 audio/ 与 rttm/）")
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 场（0 = 全部）")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="每场只评前 N 秒（0 = 全片）")
    parser.add_argument("--channel", type=int, default=0, help="多通道录音取第几路（默认 0）")
    parser.add_argument("--backend", choices=["statistical", "pretrained"], default="statistical",
                        help="说话人嵌入后端：statistical=内置 26 维统计池化；pretrained=CAM++ 预训练嵌入")
    parser.add_argument("--cluster", choices=["online", "agglomerative"], default="online",
                        help="聚类方式：online=实时在线聚类（流式口径）；agglomerative=离线凝聚聚类（批量口径）")
    parser.add_argument("--cluster-threshold", type=float, default=0.55,
                        help="agglomerative 的余弦距离门限（0.55 最优；0=自动定簇数，实测更差）")
    parser.add_argument("--json", default=str(RESULT_PATH), help="结果落盘路径")
    args = parser.parse_args(argv)

    corpus = Path(args.corpus)
    waves = sorted((corpus / "audio").glob("*.wav"))
    if args.limit:
        waves = waves[: args.limit]
    if not waves:
        print(f"未找到语料：{corpus / 'audio'}")
        print("请先运行：python evaluation/fetch_public_corpus.py --count 3")
        return 1

    print("=== 公开语料说话人分离 DER 实测（AliMeeting 测试集） ===")
    print(f"语料 {corpus}｜场次 {len(waves)}｜通道 {args.channel}｜后端 {args.backend}"
          f"｜聚类 {args.cluster}｜"
          f"单场上限 {'全片' if not args.max_seconds else f'{args.max_seconds:.0f}s'}")
    print()
    header = (f"{'会议':<24}{'时长':>8}{'片段':>6}{'参考/系统':>10}"
              f"{'DER':>8}{'漏检':>8}{'误报':>8}{'混淆':>8}{'单说话人':>10}{'耗时':>8}")
    print(header)
    print("-" * len(header))

    files: list[dict] = []
    weight_sum = 0.0
    weighted = {"der": 0.0, "single": 0.0, "miss": 0.0, "false_alarm": 0.0, "confusion": 0.0}

    for wav in waves:
        rttm = corpus / "rttm" / f"{wav.stem}.rttm"
        if not rttm.exists():
            print(f"  ⚠️ 缺少参考标注，跳过 {wav.name}")
            continue
        started = time.perf_counter()
        waveform, rate, channels, seconds = read_waveform(
            wav, channel=args.channel, max_seconds=args.max_seconds
        )
        if rate != SAMPLE_RATE:
            print(f"  ⚠️ 采样率 {rate} Hz ≠ {SAMPLE_RATE} Hz，跳过 {wav.name}")
            continue
        reference = load_rttm(rttm)
        if not reference:
            print(f"  ⚠️ 参考标注为空，跳过 {wav.name}")
            continue
        # 参考标注必须裁剪到本次实际分析的音频长度：RTTM 覆盖全片（可达 2000+ 秒），
        # 若只分析前 N 秒却不裁剪，超出的部分会被全部算成「漏检」，DER 直接虚高到 95%+。
        limit_ms = int(round(seconds * 1000.0))
        reference = [
            TimelineSegment(item.start_ms, min(item.end_ms, limit_ms), item.speaker)
            for item in reference
            if item.start_ms < limit_ms
        ]

        segments = segment_by_vad(waveform)
        if args.cluster == "agglomerative":
            hypothesis, effective_backend = offline_diarize(
                waveform, segments, backend=args.backend, threshold=args.cluster_threshold,
            )
            effective_cluster = "agglomerative"
        else:
            hypothesis, diarizer = diarize_segments(
                waveform, segments,
                config=DiarizationConfig(use_pretrained_embedding=args.backend == "pretrained"),
            )
            effective_backend = diarizer.embedding_backend
            effective_cluster = "online"
        acoustic = compute_der(reference, hypothesis)
        single = compute_der(reference, baseline_single(segments))
        elapsed = time.perf_counter() - started

        weight = max(acoustic.reference_speech_ms, 1.0)
        weight_sum += weight
        weighted["der"] += acoustic.der * weight
        weighted["single"] += single.der * weight
        weighted["miss"] += acoustic.miss_rate * weight
        weighted["false_alarm"] += acoustic.false_alarm_rate * weight
        weighted["confusion"] += acoustic.confusion_rate * weight

        files.append({
            "meeting": wav.stem,
            "seconds": round(seconds, 1),
            "channels": channels,
            "channel_used": args.channel,
            "embedding_backend": effective_backend,
            "cluster": effective_cluster,
            "segments": len(segments),
            "reference_speech_ms": int(acoustic.reference_speech_ms),
            "speakers_reference": acoustic.speaker_count_reference,
            "speakers_hypothesis": acoustic.speaker_count_hypothesis,
            "der": round(acoustic.der, 4),
            "miss_rate": round(acoustic.miss_rate, 4),
            "false_alarm_rate": round(acoustic.false_alarm_rate, 4),
            "confusion_rate": round(acoustic.confusion_rate, 4),
            "single_speaker_der": round(single.der, 4),
            "processing_s": round(elapsed, 1),
        })
        print(f"{wav.stem:<24}{seconds:>7.0f}s{len(segments):>6}"
              f"{acoustic.speaker_count_reference:>5}/{acoustic.speaker_count_hypothesis:<4}"
              f"{acoustic.der * 100:>7.2f}%{acoustic.miss_rate * 100:>7.2f}%"
              f"{acoustic.false_alarm_rate * 100:>7.2f}%{acoustic.confusion_rate * 100:>7.2f}%"
              f"{single.der * 100:>9.2f}%{elapsed:>7.1f}s")

    if not files:
        print("没有任何一场完成评测。")
        return 1

    average = {key: value / weight_sum for key, value in weighted.items()}
    print("-" * len(header))
    print(f"{'加权平均（按参考语音时长）':<24}{'':>8}{'':>6}{'':>10}"
          f"{average['der'] * 100:>7.2f}%{average['miss'] * 100:>7.2f}%"
          f"{average['false_alarm'] * 100:>7.2f}%{average['confusion'] * 100:>7.2f}%"
          f"{average['single'] * 100:>9.2f}%")
    print()
    best = min(files, key=lambda item: item["der"])
    worst = max(files, key=lambda item: item["der"])
    print(f"最好 {best['meeting']} DER {best['der'] * 100:.2f}%｜"
          f"最差 {worst['meeting']} DER {worst['der'] * 100:.2f}%")

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "corpus": {
            "name": "AliMeeting (M2MeT) test set — HF mirror ggfox00000/dia-alimeeting-test",
            "path": str(corpus.relative_to(ROOT)),
            "meetings": len(files),
            "total_seconds": round(sum(item["seconds"] for item in files), 1),
        },
        "protocol": {
            "channel": args.channel,
            "embedding_backend": args.backend,
            "cluster": args.cluster,
            "cluster_threshold": args.cluster_threshold,
            "segmentation": "VAD 语音岛（等价于 RTASR 的 final 边界，离线无法复现其断句策略）",
            "collar_ms": 250,
            "step_ms": 10,
            "overlap": "重叠语音按单标签计帧",
            "max_seconds": args.max_seconds,
        },
        "aggregate": {key: round(value, 4) for key, value in average.items()},
        "files": files,
        "note": (
            "真实会议录音为远场 8 通道，本链路为单通道，故取第 0 通道；语料含重叠语音与"
            "远场混响，DER 显著高于自建仿真语料属预期，两者不可直接比较。"
        ),
    }
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已落盘：{args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
