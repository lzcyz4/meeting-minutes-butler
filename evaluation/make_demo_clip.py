"""评估/演示工具 — 从公开会议语料切出适合演示的片段。

按「多说话人交替密度 × 窗口响度」自动挑选起点，取第 0 通道（单远端麦克风设定），
做响度归一化后写成 16 kHz / 16 bit / 单声道 wav（项目上传可直接用）。

用法：
    python evaluation/make_demo_clip.py --meeting R8002_M8002_MS802 \\
        --start 15:00 --duration 300 --out data/uploads/demo_5min_meeting.wav

    # 不指定 --start 时自动挑最佳窗口（需先 python evaluation/fetch_public_corpus.py）
    python evaluation/make_demo_clip.py --meeting R8002_M8002_MS802 --auto
"""
from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from evaluation.diarization_public_eval import parse_rttm

WAV_DIR = ROOT / "data" / "public_corpus" / "audio"
RTTM_DIR = ROOT / "data" / "public_corpus" / "rttm"
TARGET_RMS_DBFS = -20.0
MAX_PEAK = 0.92


def parse_mmss(text: str) -> int:
    parts = text.strip().split(":")
    if len(parts) == 1:
        return int(parts[0])
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def score_window(turns, start_ms: int, window_ms: int) -> dict | None:
    """窗口内多说话人交替密度与均衡度。"""
    inside = [
        (max(t.start_ms, start_ms), min(t.end_ms, start_ms + window_ms), t.speaker)
        for t in turns
        if t.end_ms > start_ms and t.start_ms < start_ms + window_ms
    ]
    if not inside:
        return None
    speech_ms = sum(b - a for a, b, _ in inside)
    speakers: dict[str, int] = {}
    for a, b, s in inside:
        speakers[s] = speakers.get(s, 0) + (b - a)
    ordered = sorted(inside, key=lambda item: item[0])
    return {
        "speakers": len(speakers),
        "alternations": sum(1 for i in range(1, len(ordered)) if ordered[i][2] != ordered[i - 1][2]),
        "density": speech_ms / window_ms,
        "min_share": min(v / speech_ms for v in speakers.values()),
    }


def window_level_db(meeting: str, start_s: int, duration_s: int) -> float:
    with wave.open(str(WAV_DIR / f"{meeting}.wav")) as handle:
        channels, rate = handle.getnchannels(), handle.getframerate()
        handle.setpos(start_s * rate)
        raw = handle.readframes(min(duration_s * rate, handle.getnframes() - handle.tell()))
    block = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)[:, 0].astype(np.float64)
    rms = float(np.sqrt(np.mean(block**2))) or 1.0
    return 20 * np.log10(max(rms / 32768.0, 1e-9))


def best_start(meeting: str, duration_s: int, turns) -> int:
    """自动挑「交替密 × 响度高」的窗口，返回起点秒数。"""
    total_s = max(t.end_ms for t in turns) / 1000
    best = (float("-inf"), 0)
    for start_s in range(0, max(int(total_s) - duration_s, 1), 30):
        result = score_window(turns, start_s * 1000, duration_s * 1000)
        if not result or result["speakers"] < 3 or result["min_share"] < 0.08:
            continue
        level_weight = float(np.clip((window_level_db(meeting, start_s, duration_s) + 50) / 20, 0.2, 1.0))
        score = result["alternations"] * result["density"] * min(result["min_share"] * 4, 1.0) * level_weight
        if score > best[0]:
            best = (score, start_s)
    return best[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="切出演示用 5 分钟会议片段")
    parser.add_argument("--meeting", required=True, help="会议名（不含扩展名）")
    parser.add_argument("--start", default=None, help="起点（mm:ss）；缺省自动挑选")
    parser.add_argument("--duration", type=float, default=300.0, help="时长（秒，默认 300）")
    parser.add_argument("--out", default=None, help="输出 wav 路径")
    parser.add_argument("--no-normalize", action="store_true", help="不做响度归一化")
    args = parser.parse_args(argv)

    source = WAV_DIR / f"{args.meeting}.wav"
    rttm = RTTM_DIR / f"{args.meeting}.rttm"
    if not source.exists():
        print(f"未找到 {source}，请先运行 python evaluation/fetch_public_corpus.py")
        return 1
    turns = parse_rttm(rttm.read_text(encoding="utf-8")) if rttm.exists() else []
    start_s = parse_mmss(args.start) if args.start else (best_start(args.meeting, int(args.duration), turns) if turns else 0)
    out = Path(args.out) if args.out else (ROOT / "data" / "uploads" / f"demo_{args.meeting}_{start_s // 60:02d}m.wav")

    with wave.open(str(source)) as handle:
        channels, rate = handle.getnchannels(), handle.getframerate()
        handle.setpos(start_s * rate)
        raw = handle.readframes(int(args.duration * rate))
    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)[:, 0].astype(np.float64)

    rms = float(np.sqrt(np.mean(samples**2))) or 1.0
    gain = 1.0
    if not args.no_normalize:
        gain = (32768.0 * 10 ** (TARGET_RMS_DBFS / 20.0)) / rms
        peak = float(np.max(np.abs(samples))) or 1.0
        gain = min(gain, MAX_PEAK * 32768.0 / peak)
    data = np.clip(samples * gain, -32768, 32767).astype(np.int16)

    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(data.tobytes())

    seconds = data.size / rate
    print(f"来源 {source.name}（{channels} 通道 → 取第 0 通道）")
    print(f"窗口 {start_s // 60:02d}:{start_s % 60:02d} 起 {seconds:.0f}s｜增益 {20 * np.log10(gain):+.1f} dB")
    print(f"输出 {out}｜{seconds:.0f}s｜{out.stat().st_size / 2**20:.1f} MB｜16 kHz 单声道 16 bit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
