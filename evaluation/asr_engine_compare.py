"""评估工具 — 本地实时 ASR 引擎 A/B：whisper（VAD 分段伪流式） vs funasr（真流式）。

同一段音频跑两条链路，输出首字延迟、实时因子（RTF）、分片数与转写文本，
用于答辩/论文里说明「换真流式引擎」的收益。

用法：
    python evaluation/asr_engine_compare.py data/uploads/demo_5min_meeting.wav --seconds 60
    python evaluation/asr_engine_compare.py xxx.wav --engines funasr --seconds 300

说明：
  * whisper 链路用项目自身的 ``LocalRealtimeSpeechService``，也就是现状；
  * funasr 链路用 ``FunAsrStreamingSpeechService``（``LOCAL_ASR_ENGINE=funasr``）；
  * 文件模拟推送默认按实时节奏推进（``LOCAL_ASR_PACE=0`` 可关闭，便于快速跑完）。
"""
from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cut_audio(source: Path, seconds: float, dest: Path) -> Path:
    """裁出前 N 秒（16k 单声道 16bit wav），便于快速对比。"""
    import numpy as np

    with wave.open(str(source)) as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        raw = handle.readframes(min(int(seconds * rate), handle.getnframes()))
    samples = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels)[:, 0]
    with wave.open(str(dest), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return dest


def run_engine(name: str, audio: Path) -> dict:
    from meeting_butler.services.demo import build_local_realtime_service

    service = build_local_realtime_service()
    started = time.perf_counter()
    first_final_at = None
    finals = []
    for batch in service.transcribe_stream(str(audio)):
        finals = [item for item in batch if not item.is_partial]
        if first_final_at is None and finals:
            first_final_at = time.perf_counter() - started
    total = time.perf_counter() - started
    with wave.open(str(audio)) as handle:
        duration = handle.getnframes() / handle.getframerate()
    text = "".join(item.text for item in finals)
    return {
        "engine": name,
        "service": type(service).__name__,
        "duration_s": duration,
        "total_s": total,
        "rtf": total / duration,
        "first_final_ms": (first_final_at or 0) * 1000,
        "finals": len(finals),
        "chars": len(text),
        "text": text,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地 ASR 引擎 A/B")
    parser.add_argument("audio", help="16k 单声道 wav")
    parser.add_argument("--seconds", type=float, default=None, help="只取前 N 秒")
    parser.add_argument("--engines", default="whisper,funasr", help="逗号分隔：whisper,funasr")
    args = parser.parse_args(argv)

    audio = Path(args.audio)
    if not audio.exists():
        print(f"未找到 {audio}")
        return 1
    if args.seconds:
        audio = cut_audio(audio, args.seconds, audio.with_name(audio.stem + f"_cut{int(args.seconds)}s.wav"))

    rows = []
    for engine in [item.strip() for item in args.engines.split(",") if item.strip()]:
        import os

        os.environ["LOCAL_ASR_ENGINE"] = engine
        print(f"\n>>> 运行 {engine} ...", flush=True)
        row = run_engine(engine, audio)
        rows.append(row)
        print(f"    {row['service']}｜RTF {row['rtf']:.2f}｜首条 final {row['first_final_ms']:.0f} ms"
              f"｜final {row['finals']} 条｜{row['chars']} 字")

    print("\n| 引擎 | 服务实现 | 音频 | 总耗时 | RTF | 首条 final | final 数 | 字数 |")
    print("|---|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['engine']} | {row['service']} | {row['duration_s']:.0f}s | "
              f"{row['total_s']:.1f}s | {row['rtf']:.2f} | {row['first_final_ms']:.0f} ms | "
              f"{row['finals']} | {row['chars']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
