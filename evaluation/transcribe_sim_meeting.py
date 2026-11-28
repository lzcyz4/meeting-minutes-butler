"""用项目 funasr 引擎转写模拟会议音频，输出带时间戳的文本（供标注与评测）。

两种切分方式：
  --mode vad（默认）：先用项目 VAD 按语音岛切分（模拟会议轮间有 0.5s 停顿，天然成轮），
                       再逐岛按 600ms 块送流式模型 → 每段文本完整、时间戳为岛边界；
  --mode stream      ：整段按实时链路固定 600ms 块推进（会按 3s 一块切碎，仅对照用）。

用法：python evaluation/transcribe_sim_meeting.py [--mode vad|stream] [--audio 路径]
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

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from meeting_butler.diarization.benchmark import segment_by_vad
from meeting_butler.services.funasr_asr import (
    CHUNK_SIZE,
    DECODER_CHUNK_LOOK_BACK,
    ENCODER_CHUNK_LOOK_BACK,
    STRIDE_SAMPLES,
    FunAsrStreamingSpeechService,
)


def load_waveform(path: str):
    import wave

    import numpy as np

    with wave.open(path) as handle:
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, rate


def transcribe_vad(audio_path: str) -> list[dict]:
    model = FunAsrStreamingSpeechService(pace=False)._load()  # noqa: SLF001 - 复用模型加载
    waveform, rate = load_waveform(audio_path)
    islands = segment_by_vad(waveform)
    segments: list[dict] = []
    for island in islands:
        start = int(island.start_ms * rate / 1000)
        end = int(island.end_ms * rate / 1000)
        piece = waveform[start:end]
        cache: dict = {}
        texts: list[str] = []
        total = max(len(piece) // STRIDE_SAMPLES, 1)
        for index in range(total):
            chunk = piece[index * STRIDE_SAMPLES:(index + 1) * STRIDE_SAMPLES]
            if len(chunk) == 0:
                continue
            result = model.generate(
                input=chunk, cache=cache, is_final=(index == total - 1),
                chunk_size=CHUNK_SIZE,
                encoder_chunk_look_back=ENCODER_CHUNK_LOOK_BACK,
                decoder_chunk_look_back=DECODER_CHUNK_LOOK_BACK,
            )
            if result and result[0].get("text"):
                texts.append(result[0]["text"])
        text = "".join(texts).strip()
        if not text:
            continue
        segments.append({
            "start": _fmt(island.start_ms), "end": _fmt(island.end_ms), "text": text,
            "duration_ms": round(island.end_ms - island.start_ms),
        })
    return segments


def _fmt(milliseconds: float) -> str:
    seconds = max(int(milliseconds / 1000), 0)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def transcribe_stream(audio_path: str) -> list[dict]:
    service = FunAsrStreamingSpeechService(pace=False)
    finals = []
    for batch in service.transcribe_stream(audio_path):
        finals = [item for item in batch if not item.is_partial]
    return [
        {"start": item.start_time, "end": item.end_time, "text": item.text}
        for item in finals
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="转写模拟会议音频")
    parser.add_argument("--audio", default=str(ROOT / "data" / "uploads" / "sim_meeting.wav"))
    parser.add_argument("--json", default=str(ROOT / "data" / "annotation" / "sim_meeting_transcript.json"))
    parser.add_argument("--mode", default="vad", choices=["vad", "stream"])
    args = parser.parse_args(argv)

    print(f"切分方式：{args.mode}｜模型：funasr paraformer-zh-streaming")
    segments = transcribe_vad(args.audio) if args.mode == "vad" else transcribe_stream(args.audio)
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "audio": args.audio,
        "mode": args.mode,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "engine": "funasr paraformer-zh-streaming",
        "segments": segments,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"片段 {len(segments)} 条｜{sum(len(item['text']) for item in segments)} 字")
    print("-" * 60)
    for item in segments:
        print(f"[{item['start']}-{item['end']}] {item['text']}")
    print(f"\n已保存：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
