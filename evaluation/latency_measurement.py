"""评估 — 实时流式转写的端到端时延实测（讯飞 RTASR 真实链路）。

对应开题报告「三、研究内容 1」的「目标延迟 1–2 秒（以实测为准）」与「研究内容 4」
的「实测流式转写的时延」。此前 `evaluation/metrics.py` 只测了纪要生成环节（自述
「不含网络 ASR」），本脚本走**真实 WebSocket 链路**测端到端时延。

测量原理
--------
音频按 40 ms / 1280 字节的节奏推送，因此**墙钟时间即音频位置**（误差 ≤ 1 帧）。
对每一个回传事件记下到达时刻，与该事件文本在音频时间轴上的结束位置 ``ed`` 相减：

    时延(ms) = (到达时刻 − 推流起点) × 1000 − ed

即「该句音频播到 ed 处之后，文字又过了多久才回传」。对 partial 给出识别中文本的
滞后，对 final 给出句子锁定（可触发抽取）的滞后。

    python evaluation/latency_measurement.py                      # 默认用 data/uploads/huiyi.wav
    python evaluation/latency_measurement.py --audio xxx.wav --max-seconds 60
"""
from __future__ import annotations

import argparse
import bisect
import json
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from meeting_butler.audio import FRAME_INTERVAL, FRAME_SIZE, read_pcm_from_file
from meeting_butler.config import load_config
from meeting_butler.services.asr import XunfeiRealtimeSpeechService

RESULT_PATH = Path(__file__).resolve().parent / "last_latency.json"
BYTES_PER_MS = 32  # 16 kHz × 16 bit × 单声道

try:  # 中文表格在 Windows 控制台按 UTF-8 输出
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q / 100.0 * (len(ordered) - 1)))))
    return ordered[index]


def stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 1),
        "p50": round(percentile(values, 50) or 0.0, 1),
        "p90": round(percentile(values, 90) or 0.0, 1),
        "max": round(max(values), 1),
        "min": round(min(values), 1),
    }


class LatencyProbe:
    """最小可用的 RTASR 客户端：自己控帧速、自己打时间戳，便于精确计时。"""

    def __init__(self, app_id: str, api_key: str):
        self.service = XunfeiRealtimeSpeechService(app_id, api_key, role_separation=False)
        self.events: list[dict] = []
        self.send_marks: list[float] = []
        self.done = threading.Event()
        self.handshake = threading.Event()
        self.t_start: float | None = None
        self.t_audio_done: float | None = None
        self.error: str | None = None

    def audio_position_ms(self, arrival: float) -> float:
        """某时刻**已推送音频**在时间轴上的位置（毫秒）。

        不能用「墙钟 − 起点」代替：长音频下推送线程会被调度/网络拖慢（实测单帧最大
        间隔可达 70ms），累计漂移数秒；直接用墙钟会把漂移算进时延，导致系统性高估。
        这里按 ``send_marks``（每帧推送时刻）二分，得到该时刻真正推完的音频位置。
        """
        if not self.send_marks or self.t_start is None:
            return 0.0
        count = bisect.bisect_right(self.send_marks, arrival - self.t_start)
        return count * FRAME_INTERVAL * 1000.0

    def run(self, pcm: bytes, *, idle_seconds: float = 60.0) -> list[dict]:
        import websocket

        url = self.service._build_ws_url()

        def on_message(_ws, message: str) -> None:
            try:
                payload = json.loads(message)
            except json.JSONDecodeError:
                return
            action = payload.get("action")
            if action == "started" and payload.get("code") == "0":
                self.handshake.set()
            elif action == "result" and payload.get("code") == "0":
                text, bg, ed, seg_type = XunfeiRealtimeSpeechService._extract_text(payload["data"])
                self.events.append({
                    "arrival": time.monotonic(),
                    "text": text,
                    "bg": bg,
                    "ed": ed,
                    "kind": "final" if str(seg_type) == "0" else "partial",
                })
            elif action == "error":
                self.error = f"{payload.get('desc', '未知错误')}（code={payload.get('code')}）"
                self.done.set()

        def on_error(_ws, error: Exception) -> None:
            text = str(error)
            if any(token in text for token in ("opcode=8", "rcode=1000", "rcode=1001", "ConnectionClosed")):
                return  # 正常关闭帧
            self.error = text
            self.done.set()

        def on_close(_ws, _status, _message) -> None:
            self.done.set()

        def on_open(ws) -> None:
            def _send() -> None:
                if not self.handshake.wait(timeout=10):
                    self.error = "WebSocket 握手超时（检查网络或凭据）"
                    self.done.set()
                    return
                self.t_start = time.monotonic()
                for offset in range(0, len(pcm), FRAME_SIZE):
                    chunk = pcm[offset:offset + FRAME_SIZE]
                    if len(chunk) < FRAME_SIZE:
                        chunk += b"\x00" * (FRAME_SIZE - len(chunk))
                    ws.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
                    self.send_marks.append(time.monotonic() - self.t_start)
                    time.sleep(FRAME_INTERVAL)
                self.t_audio_done = time.monotonic()
                ws.send(json.dumps({"end": True}))

            threading.Thread(target=_send, daemon=True).start()

        app = websocket.WebSocketApp(
            url, on_open=on_open, on_message=on_message, on_error=on_error, on_close=on_close
        )
        threading.Thread(target=app.run_forever, daemon=True).start()
        self.done.wait(timeout=len(pcm) / (BYTES_PER_MS * 1000.0) + idle_seconds)
        try:
            app.close()
        except Exception:
            pass
        return self.events


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="实时流式转写端到端时延实测")
    parser.add_argument("--audio", default=str(ROOT / "data" / "uploads" / "huiyi.wav"))
    parser.add_argument("--max-seconds", type=float, default=0.0, help="只测前 N 秒（0 = 全片）")
    parser.add_argument("--json", default=str(RESULT_PATH))
    args = parser.parse_args(argv)

    audio = Path(args.audio)
    if not audio.exists():
        print(f"未找到音频：{audio}")
        return 1

    config = load_config()
    if not config["app_id"] or not config["asr_key"]:
        print("缺少讯飞凭据（IFLYTEK_APP_ID / IFLYTEK_ASR_SECRET_KEY），无法做真实链路时延实测。")
        return 1

    pcm = read_pcm_from_file(str(audio))
    if args.max_seconds:
        pcm = pcm[: int(args.max_seconds * BYTES_PER_MS * 1000)]
    duration_s = len(pcm) / (BYTES_PER_MS * 1000.0)

    print("=== 实时流式转写端到端时延实测（讯飞 RTASR 真实链路） ===")
    print(f"音频 {audio.name}｜时长 {duration_s:.1f}s｜帧 {FRAME_SIZE}B / {FRAME_INTERVAL * 1000:.0f}ms")
    print()

    probe = LatencyProbe(config["app_id"], config["asr_key"])
    started = time.monotonic()
    events = probe.run(pcm)
    wall = time.monotonic() - started
    if probe.error:
        print(f"⚠️ 链路报错：{probe.error}")
    if probe.t_start is None or not events:
        print("没有收到任何识别事件，无法计算时延。")
        return 1

    # 时延 = 该事件到达时**已推送**的音频位置 − 该事件文本的音频结束位置 ed
    rows = []
    for event in events:
        position_ms = probe.audio_position_ms(event["arrival"])
        rows.append({
            "kind": event["kind"],
            "bg": event["bg"],
            "ed": event["ed"],
            "arrival_s": round(event["arrival"] - probe.t_start, 3),
            "lag_ms": round(position_ms - event["ed"], 1),
            "text_len": len(event["text"]),
            "text": event["text"][:60],
        })

    partials = [row["lag_ms"] for row in rows if row["kind"] == "partial" and row["text_len"]]
    finals = [row["lag_ms"] for row in rows if row["kind"] == "final" and row["text_len"]]
    with_text = [row for row in rows if row["text_len"]]
    first_text = with_text[0] if with_text else None
    last_final = next((row for row in reversed(rows) if row["kind"] == "final" and row["text_len"]), None)

    intervals = [
        round((b - a) * 1000.0, 2) for a, b in zip(probe.send_marks, probe.send_marks[1:])
    ]
    send_duration_ms = round(probe.send_marks[-1] * 1000.0, 1) if probe.send_marks else 0.0
    drift_ms = round(send_duration_ms - duration_s * 1000.0, 1)
    tail_ms = None
    if probe.t_audio_done is not None and last_final is not None:
        tail_ms = round(
            last_final["arrival_s"] * 1000.0 - (probe.t_audio_done - probe.t_start) * 1000.0, 1
        )

    print(f"{'指标':<28}{'样本':>6}{'均值':>9}{'P50':>9}{'P90':>9}{'最大':>9}")
    print("-" * 70)
    for label, values in (("partial 滞后", partials), ("final 锁定滞后", finals)):
        row = stats(values)
        if row["count"]:
            print(f"{label:<28}{row['count']:>6}{row['mean']:>9.0f}{row['p50']:>9.0f}"
                  f"{row['p90']:>9.0f}{row['max']:>9.0f}")
    if first_text:
        print(f"{'首字延迟':<28}{1:>6}{first_text['lag_ms']:>9.0f}{'':>9}{'':>9}{'':>9}")
    print()
    print(f"事件总数 {len(rows)}（partial {sum(1 for r in rows if r['kind'] == 'partial')}"
          f" / final {sum(1 for r in rows if r['kind'] == 'final')}）"
          f"｜带文本 {len(with_text)}")
    print(f"帧推送节奏 均值 {sum(intervals) / len(intervals):.1f}ms"
          f" / 最大 {max(intervals):.1f}ms（目标 {FRAME_INTERVAL * 1000:.0f}ms）"
          f"｜推流漂移 {drift_ms:+.0f}ms")
    if tail_ms is not None:
        print(f"推流结束→末句锁定 约 {tail_ms:.0f}ms")
    print(f"链路总耗时 {wall:.1f}s（音频 {duration_s:.1f}s）")
    try:
        print("样例文本：" + " / ".join(row["text"][:16] for row in with_text[:6]))
    except Exception:
        pass

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "audio": {
            "path": str(audio.relative_to(ROOT)) if audio.is_relative_to(ROOT) else str(audio),
            "duration_s": round(duration_s, 2),
            "frame_bytes": FRAME_SIZE,
            "frame_interval_ms": FRAME_INTERVAL * 1000,
        },
        "protocol": (
            "音频按 40ms/1280B 推送；时延 = 事件到达时**已推送音频**的时间轴位置 − 该事件文本的 ed。"
            "位置按每帧实际推送时刻二分求得——不用墙钟，以免把推流漂移（长音频实测可达数秒）算进时延。"
            "partial 为识别中文本滞后，final 为句子锁定（可触发抽取）滞后。"
        ),
        "metrics_ms": {
            "first_text": first_text["lag_ms"] if first_text else None,
            "partial": stats(partials),
            "final": stats(finals),
            "send_interval": {
                "mean": round(sum(intervals) / len(intervals), 2) if intervals else None,
                "max": round(max(intervals), 2) if intervals else None,
                "target": FRAME_INTERVAL * 1000,
                "drift_ms": drift_ms,
            },
            "tail_to_last_final": tail_ms,
        },
        "counts": {
            "events": len(rows),
            "partial": sum(1 for row in rows if row["kind"] == "partial"),
            "final": sum(1 for row in rows if row["kind"] == "final"),
            "with_text": len(with_text),
        },
        "wall_clock_s": round(wall, 2),
        "events": rows,
        "error": probe.error,
    }
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已落盘：{args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
