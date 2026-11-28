"""评估数据获取 — 下载公开中文会议语料（AliMeeting 测试集）的评测子集。

来源：Hugging Face 镜像仓库 `ggfox00000/dia-alimeeting-test`（AliMeeting / M2MeT 测试集）。
只取其中**若干场**（默认 3 场远场 8 通道录音 + 对应 RTTM 官方参考标注），用于在真实
会议音频上实测说话人分离 DER（见 `evaluation/diarization_public_eval.py`）。

落盘位置 `data/public_corpus/` 已被 .gitignore 忽略（`data/`），不会进入版本库。

    python evaluation/fetch_public_corpus.py            # 默认 3 场
    python evaluation/fetch_public_corpus.py --count 5  # 取 5 场
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
NO_PROXY = {"http": None, "https": None}
REPO = "ggfox00000/dia-alimeeting-test"
API = f"https://hf-mirror.com/api/datasets/{REPO}/tree/main?recursive=true"
BASE = f"https://hf-mirror.com/datasets/{REPO}/resolve/main"
OUT = ROOT / "data" / "public_corpus"


def fetch(url: str, dest: Path, *, chunk: int = 1 << 20) -> int:
    """断点友好的流式下载；已存在且非空则跳过。"""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  跳过（已存在）{dest.name}  {dest.stat().st_size / 2**20:.1f} MB")
        return dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    started = time.time()
    got = 0
    with requests.get(url, stream=True, timeout=180, proxies=NO_PROXY) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        with tmp.open("wb") as handle:
            for block in resp.iter_content(chunk):
                handle.write(block)
                got += len(block)
                if total and got % (20 << 20) < chunk:
                    speed = got / 2**20 / max(time.time() - started, 1e-6)
                    print(f"    {got / 2**20:7.1f}/{total / 2**20:.1f} MB  {speed:5.2f} MB/s")
    tmp.replace(dest)
    speed = got / 2**20 / max(time.time() - started, 1e-6)
    print(f"  完成 {dest.name}  {got / 2**20:.1f} MB  {speed:.2f} MB/s")
    return got


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 AliMeeting 评测子集")
    parser.add_argument("--count", type=int, default=3, help="取几场会议")
    args = parser.parse_args()

    entries = [
        item for item in requests.get(API, timeout=60, proxies=NO_PROXY).json()
        if item.get("type") == "file"
    ]
    far_wavs = sorted(
        (item for item in entries
         if item["path"].startswith("audio/far/") and item["path"].endswith(".wav")),
        key=lambda item: item["path"],
    )
    rttms = {
        item["path"].split("/")[-1].replace(".rttm", ""): item
        for item in entries if item["path"].startswith("rttm/far/")
    }

    picked = far_wavs[: args.count]
    print(f"远端远场录音 {len(far_wavs)} 场，本次取 {len(picked)} 场：")
    for item in picked:
        print(f"  {item['path']}  {item['size'] / 2**20:.1f} MB")

    total = 0
    for item in picked:
        meeting = Path(item["path"]).stem
        total += fetch(f"{BASE}/{item['path']}", OUT / "audio" / f"{meeting}.wav")
        ref = rttms.get(meeting)
        if ref is None:
            print(f"  ⚠️ 未找到 {meeting} 的 RTTM，跳过该场")
            continue
        total += fetch(f"{BASE}/{ref['path']}", OUT / "rttm" / f"{meeting}.rttm")

    (OUT / "SOURCE.md").write_text(
        "# 公开语料子集（AliMeeting 测试集）\n\n"
        f"- 来源：Hugging Face 镜像 `{REPO}`（AliMeeting / M2MeT 挑战赛测试集）\n"
        "- 内容：`audio/` 远场 8 通道 16 kHz 录音（每场约 470 MB）+ `rttm/` 官方说话人参考标注\n"
        "- 用途：在**真实会议音频**上实测说话人分离 DER（对应开题报告研究内容 1/4）\n"
        "- 评测口径：本项目为单通道链路，故取 8 通道中的**第 0 通道**（单远端麦克风设定）\n"
        "- 本目录已被 .gitignore 忽略（`data/`），不入版本库；\n"
        "  重新获取：`python evaluation/fetch_public_corpus.py --count 3`\n",
        encoding="utf-8",
    )
    print(f"\n合计 {total / 2**20:.1f} MB → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
