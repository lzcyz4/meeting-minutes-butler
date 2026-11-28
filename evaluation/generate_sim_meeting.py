"""用 edge-tts 生成模拟会议音频（4 个中文神经网络音色，按脚本 18 轮拼接）。

不依赖 ffmpeg：mp3 用 soundfile 解码，scipy 重采样到 16 kHz，wave 写 WAV。
用途：为 BIO 三要素评测补一场**有具名负责人与明确截止时间**的会议数据。
⚠️ 合成语音（无重叠、无背景噪声、吐字清晰）→ ASR/抽取指标偏乐观，报告中须标注为
   "合成模拟会议"，不能替代真实会议结论。

用法：python evaluation/generate_sim_meeting.py [--out data/uploads/sim_meeting.wav]
"""
from __future__ import annotations

import argparse
import asyncio
import math
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import edge_tts
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TMP = ROOT / "data" / "uploads" / "_sim_tts"
DEFAULT_OUT = ROOT / "data" / "uploads" / "sim_meeting.wav"
SAMPLE_RATE = 16000
PAUSE_SECONDS = 0.5

#: 说话人 → 音色（虚构角色，非真人音色克隆）
VOICES = {
    "张伟": "zh-CN-YunjianNeural",
    "李娜": "zh-CN-XiaoxiaoNeural",
    "王强": "zh-CN-YunxiNeural",
    "陈琳": "zh-CN-XiaoyiNeural",
}

#: 与 evaluation/sim_meeting_script.md 对应的台词（已去 Markdown 标记；动词在前便于三要素标注）
TURNS: list[tuple[str, str]] = [
    ("张伟", "嗯，人都到齐了，那咱们开个短会啊，就过一下下季度供应商协同平台上线这件事。今天只谈三块：进度、预算、还有风险，其他事会后单独说。"),
    ("王强", "我先说进度吧。核心订单模块的联调已经完成了，按计划是八月十五号上线，这块没问题。风险是供应商主数据，华东那两家合作方到现在还没确认，名单不全。"),
    ("李娜", "我这边负责补齐华东那两家合作方的联系人，这周五之前把名单发出来。"),
    ("张伟", "行，李娜负责名单。合同和价格这块，陈琳牵头确认合同和价格，李娜配合。"),
    ("陈琳", "好，我来牵头确认合同和价格。另外说明财务口径：项目总预算八十万，超支要提前报备。"),
    ("张伟", "预算上限就按八十万定了，超过必须上会。"),
    ("王强", "灰度发布预案我下周一先出初稿，需要运营给一份验收清单。"),
    ("张伟", "下周一太晚，这周五下班前给我第一版预案。"),
    ("王强", "行，这周五下班前给第一版。"),
    ("张伟", "验收清单我来列，下周三之前发给王强。"),
    ("陈琳", "成本测算表我月底前出，含税口径。"),
    ("李娜", "供应商那边我盯着，月底前把价格谈到目标区间。"),
    ("张伟", "采购部和财务每周五下午对齐一次，同步价格和成本。"),
    ("王强", "问一句，中午吃啥？……算了会后说。"),
    ("张伟", "行，那今天三件事定一下：第一，名单李娜周五前补齐；第二，合同和价格陈琳牵头，预算八十万封顶；第三，王强周五下班前出灰度预案第一版。验收清单我下周三前给。"),
    ("陈琳", "收到，我这边按这个执行。"),
    ("王强", "嗯，那我周五前把预案发群里。"),
    ("李娜", "好，名单周五前我发出来。"),
    ("张伟", "另外，上线前要组织一次全链路演练，王强负责，下月五号前完成。"),
    ("王强", "好，我来组织全链路演练，下月五号前完成。"),
    ("陈琳", "演练费用从项目预算里出，我来审批。"),
    ("张伟", "对，演练费用走预算，陈琳审批。"),
    ("李娜", "合同签署我跟进，陈琳确认完价格后我这边推进签署。"),
    ("张伟", "行，今天就到这儿，各事项按时间点推进。"),
]


def load_turn(index: int, speaker: str, text: str) -> np.ndarray:
    """读一轮合成语音 → 16 kHz 单声道 float32。"""
    mp3 = TMP / f"{index:02d}_{speaker}.mp3"
    if not mp3.exists():
        raise RuntimeError(f"缺少合成文件：{mp3}")
    data, rate = sf.read(str(mp3), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    common = math.gcd(int(rate), SAMPLE_RATE)
    return resample_poly(data, SAMPLE_RATE // common, int(rate) // common).astype(np.float32)


async def synth_all() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    for index, (speaker, text) in enumerate(TURNS):
        mp3 = TMP / f"{index:02d}_{speaker}.mp3"
        if mp3.exists() and mp3.stat().st_size > 0:
            print(f"  [{index:02d}] {speaker} 已存在，跳过合成", flush=True)
            continue
        await edge_tts.Communicate(text, VOICES[speaker]).save(str(mp3))
        print(f"  [{index:02d}] {speaker}（{VOICES[speaker]}） {mp3.stat().st_size / 1024:.0f} KB", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成模拟会议音频（合成语音）")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"合成 {len(TURNS)} 轮台词（4 个音色，轮间停顿 {PAUSE_SECONDS}s）…")
    asyncio.run(synth_all())

    silence = np.zeros(int(PAUSE_SECONDS * SAMPLE_RATE), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for index, (speaker, _text) in enumerate(TURNS):
        pieces.append(load_turn(index, speaker, ""))
        pieces.append(silence)
    audio = np.concatenate(pieces)
    peak = float(np.abs(audio).max())
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")

    with wave.open(str(out), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())

    duration = len(pcm) / SAMPLE_RATE
    print(f"\n输出：{out}｜{duration / 60:.1f} 分钟｜{out.stat().st_size / 1024 / 1024:.1f} MB")
    print("注意：合成语音（无重叠/无噪声），仅作补充覆盖度与管线验证，报告中须标注为模拟数据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
