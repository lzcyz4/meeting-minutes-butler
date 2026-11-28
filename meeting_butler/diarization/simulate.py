"""流式处理层 — 多说话人仿真语料（可复现的分离评测输入）。

说话人分离的有效性必须用「已知谁在什么时候说话」的音频来验证，而真实多人
会议录音在本课题条件下无法获取（涉及隐私，且没有人工标注）。因此这里用
**源-滤波器（source-filter）模型**合成多说话人对话，作为可复现的流程验证语料：

* **声源**：谐波叠加的浊音激励，各次谐波幅度按 ``1/k^1.5`` 衰减（对应声门
  脉冲约 -9dB/oct 的谱倾斜），基频在音节内做下倾并带随机抖动；
* **滤波器**：级联 4 个共振峰谐振器（F1–F4），幅度响应取二阶谐振子的频率
  响应，用来刻画不同说话人的声道长度与口腔形状；**每个音节随机取一个元音
  预设**（相对中性元音的共振峰缩放），使同一人不同音节的频谱也有明显起伏；
* **音节层**：每个音节独立合成后按升余弦包络拼接、中间留短静音，使波形具备
  接近真实的音节节奏与停顿；穿插少量宽带噪声音节模拟清擦音；
* **说话人差异**：不同 profile 的 F0 与共振峰频率不同（低男声约 105Hz、
  女声约 222Hz、次男声约 138Hz），这正是分离算法需要利用的线索。

**为什么必须造出「同一人也有明显差异」**：如果同一说话人各音节的频谱几乎
一样，那么「同人距离 ≈ 0」而「异性距离 > 0」，任何阈值都能轻松分开——这种
语料测不出真实性能。真实语音里同一个人的不同元音，F1 会在 300–800Hz 之间
大幅波动（比男女之间的差异还大），说话人分离真正要克服的正是这种
**说话人内差异**。因此本合成器把元音预设作为一等公民，刻意让同人内距离
进入与跨人距离可比的量级。

**必须如实说明的局限**：合成语音仍然比真实录音「干净」——真实会议存在
混响、串音、远场衰减、发音风格漂移以及同性别近音色说话人。因此本语料上的
DER 只是**流程验证指标**，不能代表真实场景性能。这与 BIO 抽取用合成语料
验证「标注 → 训练 → 评测」链路是同一处理方式，也对应开题报告「可行性分析」
中「先以公开语料完成模型预训练与流程验证」的表述。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import SAMPLE_RATE, float_to_pcm
from .timeline import TimelineSegment


@dataclass(frozen=True)
class SpeakerProfile:
    """说话人的声学画像（声源 + 声道）。"""

    label: str
    f0: float                                            # 基频（Hz）
    formants: tuple[float, float, float, float]          # F1–F4（Hz）
    bandwidths: tuple[float, ...] = (80.0, 100.0, 140.0, 200.0)
    harmonic_tilt: float = 1.5                           # 谐波衰减指数
    noise_ratio: float = 0.04                            # 谐波上叠加的微弱噪声
    gain: float = 1.0


#: 元音预设：以中性元音为基准的 (F1, F2, F3) 缩放系数与基频偏移。
#: 数值取自汉语单元音的共振峰走向——/a/ 是低元音（F1 高、F2 低），
#: /i/ 是前高元音（F1 低、F2 高），/u/ 是后高元音（F1、F2 都低）。
_VOWEL_PRESETS: tuple[tuple[float, float, float, float], ...] = (
    (1.00, 1.00, 1.00, 0.00),   # 中性 /ə/
    (1.38, 0.82, 0.96, 0.04),   # 低元音 /a/
    (0.68, 1.34, 1.06, -0.03),  # 前高元音 /i/
    (0.76, 0.68, 0.90, -0.02),  # 后高元音 /u/
    (1.12, 1.12, 1.01, 0.01),   # 中前元音 /e/
    (1.06, 0.80, 0.94, 0.02),   # 中后元音 /o/
)

#: 内置四套画像：音色从低男声到女声均匀铺开，覆盖会议里常见的分布
DEFAULT_PROFILES: tuple[SpeakerProfile, ...] = (
    SpeakerProfile(label="低男声", f0=105.0, formants=(540.0, 1090.0, 2390.0, 3300.0)),
    SpeakerProfile(label="次男声", f0=138.0, formants=(620.0, 1340.0, 2600.0, 3480.0)),
    SpeakerProfile(label="中音", f0=172.0, formants=(690.0, 1520.0, 2740.0, 3590.0)),
    SpeakerProfile(label="女声", f0=222.0, formants=(790.0, 1720.0, 2910.0, 3760.0)),
)


@dataclass(frozen=True)
class ScriptedTurn:
    """剧本中的一次发言。"""

    speaker: str          # SpeakerProfile.label
    duration_ms: int


@dataclass
class Conversation:
    """合成结果：波形 + 参考标注。"""

    waveform: np.ndarray
    reference: list[TimelineSegment]
    sample_rate: int = SAMPLE_RATE
    profiles: tuple[SpeakerProfile, ...] = ()
    noise_snr_db: float | None = None
    noise_color: str = "pink"

    @property
    def duration_ms(self) -> int:
        return int(round(self.waveform.size * 1000.0 / self.sample_rate))

    @property
    def speakers(self) -> list[str]:
        """参考标注里出现过的说话人（按首次出现顺序）。"""
        ordered: list[str] = []
        for segment in self.reference:
            if segment.speaker not in ordered:
                ordered.append(segment.speaker)
        return ordered

    @property
    def speech_ms(self) -> int:
        return sum(segment.duration_ms for segment in self.reference)

    def pcm(self) -> bytes:
        return float_to_pcm(self.waveform)


# ---------------------------------------------------------------------------
# 合成
# ---------------------------------------------------------------------------

def _resonance(freqs: np.ndarray, center: float, bandwidth: float) -> np.ndarray:
    """二阶谐振子的幅度响应（在 ``center`` 处为 1，两侧按 Q 值衰减）。"""
    quality = max(center / max(bandwidth, 1.0), 0.5)
    ratio = freqs / center
    return 1.0 / np.sqrt((1.0 - ratio ** 2) ** 2 + (ratio / quality) ** 2)


def synthesize_syllable(
    profile: SpeakerProfile,
    duration_ms: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    rng: np.random.Generator,
    unvoiced: bool = False,
) -> np.ndarray:
    """合成一个音节（升余弦包络，峰值归一到 1）。

    每个音节随机挑一个元音预设，据此缩放该说话人的中性共振峰并微调基频——
    这是让「同一人不同音节也有明显频谱起伏」的关键，否则合成语料会退化成
    「同人零距离、异性有距离」的平凡问题，测不出真实性能。

    ``unvoiced=True`` 时合成宽带噪声音节（模拟清擦音），它会被 VAD 的
    过零率与谱平坦度判据排除——这正是我们想验证的行为：说话人嵌入只应
    建立在浊音帧上，清擦音不携带可靠的说话人信息。
    """
    n = max(int(round(sample_rate * duration_ms / 1000.0)), 16)
    time_axis = np.arange(n, dtype=np.float64) / sample_rate

    f1, f2, f3, pitch_shift = _VOWEL_PRESETS[int(rng.integers(0, len(_VOWEL_PRESETS)))]
    formants = (
        profile.formants[0] * f1,
        profile.formants[1] * f2,
        profile.formants[2] * f3,
        profile.formants[3],
    )

    if unvoiced:
        source = rng.normal(size=n)
    else:
        # 基频轮廓：元音偏移 + 逐音节随机扰动 + 音节内下倾（自然语调）
        drift = float(rng.normal(0.0, 0.05))
        base = profile.f0 * (1.0 + pitch_shift + drift)
        contour = base * (1.0 - 0.12 * time_axis / max(time_axis[-1], 1e-9))
        phase = 2.0 * np.pi * np.cumsum(contour) / sample_rate
        source = np.zeros(n, dtype=np.float64)
        harmonic = 1
        # 谐波只到 7kHz：更高的分量在 16kHz 采样下对说话人判别贡献极小
        while harmonic * base < 7000.0:
            offset = rng.uniform(0.0, 2.0 * np.pi)
            source += np.sin(harmonic * phase + offset) / harmonic ** profile.harmonic_tilt
            harmonic += 1
        if profile.noise_ratio > 0.0:
            source += profile.noise_ratio * rng.normal(size=n)

    spectrum = np.fft.rfft(source)
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    response = np.ones_like(freqs)
    for center, bandwidth in zip(formants, profile.bandwidths):
        wobble = 1.0 + 0.05 * rng.normal()
        response *= _resonance(freqs, center * wobble, bandwidth)
    wave = np.fft.irfft(spectrum * response, n=n)

    envelope = np.hanning(n) if n > 2 else np.ones(n)
    wave *= envelope
    peak = float(np.max(np.abs(wave)))
    if peak > 1e-9:
        wave /= peak
    return wave * profile.gain


def synthesize_turn(
    profile: SpeakerProfile,
    duration_ms: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    rng: np.random.Generator,
    syllable_ms: tuple[int, int] = (150, 300),
    gap_ms: tuple[int, int] = (30, 100),
) -> np.ndarray:
    """合成一段连续发言（音节 + 停顿交替，总时长对齐 ``duration_ms``）。"""
    target = max(int(round(sample_rate * duration_ms / 1000.0)), 1)
    pieces: list[np.ndarray] = []
    produced = 0
    while produced < target:
        length_ms = int(rng.integers(syllable_ms[0], syllable_ms[1] + 1))
        unvoiced = bool(rng.random() < 0.12)
        syllable = synthesize_syllable(
            profile, length_ms, sample_rate=sample_rate, rng=rng, unvoiced=unvoiced,
        )
        pieces.append(syllable)
        produced += syllable.size

        silence_ms = int(rng.integers(gap_ms[0], gap_ms[1] + 1))
        silence = np.zeros(int(round(sample_rate * silence_ms / 1000.0)), dtype=np.float64)
        pieces.append(silence)
        produced += silence.size

    wave = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float64)
    return wave[:target] if wave.size > target else np.pad(wave, (0, target - wave.size))


def colored_noise(
    num_samples: int,
    rng: np.random.Generator,
    *,
    color: str = "pink",
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """生成有色噪声（默认粉红噪声，幅度谱 ∝ 1/√f）。

    为什么默认不是白噪声：会议室底噪主要来自空调、风机与设备嗡鸣，能量集中在
    低频，接近粉红噪声；白噪声是全频段等能量的理想化干扰，在同样「总能量
    信噪比」下对语音频段的淹没程度远高于真实底噪，用它做基准会把 VAD 的可达
    性能压得过低。两种噪声都支持，白噪声用于「更严苛」的对照场景。
    """
    white = rng.normal(size=num_samples)
    if color != "pink" or num_samples == 0:
        return white
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples, 1.0 / sample_rate)
    # 幅度谱按 1/√f 衰减，并把 20Hz 以下抬平避免直流分量被无限放大
    tilt = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    tilt = tilt / tilt.max()
    return np.fft.irfft(spectrum * tilt, n=num_samples)


def mix_noise(
    waveform: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    *,
    color: str = "pink",
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """按给定信噪比叠加背景噪声（信噪比按总能量定义）。"""
    if waveform.size == 0:
        return waveform
    signal_rms = float(np.sqrt(np.mean(np.square(waveform))))
    if signal_rms <= 1e-9:
        return waveform
    noise = colored_noise(waveform.size, rng, color=color, sample_rate=sample_rate)
    noise_rms = float(np.sqrt(np.mean(np.square(noise))))
    target_noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    mixed = waveform + noise * (target_noise_rms / max(noise_rms, 1e-12))
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed / peak * 0.98
    return mixed


def synthesize_conversation(
    script: list[ScriptedTurn],
    profiles: tuple[SpeakerProfile, ...] = DEFAULT_PROFILES,
    *,
    sample_rate: int = SAMPLE_RATE,
    turn_gap_ms: int = 350,
    seed: int = 42,
    snr_db: float | None = None,
    noise_color: str = "pink",
) -> Conversation:
    """按剧本合成一场多说话人对话，并产出逐句的参考标注。"""
    rng = np.random.default_rng(seed)
    profile_map = {profile.label: profile for profile in profiles}

    waveforms: list[np.ndarray] = []
    reference: list[TimelineSegment] = []
    cursor_ms = 0

    for turn in script:
        profile = profile_map.get(turn.speaker)
        if profile is None:
            raise KeyError(f"剧本引用了未定义的说话人：{turn.speaker}")

        if cursor_ms > 0:
            silence = np.zeros(
                int(round(sample_rate * turn_gap_ms / 1000.0)), dtype=np.float64,
            )
            waveforms.append(silence)
            cursor_ms += turn_gap_ms

        wave = synthesize_turn(profile, turn.duration_ms, sample_rate=sample_rate, rng=rng)
        waveforms.append(wave)
        end_ms = cursor_ms + int(round(wave.size * 1000.0 / sample_rate))
        reference.append(TimelineSegment(start_ms=cursor_ms, end_ms=end_ms, speaker=profile.label))
        cursor_ms = end_ms

    merged = np.concatenate(waveforms) if waveforms else np.zeros(0, dtype=np.float64)
    if snr_db is not None:
        merged = mix_noise(merged, snr_db, rng, color=noise_color, sample_rate=sample_rate)

    return Conversation(
        waveform=merged,
        reference=relabel_by_appearance(reference),
        sample_rate=sample_rate,
        profiles=profiles,
        noise_snr_db=snr_db,
        noise_color=noise_color,
    )


def scripted_conversation(
    *,
    turns: int = 12,
    speakers: int = 3,
    seed: int = 42,
    turn_ms: tuple[int, int] = (2600, 5200),
    turn_gap_ms: int = 350,
    snr_db: float | None = None,
    noise_color: str = "pink",
    profiles: tuple[SpeakerProfile, ...] = DEFAULT_PROFILES,
) -> Conversation:
    """随机生成一场「轮流发言」的会议并合成音频。

    发言顺序随机（同一人可连续说两轮，模拟实际会议的抢话与补充），
    因此参考标注里会出现「同一标签的相邻区间」——这恰好检验分离器能否
    在发言间隙后仍把同一个人判回同一标签。
    """
    if not 1 <= speakers <= len(profiles):
        raise ValueError(f"说话人数需在 1–{len(profiles)} 之间，收到 {speakers}")
    rng = np.random.default_rng(seed)
    chosen = list(profiles[:speakers])

    script: list[ScriptedTurn] = []
    last = -1
    for _ in range(turns):
        index = int(rng.integers(0, speakers))
        # 相邻两轮尽量换人（85% 概率），保留少量连说以贴近真实会议
        if index == last and speakers > 1 and rng.random() < 0.85:
            index = (index + 1 + int(rng.integers(0, speakers - 1))) % speakers
        last = index
        script.append(ScriptedTurn(
            speaker=chosen[index].label,
            duration_ms=int(rng.integers(turn_ms[0], turn_ms[1] + 1)),
        ))

    return synthesize_conversation(
        script, tuple(chosen), turn_gap_ms=turn_gap_ms, seed=seed,
        snr_db=snr_db, noise_color=noise_color,
    )


def relabel_by_appearance(reference: list[TimelineSegment]) -> list[TimelineSegment]:
    """把参考标注的说话人重编为 ``SPK-1``/``SPK-2``…（按首次出现顺序）。

    只为让评测输出便于人读：DER 本身对标签命名不敏感（会比较最优映射），
    但「参考 SPK-1 在 0–3 秒」远比「参考 低男声在 0–3 秒」更容易核对。
    """
    mapping: dict[str, str] = {}
    relabeled: list[TimelineSegment] = []
    for segment in reference:
        if segment.speaker not in mapping:
            mapping[segment.speaker] = f"SPK-{len(mapping) + 1}"
        relabeled.append(TimelineSegment(
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            speaker=mapping[segment.speaker],
        ))
    return relabeled
