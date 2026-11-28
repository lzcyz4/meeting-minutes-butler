"""流式处理层 — 帧级声学特征与语音活动检测（纯 numpy）。

对应开题报告「研究内容（1）实时语音流接入与说话人分离」中的
「音频归一化 → 语音活动检测」两步，以及「研究方法（2）」的
「配合语音活动检测切分音频」：

* **分帧**：16kHz 单声道 PCM 按 25ms 窗长 / 10ms 帧移切分（60% 重叠）；
* **特征**：预加重 → 汉明窗 → 功率谱 → Mel 滤波器组 → 对数 → DCT → MFCC，
  并派生基频 F0 与逐帧能量；
* **VAD**：以「短时能量 + 过零率 + 谱平坦度」三判据联合标记浊音帧。
  会议录音中静音段能量低、环境噪声谱平坦度高、清擦音过零率高，
  三者叠加即可稳定圈出可用的浊音帧，为说话人嵌入提供干净输入。

为什么不引入 librosa / python_speech_features：本项目只需要 MFCC 这一支，
而 Mel 滤波器组、DCT-II、一阶差分都可由 numpy 直接表达。自行实现既避免
为单个特征拖入整套音频处理栈（与开题报告「保持技术栈不做无谓替换」一致），
也让「自建流式处理层」名副其实。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# 目标音频规格（与 audio.py 的 TARGET_* 保持一致）
SAMPLE_RATE = 16000
SAMPLE_WIDTH_BYTES = 2
BYTES_PER_MS = SAMPLE_RATE * SAMPLE_WIDTH_BYTES // 1000  # 32 字节/毫秒


@dataclass(frozen=True)
class FeatureConfig:
    """帧级特征与 VAD 参数。

    默认值取语音信号处理的经典配置：25ms 窗 / 10ms 帧移（既能覆盖一个
    基音周期，又保证 100 帧/秒的时间分辨率）、26 维 Mel、13 维 MFCC。
    """

    sample_rate: int = SAMPLE_RATE
    frame_len: int = 400            # 25ms
    hop_len: int = 160             # 10ms
    n_fft: int = 512
    n_mels: int = 26
    n_mfcc: int = 13
    fmin: float = 20.0
    fmax: float = 7600.0
    pre_emphasis: float = 0.97
    lifter: int = 22
    # 谱减法（噪声鲁棒）：以各频点的时间低分位作为噪声底估计并做减法
    spectral_subtraction: bool = True
    sub_noise_percentile: float = 10.0   # 各频点取该分位作为噪声估计（最小统计法）
    sub_floor_ratio: float = 0.05        # 谱底：保留该比例的原始功率，抑制「音乐噪声」
    # VAD 三判据
    vad_floor_db: float = -32.0     # 相对本段 95 分位能量的门限（自适应增益）
    vad_noise_margin_db: float = 6.0   # 需高出本段噪声底的分贝数
    vad_floor_cap_db: float = -8.0     # 门限相对峰值的最紧上限（防全语音段被误杀）
    vad_zcr_max: float = 0.35       # 过零率上限：超过多为清擦音或宽带噪声
    vad_zcr_span: float = 0.10      # 噪声底过零率之上的额外余量（自适应门限用）
    vad_zcr_ceiling: float = 0.85   # 自适应门限的上限（再高则该判据无区分力）
    vad_flatness_max: float = 0.5   # 谱平坦度上限：接近 1 即近似白噪声
    # 基频搜索范围（覆盖成年男声到女声）
    f0_min: float = 70.0
    f0_max: float = 350.0
    f0_voicing_min: float = 0.35    # 归一化自相关峰下限，低于此视为不可靠
    f0_frame_len: int = 960         # 基频专用窗长（60ms，低音也够 4 个周期）
    yin_threshold: float = 0.28     # 累积均值归一化差值函数的周期门限，越小越严
    vad_periodicity_min: float = 0.20   # VAD 的周期性判据门限（噪声几乎没有稳定周期）

    @property
    def frame_ms(self) -> float:
        return self.frame_len * 1000.0 / self.sample_rate

    @property
    def hop_ms(self) -> float:
        return self.hop_len * 1000.0 / self.sample_rate


@dataclass(frozen=True)
class FrameFeatures:
    """一段音频的逐帧特征集合（帧级，尚未聚合到段级）。"""

    mfcc: np.ndarray        # (T, n_mfcc)
    energy_db: np.ndarray   # (T,)
    zcr: np.ndarray         # (T,)
    flatness: np.ndarray    # (T,)
    voiced: np.ndarray      # (T,) bool
    f0: np.ndarray          # (T,) Hz；未检出为 NaN

    @property
    def num_frames(self) -> int:
        return int(self.mfcc.shape[0])

    @property
    def num_voiced(self) -> int:
        return int(np.count_nonzero(self.voiced))

    @property
    def speech_ratio(self) -> float:
        """浊音帧占比：用于判断该段是否含足够语音（低于阈值则不参与聚类）。"""
        if self.num_frames == 0:
            return 0.0
        return self.num_voiced / self.num_frames

    @property
    def reliable_f0(self) -> np.ndarray:
        """可靠基频序列（浊音且自相关峰达标）。"""
        mask = self.voiced & np.isfinite(self.f0)
        return self.f0[mask]


# ---------------------------------------------------------------------------
# PCM ↔ 波形
# ---------------------------------------------------------------------------

def pcm_to_float(pcm: bytes) -> np.ndarray:
    """16bit 小端 PCM 字节流 → ``[-1, 1)`` 的 float64 波形。"""
    if not pcm:
        return np.zeros(0, dtype=np.float64)
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0


def float_to_pcm(waveform: np.ndarray) -> bytes:
    """``[-1, 1)`` 波形 → 16bit 小端 PCM 字节流（超出范围自动截断）。"""
    clipped = np.clip(np.asarray(waveform, dtype=np.float64), -1.0, 0.999969)
    return (clipped * 32768.0).astype("<i2").tobytes()


def apply_pre_emphasis(signal: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """一阶高通预加重：补偿发音时声门激励带来的 -6dB/oct 谱倾斜。"""
    if coeff <= 0.0 or signal.size == 0:
        return signal
    out = np.empty_like(signal)
    out[0] = signal[0]
    out[1:] = signal[1:] - coeff * signal[:-1]
    return out


def frame_signal(signal: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """把连续波形切成 ``(T, frame_len)`` 的帧矩阵（不足一帧时右侧补零）。"""
    if signal.size == 0:
        return np.zeros((1, frame_len), dtype=np.float64)
    if signal.size < frame_len:
        signal = np.pad(signal, (0, frame_len - signal.size))
    usable = 1 + (signal.size - frame_len) // hop_len
    view = np.lib.stride_tricks.sliding_window_view(signal, frame_len)[::hop_len]
    return np.ascontiguousarray(view[:max(usable, 1)])


# ---------------------------------------------------------------------------
# 频域工具（滤波器组 / DCT / 差分）
# ---------------------------------------------------------------------------

def hz_to_mel(freq):
    """Hz → Mel（O'Shaughnessy 常用式，与人耳低频分辨率一致）。"""
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def mel_to_hz(mel):
    """Mel → Hz。"""
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 26,
    fmin: float = 20.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    """三角 Mel 滤波器组，形状 ``(n_mels, n_fft // 2 + 1)``。

    按 Slaney 带宽做能量归一化，避免高频滤波器因频带更宽而权重偏大。
    返回缓存的只读数组，调用方不得原地修改。
    """
    n_bins = n_fft // 2 + 1
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * edges / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_bins - 1)

    bank = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        center = max(center, left + 1)
        right = min(max(right, center + 1), n_bins)
        if center > left:
            bank[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            bank[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)

    enorm = 2.0 / (edges[2:n_mels + 2] - edges[:n_mels])
    bank *= enorm[:, None]
    bank.setflags(write=False)
    return bank


@lru_cache(maxsize=8)
def dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    """正交 DCT-II 基，形状 ``(n_out, n_in)``；第 0 行已乘 ``1/sqrt(2)``。"""
    k = np.arange(n_out, dtype=np.float64)[:, None]
    n = np.arange(n_in, dtype=np.float64)[None, :]
    basis = np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * n_in)) * np.sqrt(2.0 / n_in)
    basis[0, :] *= np.sqrt(0.5)
    basis.setflags(write=False)
    return basis


@lru_cache(maxsize=8)
def lifter_window(n_coeffs: int, lifter: int) -> np.ndarray:
    """倒谱提升窗：压低高倒谱系数（其方差大且对噪声敏感）。"""
    if lifter <= 0:
        window = np.ones(n_coeffs, dtype=np.float64)
    else:
        k = np.arange(n_coeffs, dtype=np.float64)
        window = 1.0 + (lifter / 2.0) * np.sin(np.pi * k / lifter)
    window.setflags(write=False)
    return window


@lru_cache(maxsize=8)
def hamming_window(frame_len: int) -> np.ndarray:
    """汉明窗：抑制分帧造成的频谱泄漏。"""
    if frame_len <= 1:
        window = np.ones(max(frame_len, 1), dtype=np.float64)
    else:
        n = np.arange(frame_len, dtype=np.float64)
        window = 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (frame_len - 1))
    window.setflags(write=False)
    return window


def power_spectrum(windowed_frames: np.ndarray, n_fft: int) -> np.ndarray:
    """已加窗帧矩阵 → 单边功率谱 ``(T, n_fft // 2 + 1)``。"""
    spectrum = np.fft.rfft(windowed_frames, n=n_fft, axis=1)
    return np.abs(spectrum) ** 2


def delta(features: np.ndarray, width: int = 9) -> np.ndarray:
    """一阶差分（回归口径），刻画特征的帧间动态。"""
    arr = np.atleast_2d(np.asarray(features, dtype=np.float64))
    if width <= 1 or arr.shape[0] < 2:
        return np.zeros_like(arr)
    half = width // 2
    denom = 2.0 * sum(i * i for i in range(1, half + 1))
    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    out = np.zeros_like(arr)
    length = arr.shape[0]
    for i in range(1, half + 1):
        out += i * (padded[half + i: half + i + length] - padded[half - i: half - i + length])
    return out / denom


def subtract_noise_floor(power: np.ndarray, config: FeatureConfig | None = None) -> np.ndarray:
    """谱减法：减去各频点的时间低分位（最小统计噪声估计）。

    **为什么需要它**：会议室底噪（空调、风机）能量集中在低频，而低频段的能量
    恰好主导 MFCC 的前几阶系数——也就是最主要的说话人线索。实测中，信噪比
    20dB 时同一位说话人两次发言的嵌入距离会被噪声从 0.01 抬到 0.12，远大于
    不同说话人之间的距离（0.10），任何阈值都无法把它们分开。

    噪声底用「各频点功率在时间轴上的低分位」估计：语音在每个频点上的能量都
    随时间起伏，取值较低的时刻近似只有噪声。这个估计不依赖 VAD，也不要求片段
    里存在纯静音帧，因此对「整段都在说话」的片段同样可用。减法后保留
    ``sub_floor_ratio`` 比例的原始功率作谱底，避免出现「音乐噪声」那种
    忽隐忽现的人工残留。
    """
    cfg = config or FeatureConfig()
    if not cfg.spectral_subtraction or power.size == 0:
        return power
    noise = np.percentile(power, cfg.sub_noise_percentile, axis=0, keepdims=True)
    floor = cfg.sub_floor_ratio * power
    return np.maximum(power - noise, floor)


def log_mel_spectrogram(signal: np.ndarray, config: FeatureConfig | None = None) -> np.ndarray:
    """对数 Mel 谱 ``(T, n_mels)``（已含预加重、加窗、滤波器组）。"""
    cfg = config or FeatureConfig()
    signal = apply_pre_emphasis(signal, cfg.pre_emphasis)
    frames = frame_signal(signal, cfg.frame_len, cfg.hop_len)
    power = power_spectrum(frames * hamming_window(cfg.frame_len), cfg.n_fft)
    power = subtract_noise_floor(power, cfg)
    bank = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    return np.log(power @ bank.T + 1e-10)


def mfcc(signal: np.ndarray, config: FeatureConfig | None = None) -> np.ndarray:
    """Mel 频率倒谱系数 ``(T, n_mfcc)``。"""
    cfg = config or FeatureConfig()
    log_mel = log_mel_spectrogram(signal, cfg)
    coeffs = log_mel @ dct_matrix(cfg.n_mfcc, cfg.n_mels).T
    return coeffs * lifter_window(cfg.n_mfcc, cfg.lifter)[None, :]


# ---------------------------------------------------------------------------
# 语音活动检测
# ---------------------------------------------------------------------------

def frame_energy_db(frames: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """逐帧短时能量（dB FS）。"""
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + eps * eps)
    return 20.0 * np.log10(rms + eps)


def zero_crossing_rate(frames: np.ndarray) -> np.ndarray:
    """逐帧过零率；浊音低、清擦音与宽带噪声高。"""
    signs = frames >= 0.0
    return np.mean(signs[:, 1:] != signs[:, :-1], axis=1)


def spectral_flatness(power: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """谱平坦度（几何均值 / 算术均值）；白噪声接近 1，浊音远小于 1。"""
    safe = power + eps
    geometric = np.exp(np.mean(np.log(safe), axis=1))
    arithmetic = np.mean(safe, axis=1)
    return geometric / (arithmetic + eps)


def voiced_mask(
    energy_db: np.ndarray,
    zcr: np.ndarray,
    flatness: np.ndarray,
    config: FeatureConfig | None = None,
    voicing: np.ndarray | None = None,
) -> np.ndarray:
    """多判据联合的浊音帧标记。

    **能量门限取双侧约束**：一是「本段 95 分位能量 + ``vad_floor_db``」，
    使判定不受录音音量/增益影响（不同设备录制的会议音量差异很大）；二是
    「本段噪声底 + ``vad_noise_margin_db``」，噪声底由能量最低的 15% 帧
    估计。只用第一条会在有噪声时失效——实测中空调噪声的帧能量距语音峰值
    仅 25–30dB，宽松的单一门限会把噪声帧全部放进语音岛，导致相邻两人
    的发言被并成一段，分离直接失效。第二条门限把噪声挡在外面，但它可能
    在「整段都是语音、没有静音」时过度收紧，故再用 ``vad_floor_cap_db``
    限制门限相对峰值的最大距离。

    **周期性判据（``voicing``）是噪声场景下最可靠的一条。** 实测 10dB 粉红
    噪声下，语音帧能量的中位数只比噪声帧高 0.8dB——此时**不存在**任何能分
    开两者的能量门限，再怎么调参也没有意义。周期性不同：噪声没有稳定周期，
    自相关峰几乎恒在 0.15 以下，而语音显著更高。因此把它作为独立判据加进来，
    专门负责能量失效的那一档。判据之间是「与」的关系：任何一条给出「不像语音」
    的证据都能否决，宁可漏掉几个弱辅音帧（可由 ``fill_short_gaps`` 补齐），
    也不要把噪声帧混进说话人嵌入。

    **过零率门限自适应于噪声底**：过零率的绝对阈值只在安静环境下成立。
    安静时噪声底过零率为 0，门限自动落到 ``vad_zcr_max``；有噪声时按噪声底
    的**中位数**上浮 ``vad_zcr_span``。注意这里取中位数而不是高分位数——分位数
    取的越高，门限就越宽松，在噪声环境下反而会把「和噪声一样毛糙」的帧放进来，
    与本判据的初衷相反。
    """
    cfg = config or FeatureConfig()
    if energy_db.size == 0:
        return np.zeros(0, dtype=bool)

    peak = float(np.percentile(energy_db, 95))
    noise_level = float(np.percentile(energy_db, 15))
    threshold = max(peak + cfg.vad_floor_db, noise_level + cfg.vad_noise_margin_db)
    threshold = min(threshold, peak + cfg.vad_floor_cap_db)
    loud = energy_db >= threshold

    quiet = energy_db <= noise_level
    if np.any(quiet):
        noise_zcr = float(np.median(zcr[quiet]))
    else:
        noise_zcr = 0.0
    zcr_limit = float(np.clip(noise_zcr + cfg.vad_zcr_span, cfg.vad_zcr_max, cfg.vad_zcr_ceiling))

    mask = loud & (zcr <= zcr_limit) & (flatness <= cfg.vad_flatness_max)
    if voicing is not None and voicing.size == mask.size:
        mask &= voicing >= cfg.vad_periodicity_min
    return mask


# ---------------------------------------------------------------------------
# 基频估计
# ---------------------------------------------------------------------------

def pitch_track(frames: np.ndarray, config: FeatureConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """逐帧返回 ``(周期性强度, 基频 Hz)``。

    * **周期性强度** = 归一化自相关在候选延迟区间内的峰值（0–1）。它是「这一帧
      有没有稳定音高」的直接度量，因而也被 VAD 复用：噪声（无论白噪还是粉噪）
      没有稳定周期，即使能量与语音重叠、过零率被抬到 0.5 以上，周期性仍能把它
      区分出来。这一条在 10dB 场景里是唯一还有效的判据。
    * **基频**：无稳定周期时为 ``NaN``。

    求周期用「自相关 + 累积均值归一化差值函数」（YIN 的核心步骤），而不是单纯的
    自相关找峰。原因有两条，都来自实测：

    1. **自相关在周期的整数倍处都有峰**，直接取全局最大极易把 2 倍周期当基频
       （倍频错误，把同一人的高低音判成两个人）。因此只取**首个**显著峰。
    2. **但在噪声下「首个峰」又会反向出错**：粉色噪声在短延迟处就有较强的相关，
       使固定门限在 τ≈T/2 处被提前触发，估出的频率是真实值的两倍。实测 20dB 下
       一位 105Hz 的说话人有一整段被估成 228.6Hz。

    累积均值归一化恰好能治第 2 条：把差值函数除以其**前 τ 项的累计均值**，
    短延迟处因为「还没有低谷可比」而被压到接近 1，只有真正出现周期性低谷的地方
    才会显著小于 1，于是选到的 τ 不会偏短。具体用

    ``d[τ] = 2(r[0] - r[τ])``（平稳段内功率项为常数，与逐点平方差等价）
    ``d'[τ] = d[τ] / mean(d[1..τ])``

    再取**首个** ``d' < yin_threshold`` 的局部极小；若整段都没有明显低谷，
    说明该帧无稳定周期，返回 NaN——宁可承认「测不出音高」，也不要输出一个
    会把聚类带偏的假值。
    """
    cfg = config or FeatureConfig()
    num_frames, frame_len = frames.shape

    nfft = 1
    while nfft < 2 * frame_len:
        nfft <<= 1

    centered = frames - frames.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, n=nfft, axis=1)
    autocorr = np.fft.irfft(spectrum * np.conj(spectrum), n=nfft, axis=1)[:, :frame_len]

    energy0 = autocorr[:, :1]
    normalized = np.divide(
        autocorr, energy0, out=np.zeros_like(autocorr), where=energy0 > 1e-12,
    )

    lag_min = max(1, int(cfg.sample_rate / cfg.f0_max))
    lag_max = min(frame_len - 1, int(cfg.sample_rate / cfg.f0_min))
    f0 = np.full(num_frames, np.nan, dtype=np.float64)
    if lag_max <= lag_min:
        return np.zeros(num_frames, dtype=np.float64), f0

    window = np.clip(normalized[:, lag_min:lag_max + 1], -1.0, 1.0)
    voicing = np.max(window, axis=1)

    diff = 2.0 * (1.0 - window)                       # d[τ] ≥ 0，周期处趋近 0
    cumulative = np.cumsum(diff, axis=1)
    counts = np.arange(1, diff.shape[1] + 1, dtype=np.float64)
    denom = cumulative / counts
    cmnd = np.divide(diff, denom, out=np.ones_like(diff), where=denom > 1e-9)

    # 首个低于门限的局部极小（不取全局最小，避免又跳到大延迟处）
    left = np.roll(cmnd, 1, axis=1)
    right = np.roll(cmnd, -1, axis=1)
    left[:, 0] = np.inf
    right[:, -1] = np.inf
    dips = (cmnd < cfg.yin_threshold) & (cmnd <= left) & (cmnd <= right)
    has_dip = dips.any(axis=1)
    lag_index = np.where(has_dip, np.argmax(dips, axis=1), 0)

    # 浊音判定同时要求「有周期低谷」与「自相关峰够高」，两者缺一不可
    reliable = has_dip & (voicing >= cfg.f0_voicing_min)
    lag = (lag_min + lag_index).astype(np.float64)
    f0[reliable] = cfg.sample_rate / lag[reliable]
    return voicing, f0


def estimate_f0(frames: np.ndarray, config: FeatureConfig | None = None) -> np.ndarray:
    """逐帧基频（Hz），不可靠帧返回 NaN（``pitch_track`` 的基频部分）。"""
    return pitch_track(frames, config)[1]


def extract_frames(signal: np.ndarray, config: FeatureConfig | None = None) -> FrameFeatures:
    """一次分帧算出全部帧级特征（分帧只做一次，避免重复计算）。"""
    cfg = config or FeatureConfig()
    signal = apply_pre_emphasis(signal, cfg.pre_emphasis)
    frames = frame_signal(signal, cfg.frame_len, cfg.hop_len)
    windowed = frames * hamming_window(cfg.frame_len)
    power = power_spectrum(windowed, cfg.n_fft)
    # MFCC 走降噪后的功率谱（说话人嵌入依赖它），VAD 用原始功率谱
    clean_power = subtract_noise_floor(power, cfg)

    bank = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    log_mel = np.log(clean_power @ bank.T + 1e-10)
    coeffs = log_mel @ dct_matrix(cfg.n_mfcc, cfg.n_mels).T
    coeffs = coeffs * lifter_window(cfg.n_mfcc, cfg.lifter)[None, :]

    energy = frame_energy_db(frames)
    crossings = zero_crossing_rate(frames)
    flatness = spectral_flatness(power)
    long_frames = pitch_frames(signal, cfg, frames.shape[0])
    voicing, f0 = pitch_track(long_frames, cfg)
    return FrameFeatures(
        mfcc=coeffs,
        energy_db=energy,
        zcr=crossings,
        flatness=flatness,
        voiced=voiced_mask(energy, crossings, flatness, cfg, voicing=voicing),
        f0=f0,
    )


def pitch_frames(signal: np.ndarray, config: FeatureConfig, num_frames: int) -> np.ndarray:
    """按「基频专用窗长」重新分帧，并对齐到与主帧网格相同的帧数。

    **为什么基频必须用更长的窗。** 25ms（400 点 @16kHz）在 105Hz 上只装得下
    约 2.6 个周期，归一化自相关在真实周期处的峰只有 0.29–0.40；而 222Hz 的
    女声有 5.5 个周期，峰值可达 0.61–0.79。也就是说同一套门限会**系统性
    压制低音说话人**，甚至直接测不出基频——而基频恰是区分男女声的最强线索。
    取 60ms（约 70Hz 的 4.2 个周期）后，低音说话人的自相关峰回到可用量级。

    末端用**边界复制**补足到 ``num_frames`` 帧（而不是补零）：补零会造出
    一段「人工干净帧」，其自相关为 0、基频为 NaN，反而比真实音频更像特征；
    复制边界值产生的是一段恒定段，去均值后同样不贡献周期成分，更接近「没有
    新增信息」这一事实。受影响的只有末尾 1–3 帧，且这些帧会被浊音门限滤掉。
    """
    pad = max(config.f0_frame_len - config.frame_len, 0)
    padded = np.pad(signal, (0, pad), mode="edge") if pad else signal
    long_frames = frame_signal(padded, config.f0_frame_len, config.hop_len)
    long_frames = long_frames * hamming_window(config.f0_frame_len)
    if long_frames.shape[0] >= num_frames:
        return long_frames[:num_frames]
    tail = np.repeat(long_frames[-1:], num_frames - long_frames.shape[0], axis=0)
    return np.concatenate([long_frames, tail], axis=0)


def speech_ratio(signal: np.ndarray, config: FeatureConfig | None = None) -> float:
    """一段波形的浊音帧占比（0–1）。"""
    return extract_frames(signal, config).speech_ratio


# ---------------------------------------------------------------------------
# VAD 切分：把连续音频切成语音岛（供本地链路按语音段识别与分离）
# ---------------------------------------------------------------------------

def drop_short_runs(flags: np.ndarray, min_run: int) -> np.ndarray:
    """把长度不足 ``min_run`` 的连续 True 段置为 False（形态学开运算）。

    用于剔除噪声造成的孤立浊音毛刺——这类毛刺会让 VAD 把两位说话人之间的
    停顿填满，进而把两段发言并成一段。
    """
    result = np.asarray(flags, dtype=bool).copy()
    if min_run <= 1 or result.size == 0:
        return result
    padded = np.concatenate([[False], result, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    for start, end in zip(edges[0::2], edges[1::2]):
        if end - start < min_run:
            result[start:end] = False
    return result


def fill_short_gaps(flags: np.ndarray, max_gap: int) -> np.ndarray:
    """把长度不超过 ``max_gap`` 的连续 False 段填为 True（形态学闭运算）。

    语音内部的短停顿（塞音、换气）不应被切成两个语音岛，否则会把同一个人的
    一句话拆成多段，既增加计算量也增加判定次数。
    """
    result = np.asarray(flags, dtype=bool).copy()
    if max_gap <= 0 or result.size == 0:
        return result
    padded = np.concatenate([[True], result, [True]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    for start, end in zip(edges[0::2], edges[1::2]):
        if end - start <= max_gap:
            result[start:end] = True
    return result


def speech_islands(
    signal: np.ndarray,
    config: FeatureConfig | None = None,
    *,
    min_gap_ms: float = 300.0,
    min_island_ms: float = 400.0,
    max_island_ms: float = 15000.0,
    pad_ms: float = 120.0,
    min_run_ms: float = 30.0,
) -> list[tuple[int, int]]:
    """按浊音帧把波形切成语音岛，返回 ``[(起样本, 止样本), ...]``。

    切分前先做两步形态学清理：丢掉不足 ``min_run_ms`` 的孤立浊音毛刺、
    桥接不超过 ``min_gap_ms`` 的短停顿。之后相邻语音帧间隔超过
    ``min_gap_ms`` 即切一刀，切点两侧各留 ``pad_ms`` 余量，避免把字头/字尾
    的气声裁掉（裁掉会同时影响识别准确率与声学特征）。
    """
    cfg = config or FeatureConfig()
    feats = extract_frames(signal, cfg)
    if not feats.voiced.any():
        return []

    hop = cfg.hop_len
    gap_frames = max(1, int(round(min_gap_ms / cfg.hop_ms)))
    min_run = max(1, int(round(min_run_ms / cfg.hop_ms)))
    flags = drop_short_runs(feats.voiced, min_run)

    pad = int(round(pad_ms * cfg.sample_rate / 1000.0))

    raw: list[tuple[int, int]] = []
    indices = np.flatnonzero(flags)
    if indices.size == 0:
        return []
    start = previous = int(indices[0])
    for index in indices[1:]:
        index = int(index)
        if index - previous > gap_frames:
            raw.append((start, previous))
            start = index
        previous = index
    raw.append((start, previous))

    total = signal.size
    islands: list[tuple[int, int]] = []
    min_samples = int(round(min_island_ms * cfg.sample_rate / 1000.0))
    max_samples = max(min_samples, int(round(max_island_ms * cfg.sample_rate / 1000.0)))

    for first, last in raw:
        begin = max(0, first * hop - pad)
        end = min(total, last * hop + cfg.frame_len + pad)
        if end - begin < min_samples:
            continue
        # 过长的岛平均切分：一段里若有长时间连续说话，也应切成可管理的片段
        for offset in range(begin, end, max_samples):
            chunk_end = min(offset + max_samples, end)
            if chunk_end - offset >= min_samples:
                islands.append((offset, chunk_end))
    return islands
