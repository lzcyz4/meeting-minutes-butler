"""流式处理层 — 段级说话人嵌入（无监督，无需声纹注册）。

对应开题报告「研究内容（1）」的「说话人分离与归属判定」：把一段
（已由 VAD 圈定的）语音压成一个固定维度的向量，使「同一说话人的向量
彼此靠近、不同说话人的向量彼此远离」，从而可用余弦距离做在线聚类。

**做法：统计池化（statistical pooling）。** 对浊音帧的 MFCC 取
均值与标准差，再拼上基频统计量：

```
[ unit(MFCC 均值) | unit(MFCC 标准差) | unit(基频 z 分数) ]
                    ↓ 整体 L2 归一化
              26 维说话人嵌入
```

* **MFCC 均值**刻画声道（共振峰）的稳态形状，是最主要的说话人线索；
* **MFCC 标准差**刻画发音的动态范围，对语速、咬字力度的个体差异敏感；
* **基频统计量**刻画声源（声带）特征，是区分男女声与不同说话人的强线索。

三个分块各自先归一到单位长度再拼接，使「声源特征」不被维度更多的「声道特征」
在数值上淹没。

**基频分块必须先做 z 分数标准化，且两个维度要分别加权，不能整体单位化。**
这是本模块最容易写错的一步，实测踩过两次：

1. **不能直接归一化。** 若把 ``[log(F0 均值), log(F0 标准差)]`` 单位化，由于均值项
   （约 4.8）远大于标准差项（约 0.3），单位化后几乎恒为 ``[1, 0.06]``——**音高
   这一最关键的信息被彻底抹掉**，高低音说话人会得到几乎相同的嵌入。正确做法是
   先按先验尺度把两个维度标准化为可比量纲：
   ``[(log F0_中位 - log 120Hz) / 0.35, (log F0_p75 - log F0_p25 - 0.16) / 0.32]``。
2. **标准化之后也不能再把这两维当成一个分块整体单位化。** 两维都做了 z 分数后，
   单位化等价于把它们压到同一个单位圆上，于是**噪声大的那一维会主导方向**。
   音域宽度（``p90-p10``）是逐段估计的，样本量小、极不稳定；它的波动会把这个
   二维向量的方向整个转开，使**同一位说话人**两段发言的距离（欧氏 0.49）超过
   **不同说话人**的距离（欧氏 0.31），此时任何阈值都不可能分开。实测中
   「次男声(131Hz) vs 中音(159Hz)」的质心距离被压到 0.048，而组内散度 0.120。

   因此改为**分别赋权**：绝对音高可靠且区分度高，权重 0.85；音域宽度噪声大，
   权重降到 0.25。这样两者的贡献在最终向量里有了明确的数量级差别，噪声维
   不再能翻转方向。

```
[ unit(MFCC 均值) | unit(MFCC 标准差) | 0.85·z(log F0中位) | 0.25·z(音域) ]
                                ↓ 整体 L2 归一化
                          26 维说话人嵌入
```

注意前两个分块（各 12 维）仍是**整体单位化**的：它们维度多、每一维噪声都小，
整体单位化只是让「平均谱形」与「动态范围」两件事不被维度数淹没，不会放大噪声。

**统计量按帧局部信噪比加权。** VAD 只能回答「这一帧有没有语音」，回答不了
「这一帧的语音够不够干净」。有底噪时，勉强越过 VAD 门限的帧其频谱仍由噪声
主导，把它们与干净帧等权平均，会让**同一位说话人两次发言**的嵌入距离被抬高
一倍以上（实测 20dB 下从 0.011 涨到 0.072），固定阈值随之彻底失效。加权后
干净录音的权重被截断到同一上限、退化为等权（不引入偏置），有底噪时则自动
向高信噪比帧倾斜；基频统计另外只用高权重帧，避免噪声在各延迟处长出伪自相关
峰、把不同说话人的音高估成同一个值。

去掉 MFCC 第 0 维（``c0``）：它等价于对数能量，混入后会把「说话音量」当成
「说话人身份」，同一人换句话就判成两个人。这与 CRF 里「把非法转移直接压死」
是同一类处理——把已知的干扰因素在特征层就排除掉，而不是指望下游聚类自己
学出来。

**为什么是统计池化而不是 i-vector / d-vector**：那两者都需要说话人标注数据
训练，而本课题的说话人分离是在线无监督的（会议现场无法预先注册每位参会者的
声纹）。统计池化不需要任何训练数据，在段长 ≥ 1.5 秒时已足够稳定，且计算量可
忽略（纯统计量），契合「流式 1–2 秒延迟」的目标。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import FeatureConfig, extract_frames, pcm_to_float

#: 参与嵌入的 MFCC 维度（去掉 c0 能量项）
EMBED_MFCC_DIM = 12
#: 基频分块维度
EMBED_F0_DIM = 2
#: 嵌入总维度
EMBED_DIM = EMBED_MFCC_DIM * 2 + EMBED_F0_DIM

#: 基频标准化先验。音域用四分位距（p75-p25）而非 p90-p10：分位数取得越靠两端，
#: 估计方差越大，而这一段统计往往只有上百帧。参考值/尺度按四分位距的量级重新
#: 标定（正态下 IQR≈1.35σ、p10–p90≈2.56σ，故比 p90-p10 的口径缩小约 1.9 倍）。
F0_REFERENCE_HZ = 120.0
F0_LOG_SCALE = 0.35
F0_SPAN_REFERENCE = 0.16
F0_SPAN_SCALE = 0.32
#: 两个基频维度的权重：绝对音高可靠，音域宽度逐段估计噪声大，故显著降权
F0_MEDIAN_WEIGHT = 0.85
F0_SPAN_WEIGHT = 0.25


@dataclass(frozen=True)
class EmbeddingConfig:
    """段级嵌入参数。"""

    features: FeatureConfig = field(default_factory=FeatureConfig)
    #: 浊音帧占比低于此值 ⇒ 该段无人声，返回 ``None``（交由上层沿用上一说话人）
    min_speech_ratio: float = 0.20
    #: 浊音帧数下限（约 10 帧 = 100ms 浊音）
    min_voiced_frames: int = 10
    #: 参与统计的浊音帧上限；超长片段均匀抽样，控制耗时
    max_voiced_frames: int = 400
    #: 帧权重的局部信噪比上限（dB）：高于此值视为「足够干净」，权重不再增加
    snr_weight_cap_db: float = 30.0
    #: 基频统计只采用权重不低于「最大权重 × 该系数」的帧
    f0_weight_floor: float = 0.5
    #: 可靠基频帧数下限，不足则该段的基频维度置零（见 ``require_pitch``）
    min_f0_frames: int = 5
    #: 基频维度测不出时是否直接放弃该段（``True`` 返回 ``None``，由上层沿用上一位
    #: 说话人）。**默认 False**：置零意味着「音高居中、谁都像一点」，确实会略微
    #: 削弱区分度，但放弃该段意味着这位说话人**整段不投票**——实测 10dB 场景下
    #: 放弃会让 105Hz 的低音说话人（低信噪比下最难估出基频）完全消失，DER 从
    #: 28.0% 恶化到 36.2%；而置零只有 19.9%→21.3%（另两种场景）的轻微损失。
    #: 两害相权取其轻：宁可让一段判据偏弱，也不能让一个人从会议记录里消失。
    require_pitch: bool = False


def frame_weights(energy_db: np.ndarray, cap_db: float = 30.0) -> np.ndarray:
    """按「帧能量高出本段噪声底多少 dB」给帧加权（截断到 ``cap_db``）。

    这是本模块的噪声鲁棒性来源。**为什么需要加权而不是只做硬性 VAD**：VAD
    只能回答「这一帧有没有语音」，无法回答「这一帧的语音成分够不够干净」。
    有底噪时，勉强越过 VAD 门限的帧其频谱仍由噪声主导，把它们的 MFCC 一起
    平均进去，会让同一位说话人两次发言的嵌入距离被噪声抬高一倍以上。

    权重取局部信噪比、并截断在 ``cap_db``：安静录音的噪声底极低，所有浊音帧
    权重都被截断到同一上限，退化为**等权平均**（不引入任何偏置）；有底噪时
    权重自动向高信噪比帧倾斜，实现「优先用干净帧估计说话人特征」。
    """
    if energy_db.size == 0:
        return np.zeros(0, dtype=np.float64)
    noise_level = float(np.percentile(energy_db, 15))
    return np.clip(energy_db - noise_level, 0.0, cap_db)


def unit(vector: np.ndarray) -> np.ndarray:
    """L2 归一化；零向量原样返回（避免除零）。"""
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return arr
    return arr / norm


@dataclass(frozen=True)
class SegmentEmbedding:
    """一段语音的嵌入及其诊断信息。"""

    vector: np.ndarray
    speech_ratio: float
    voiced_frames: int
    f0_median: float          # 中位基频（Hz）；无可靠基频时为 0.0
    duration_ms: int

    def __len__(self) -> int:
        return int(self.vector.size)


def _subsample(indices: np.ndarray, limit: int) -> np.ndarray:
    """把索引均匀抽稀到不超过 ``limit`` 个（保持时间分布，避免只取前半段）。"""
    if indices.size <= limit:
        return indices
    picks = np.linspace(0, indices.size - 1, limit).round().astype(int)
    return indices[np.unique(picks)]


def _weighted_mean(rows: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """按帧加权的均值（``rows`` 为 帧×维）。"""
    total = float(weights.sum())
    if total < 1e-12:
        return rows.mean(axis=0)
    return (rows * weights[:, None]).sum(axis=0) / total


def _weighted_std(rows: np.ndarray, mean: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """按帧加权的标准差（与 ``_weighted_mean`` 用同一组权重，口径一致）。"""
    total = float(weights.sum())
    if total < 1e-12:
        return rows.std(axis=0)
    diff = rows - mean[None, :]
    return np.sqrt((diff * diff * weights[:, None]).sum(axis=0) / total)


def _select_pitches(pitches: np.ndarray, weights: np.ndarray, floor_ratio: float) -> np.ndarray:
    """挑出「高信噪比帧上的有效基频」。

    先剔除未检出基频的帧（``NaN`` 或 0），再按权重门限筛掉噪声主导的帧。
    若因为门限过严导致样本不足，则**放宽到全部有效帧**——宁可接受个别脏帧，
    也不要因为少数帧不足而整块置零（置零等于承认「无音高信息」，会让高低音
    说话人失去唯一的强区分线索）。
    """
    pitch = np.asarray(pitches, dtype=np.float64)
    usable = np.isfinite(pitch) & (pitch > 0.0)
    if not usable.any():
        return np.zeros(0, dtype=np.float64)
    if weights.size == pitch.size and weights.size:
        keep = usable & (weights >= float(weights.max()) * floor_ratio)
        if keep.any():
            return pitch[keep]
    return pitch[usable]


def segment_embedding(
    pcm: bytes | np.ndarray,
    config: EmbeddingConfig | None = None,
) -> SegmentEmbedding | None:
    """把一段 PCM（或波形）压成说话人嵌入。

    返回 ``None`` 表示该段不宜参与聚类——静音、纯噪声、或浊音太短。
    上层据此沿用「上一位说话人」，而不是凭空造一个说话人编号。
    """
    cfg = config or EmbeddingConfig()
    feature_cfg = cfg.features

    signal = pcm_to_float(pcm) if isinstance(pcm, (bytes, bytearray)) else np.asarray(pcm, dtype=np.float64)
    duration_ms = int(round(signal.size * 1000.0 / feature_cfg.sample_rate))
    if signal.size == 0:
        return None

    frames = extract_frames(signal, feature_cfg)
    voiced_index = np.flatnonzero(frames.voiced)
    if voiced_index.size < cfg.min_voiced_frames:
        return None
    if frames.speech_ratio < cfg.min_speech_ratio:
        return None

    selected = _subsample(voiced_index, cfg.max_voiced_frames)

    # -- 帧权重：局部信噪比越高权重越大（干净录音退化为等权）--
    weights = frame_weights(frames.energy_db[selected], cfg.snr_weight_cap_db)
    weight_sum = float(weights.sum())
    if weight_sum < 1e-9:                      # 全部帧都贴着噪声底，统计量不可信
        return None

    # -- 声道特征：MFCC（去掉 c0）的加权均值与加权标准差 --
    voiced_mfcc = frames.mfcc[selected][:, 1: 1 + EMBED_MFCC_DIM]
    mfcc_mean = _weighted_mean(voiced_mfcc, weights)
    mfcc_std = _weighted_std(voiced_mfcc, mfcc_mean, weights)

    # -- 声源特征：基频的 z 分数（绝对音高 + 音域宽度）--
    # 只在「信噪比足够高」的帧上估计音高：噪声为主的长时自相关会在错误的延迟处
    # 长出伪峰，把说话人的音高整体拉偏（实测 10dB 下两位不同说话人被估成同一音高）。
    pitches = _select_pitches(frames.f0[selected], weights, cfg.f0_weight_floor)
    if pitches.size >= cfg.min_f0_frames:
        log_pitch = np.log(pitches)
        low, high = np.percentile(log_pitch, [25.0, 75.0])
        pitch_dims = np.array([
            F0_MEDIAN_WEIGHT * (float(np.median(log_pitch)) - np.log(F0_REFERENCE_HZ)) / F0_LOG_SCALE,
            F0_SPAN_WEIGHT * (float(high - low) - F0_SPAN_REFERENCE) / F0_SPAN_SCALE,
        ], dtype=np.float64)
        f0_median = float(np.median(pitches))
    elif cfg.require_pitch:
        return None
    else:
        pitch_dims = np.zeros(EMBED_F0_DIM, dtype=np.float64)
        f0_median = 0.0

    vector = unit(np.concatenate([unit(mfcc_mean), unit(mfcc_std), pitch_dims]))
    return SegmentEmbedding(
        vector=vector.astype(np.float32),
        speech_ratio=frames.speech_ratio,
        voiced_frames=int(voiced_index.size),
        f0_median=f0_median,
        duration_ms=duration_ms,
    )


def segment_speech_ratio(pcm: bytes | np.ndarray, config: EmbeddingConfig | None = None) -> float:
    """只算浊音占比（比完整嵌入便宜，供快速筛选片段）。"""
    cfg = config or EmbeddingConfig()
    signal = pcm_to_float(pcm) if isinstance(pcm, (bytes, bytearray)) else np.asarray(pcm, dtype=np.float64)
    if signal.size == 0:
        return 0.0
    return extract_frames(signal, cfg.features).speech_ratio


def embedding_dim() -> int:
    """嵌入维度（供测试与聚类层校验）。"""
    return EMBED_DIM
