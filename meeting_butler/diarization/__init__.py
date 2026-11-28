"""流式处理层 — 说话人分离子包。

对应开题报告「研究内容（1）实时语音流接入与说话人分离」。子包按处理顺序
分层，每层都可独立测试：

```
features   帧级声学特征（分帧 / MFCC / 基频 / 三判据 VAD）与 VAD 切分
embedding  段级说话人嵌入（MFCC + 对数基频的统计池化，无监督、免注册）
cluster    在线说话人聚类（余弦距离 + 质心滑动 + 收敛合并）
timeline   音频时间轴缓冲（把 PCM 时间轴与识别结果 bg/ed 对齐）
diarizer   编排：音频 → 匿名说话人标签，并融合云端角色分离
namer      匿名标签 ↔ 姓名绑定（自我介绍 + 人工改名）
simulate   源-滤波器模型合成的多说话人仿真语料（可复现评测输入）
evaluate   DER（漏检/误报/混淆三分解）与说话人纯度
benchmark  端到端基准测试与基线对比（命令行入口）
```

**与报告四层架构的对应**：本子包整体属于「流式处理层」，它在接入层
（``meeting_butler.audio`` 完成 16kHz/16bit/单声道归一化）之后、
抽取与知识层（``meeting_butler.annotation``）之前，产出「说话人—时间—文本」
三元组中的说话人一维。

**依赖约束**：只依赖 ``numpy``（项目既有依赖），不引入 librosa、scipy、
sklearn 等音频/机器学习栈——Mel 滤波器组、DCT、自相关、在线聚类、匈牙利
算法均由本子包自行实现，与开题报告「保持技术栈不做无谓替换」一致，也使
整个模块可离线运行、行为完全确定。
"""
from __future__ import annotations

from .cluster import (
    Assignment,
    ClusterConfig,
    MergeEvent,
    OnlineSpeakerCluster,
    cosine_distance,
    mean_vector,
)
from .diarizer import (
    REGISTRY,
    DiarizationConfig,
    DiarizationRegistry,
    SpeakerDiarizer,
    SpeakerTurn,
    SpeakerUpdate,
    UNKNOWN_SPEAKER,
    build_diarizer,
)
from .embedding import (
    EMBED_DIM,
    EMBED_F0_DIM,
    EMBED_MFCC_DIM,
    EmbeddingConfig,
    SegmentEmbedding,
    embedding_dim,
    segment_embedding,
    segment_speech_ratio,
    unit,
)
from .evaluate import (
    DEFAULT_COLLAR_MS,
    DEFAULT_STEP_MS,
    DiarizationScore,
    compute_der,
    format_purity_table,
    linear_sum_assignment,
    speaker_purity,
)
from .features import (
    BYTES_PER_MS,
    SAMPLE_RATE,
    FeatureConfig,
    FrameFeatures,
    delta,
    estimate_f0,
    extract_frames,
    float_to_pcm,
    frame_signal,
    hz_to_mel,
    mel_filterbank,
    mel_to_hz,
    mfcc,
    pcm_to_float,
    power_spectrum,
    speech_islands,
    speech_ratio,
    voiced_mask,
)
from .namer import SpeakerNamer, label_text, parse_label
from .simulate import (
    DEFAULT_PROFILES,
    Conversation,
    ScriptedTurn,
    SpeakerProfile,
    scripted_conversation,
    synthesize_conversation,
    synthesize_syllable,
    synthesize_turn,
)
from .timeline import AudioTimeline, TimelineSegment
from .stream import (
    StreamDiarization,
    StreamSpeaker,
    attach_service_diarization,
    build_stream_diarization,
)

from .batch_cluster import (
    agglomerative_labels,
    offline_diarize,
    refine_by_centroids,
    remap_speakers_by_overlap,
    segment_embeddings,
)
from .pretrained import (
    EMBED_DIM as PRETRAINED_EMBED_DIM,
    PretrainedSpeakerEmbedder,
    available as pretrained_available,
    build_embedder,
    describe as pretrained_describe,
    download_model,
    model_path as pretrained_model_path,
)

__all__ = [
    # -- 帧级特征与 VAD --
    "BYTES_PER_MS", "SAMPLE_RATE", "FeatureConfig", "FrameFeatures",
    "delta", "estimate_f0", "extract_frames", "float_to_pcm", "frame_signal",
    "hz_to_mel", "mel_filterbank", "mel_to_hz", "mfcc", "pcm_to_float",
    "power_spectrum", "speech_islands", "speech_ratio", "voiced_mask",
    # -- 段级嵌入 --
    "EMBED_DIM", "EMBED_F0_DIM", "EMBED_MFCC_DIM", "EmbeddingConfig",
    "SegmentEmbedding", "embedding_dim", "segment_embedding",
    "segment_speech_ratio", "unit",
    # -- 在线聚类 --
    "Assignment", "ClusterConfig", "MergeEvent", "OnlineSpeakerCluster",
    "cosine_distance", "mean_vector",
    # -- 时间轴 --
    "AudioTimeline", "TimelineSegment",
    # -- 分离器与姓名绑定 --
    "REGISTRY", "DiarizationConfig", "DiarizationRegistry", "SpeakerDiarizer",
    "SpeakerTurn", "SpeakerUpdate", "UNKNOWN_SPEAKER", "build_diarizer",
    "SpeakerNamer", "label_text", "parse_label",
    # -- 与实时识别链路的接线 --
    "StreamDiarization", "StreamSpeaker", "attach_service_diarization",
    "build_stream_diarization",
    # -- 仿真语料 --
    "DEFAULT_PROFILES", "Conversation", "ScriptedTurn", "SpeakerProfile",
    "scripted_conversation", "synthesize_conversation", "synthesize_syllable",
    "synthesize_turn",
    # -- 评测 --
    "DEFAULT_COLLAR_MS", "DEFAULT_STEP_MS", "DiarizationScore", "compute_der",
    "format_purity_table", "linear_sum_assignment", "speaker_purity",
    # -- 离线聚类与预训练嵌入（可选增强） --
    "agglomerative_labels", "offline_diarize", "refine_by_centroids",
    "remap_speakers_by_overlap", "segment_embeddings",
    "PretrainedSpeakerEmbedder", "build_embedder", "download_model",
    "pretrained_available", "pretrained_describe", "pretrained_model_path",
    "PRETRAINED_EMBED_DIM",
]
