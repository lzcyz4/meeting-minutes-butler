"""会议纪要管家 — 面向企业高管的实时流数据与决策追踪系统。

系统按开题报告的四层架构组织：

| 分层 | 模块 | 职责 |
|------|------|------|
| 接入层 | ``config`` ``audio`` | 配置凭据、多源音频采集与归一化（16kHz/16bit/单声道 PCM） |
| 流式处理层 | ``services`` ``pipeline`` ``batch`` | 实时/批量语音转写、增量结果处理、决策要素抽取 |
| 抽取与知识层 | ``annotation`` ``services.extraction`` ``tracking`` ``repository`` | BIO 序列标注抽取、决策知识库、跨会议追踪与结论溯源 |
| 应用层 | ``export`` ``auth`` ``seed`` | Word 导出、双角色权限、演示数据 |

数据模型（``domain``）贯穿四层：``Meeting → TranscriptSegment → Decision → ActionItem``，
任一待办均可逐级回溯到来源会议、原始转写片段与说话人。

主线与可选增强
--------------

开题报告确认的**主线**是「实时流式 + 实体抽取 + 跨会议追踪」，对应
``annotation``（BIO 抽取）+ ``pipeline``（实时流式）+ ``tracking``（跨会议追踪）。

``gateway`` / ``compliance`` / ``services.local`` 三个模块属于**可选增强**
（端云调度、敏感信息脱敏、本地私有化部署），开题报告明确将其定位为
「高敏感场景下的可选增强，不作为核心功能目标」。它们保持可运行，
但**不在主链路的必经路径上**：BIO 模型就绪时抽取直接由模型完成，
不经过网关；模型缺失时网关作为兜底接管。

快速开始::

    import meeting_butler as mb
    mb.init_db()
    meeting = mb.create_meeting("周会", "data/uploads/x.mp3")
    ...
"""
from __future__ import annotations

# 配置层
from .config import (
    ALLOWED_SUFFIXES,
    APP_DIR,
    BASE_DIR,
    DATA_DIR,
    DB_PATH,
    DEFAULT_SPEAKER,
    EDITABLE_STATUSES,
    ELEMENT_LABELS,
    PROVIDER_AUTO,
    PROVIDER_CLOUD,
    PROVIDER_HYBRID,
    PROVIDER_LOCAL,
    PROVIDER_MODES,
    STATUSES,
    UPLOAD_DIR,
    asr_provider_mode,
    config_summary,
    llm_provider_mode,
    load_config,
    local_asr_config,
    local_llm_config,
    local_model_summary,
    save_config,
    save_model_config,
)

# 数据层
from .domain import (
    ActionItem,
    ActionLog,
    Base,
    Decision,
    DecisionLog,
    DecisionPayload,
    Meeting,
    SegmentPayload,
    TranscriptSegment,
)
from .db import SessionLocal, engine, get_session, init_db, migrate_schema

# 供上层（界面层 / 测试）直接使用的 SQLAlchemy 查询构造器
from sqlalchemy import delete, func, select

# 存储层（数据访问）
from .repository import (
    add_action_manual,
    bucket_by_status,
    confirm_decision,
    create_meeting,
    delete_action,
    delete_meeting,
    effective_status,
    format_amount,
    get_meeting,
    is_overdue,
    list_actions,
    list_actions_by_owner,
    list_all_decisions,
    list_decisions,
    list_logs,
    list_meetings,
    list_pending_decisions,
    list_segments,
    render_transcript,
    segments_to_payloads,
    update_action,
    upsert_decisions,
)

# 抽取与知识层
from .tracking import (
    DEFAULT_SIMILARITY_METHOD,
    DEFAULT_THRESHOLDS,
    ReviewReport,
    TraceResult,
    VectorIndex,
    build_review_report,
    cosine_similarity,
    find_similar_decisions,
    jaccard_similarity,
    list_owners,
    search_actions,
    search_decisions,
    task_core,
    trace_action,
    upcoming_deadlines,
    vector_similarity,
)

# 服务层（ASR / LLM / 抽取）
from .services import (
    ACTION_KEYWORDS,
    DEMO_SEGMENTS,
    DemoIntelligenceService,
    DemoSpeechService,
    ElementExtractor,
    IntelligenceService,
    LLMElementExtractor,
    LocalIntelligenceService,
    LocalModelUnavailable,
    LocalRealtimeSpeechService,
    LocalWhisperSpeechService,
    RealtimeSpeechService,
    RuleElementExtractor,
    SliceIdGenerator,
    SpeechService,
    XunfeiIntelligenceService,
    XunfeiRealtimeSpeechService,
    XunfeiSpeechService,
    build_realtime_service,
    build_services,
    extract_deadline,
    extract_decisions,
    extract_elements,
    extract_owner,
    extract_speaker_name,
    extract_task,
    format_timestamp_ms,
    generate_xunfei_signa,
    has_action_signal,
    has_meaningful_text,
    local_asr_ready,
    local_llm_ready,
    local_availability,
    parse_deadline,
    parse_json_lenient,
    parse_llm_content,
    refresh_local_probe,
    repair_json_text,
    resolve_intelligence_service,
    resolve_speech_service,
    strip_code_fence,
)

# 抽取与知识层 — BIO 序列标注（开题报告主线：研究内容 2）
# 注意：这里只导入**不依赖 torch** 的符号。模型类与训练函数通过
# ``meeting_butler.annotation`` 的惰性属性访问（见该子包 ``__getattr__``），
# 以免在未安装 torch 的环境下 `import meeting_butler` 直接失败。
from .annotation import (
    BIO_TAGS,
    ELEMENT_ENTITY_TYPES,
    ID2LABEL,
    LABEL2ID,
    BioElementExtractor,
    Span,
    TaggedSample,
    build_default_extractor,
    build_seed_corpus,
    build_tag_sequence,
    corpus_statistics,
    decode_bio,
    default_corpus_path,
    extractor_status,
    load_corpus,
    load_or_build_corpus,
    save_corpus,
    slot_pools,
    split_corpus,
)

# 流式处理层 — 说话人分离（开题报告主线：研究内容 1）
# 这一层不依赖 torch / scipy / sklearn，只用 numpy，因此可以无条件导入。
from .diarization import (
    EMBED_DIM,
    REGISTRY as DIARIZATION_REGISTRY,
    Assignment,
    AudioTimeline,
    ClusterConfig,
    DiarizationConfig,
    DiarizationScore,
    EmbeddingConfig,
    FeatureConfig,
    FeatureConfig as DiarizationFeatureConfig,
    FrameFeatures,
    MergeEvent,
    OnlineSpeakerCluster,
    SegmentEmbedding,
    SpeakerDiarizer,
    SpeakerNamer,
    SpeakerTurn,
    SpeakerUpdate,
    StreamDiarization,
    TimelineSegment,
    build_diarizer,
    build_stream_diarization,
    compute_der,
    extract_frames,
    segment_embedding,
    speech_islands,
    speaker_purity,
)

# 混合架构：模型网关与数据合规
# ⚠️ 可选增强层：开题报告将端云调度与敏感信息脱敏定位为
#    「高敏感场景下的可选增强，不作为核心功能目标」。
#    这里仍然导出以保持既有调用方可用，但主链路不依赖此二者。
from .gateway import (
    SOURCE_CLOUD,
    SOURCE_DEMO,
    SOURCE_LABELS,
    SOURCE_LOCAL,
    SOURCE_RULE,
    ExtractionResult,
    ModelGateway,
    build_gateway,
    reset_gateway,
)
from .compliance import (
    LEVEL_CONFIDENTIAL,
    LEVEL_INTERNAL,
    LEVEL_LABELS,
    LEVEL_ORDER,
    LEVEL_PUBLIC,
    LEVEL_SENSITIVE,
    ComplianceDecision,
    Masker,
    audit_log,
    clear_audit,
    escalate_meeting_level,
    judge_sensitivity,
    meeting_level,
    record_audit,
)

# 采集层
from .audio import (
    FRAME_INTERVAL,
    FRAME_SIZE,
    INTERNAL_AUDIO_STATS,
    INTERNAL_AUDIO_STATS_LOCK,
    MIC_AUDIO_STATS,
    MIC_AUDIO_STATS_LOCK,
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    close_mic_debug_wav,
    get_audio_duration_ms,
    list_input_audio_devices,
    read_pcm_from_file,
    start_mic_debug_wav,
    transcode_to_wav_16k_mono,
    write_mic_debug_pcm,
)

# 流式处理层（实时 / 批量管线）
from .pipeline import (
    LIVE_BUFFER,
    SESSION,
    RealtimeLiveBuffer,
    RealtimeSession,
    current_audio_stats,
    diarization_snapshot,
    finalize_realtime_meeting,
    get_live_meeting,
    incremental_analyze,
    rename_speaker,
    reset_realtime,
    start_realtime_file,
    start_realtime_internal,
    start_realtime_mic,
    stop_realtime_internal,
    stop_realtime_mic,
)
from .batch import prepare_meeting, regenerate_meeting, transcribe_and_extract

# 应用层
from .auth import (
    DEMO_USERS,
    ROLE_EXEC,
    ROLE_SECRETARY,
    can_confirm,
    can_edit,
    current_role,
    current_user,
    login_user,
    logout_user,
)
from .export import build_docx, save_docx
from .seed import seed_demo_meeting

__version__ = "2.0.0"

__all__ = [
    # 配置
    "ALLOWED_SUFFIXES", "APP_DIR", "BASE_DIR", "DATA_DIR", "DB_PATH", "DEFAULT_SPEAKER",
    "EDITABLE_STATUSES", "ELEMENT_LABELS", "STATUSES", "UPLOAD_DIR",
    "config_summary", "load_config", "save_config",
    # 混合架构配置
    "PROVIDER_AUTO", "PROVIDER_CLOUD", "PROVIDER_HYBRID", "PROVIDER_LOCAL", "PROVIDER_MODES",
    "asr_provider_mode", "llm_provider_mode", "local_asr_config", "local_llm_config",
    "local_model_summary", "save_model_config",
    # 数据模型
    "ActionItem", "ActionLog", "Base", "Decision", "DecisionLog", "DecisionPayload",
    "Meeting", "SegmentPayload", "TranscriptSegment",
    # 数据库
    "SessionLocal", "engine", "get_session", "init_db", "migrate_schema",
    "select", "delete", "func",
    # 存储层
    "add_action_manual", "bucket_by_status", "confirm_decision", "create_meeting",
    "delete_action", "delete_meeting", "effective_status", "format_amount",
    "get_meeting", "is_overdue", "list_actions", "list_actions_by_owner",
    "list_all_decisions", "list_decisions", "list_logs", "list_meetings",
    "list_pending_decisions", "list_segments", "update_action", "upsert_decisions",
    "render_transcript", "segments_to_payloads",
    # 追踪
    "ReviewReport", "TraceResult", "build_review_report", "find_similar_decisions",
    "jaccard_similarity", "list_owners", "search_actions", "search_decisions",
    "task_core", "trace_action", "upcoming_deadlines",
    # 追踪 — 向量检索（阈值由实验矩阵 E4 标定）
    "DEFAULT_SIMILARITY_METHOD", "DEFAULT_THRESHOLDS", "VectorIndex",
    "cosine_similarity", "vector_similarity",
    # 抽取与知识层 — BIO 序列标注（主线）
    "BIO_TAGS", "ELEMENT_ENTITY_TYPES", "ID2LABEL", "LABEL2ID", "Span", "TaggedSample",
    "BioElementExtractor", "build_default_extractor", "extractor_status",
    "build_tag_sequence", "decode_bio", "build_seed_corpus", "corpus_statistics",
    "default_corpus_path", "load_corpus", "load_or_build_corpus", "save_corpus", "slot_pools",
    "split_corpus",
    # 流式处理层 — 说话人分离（研究内容 1）
    "DIARIZATION_REGISTRY", "Assignment", "AudioTimeline", "ClusterConfig",
    "DiarizationConfig", "DiarizationFeatureConfig", "DiarizationScore", "EMBED_DIM",
    "EmbeddingConfig", "FeatureConfig", "FrameFeatures", "MergeEvent",
    "OnlineSpeakerCluster", "SegmentEmbedding", "SpeakerDiarizer", "SpeakerNamer",
    "SpeakerTurn", "SpeakerUpdate", "StreamDiarization", "TimelineSegment",
    "build_diarizer", "build_stream_diarization", "compute_der", "extract_frames",
    "segment_embedding", "speaker_purity", "speech_islands",
    # 服务
    "ACTION_KEYWORDS", "DEMO_SEGMENTS", "DemoIntelligenceService", "DemoSpeechService",
    "ElementExtractor", "IntelligenceService", "LLMElementExtractor", "RealtimeSpeechService",
    "RuleElementExtractor", "SliceIdGenerator", "SpeechService", "XunfeiIntelligenceService",
    "XunfeiRealtimeSpeechService", "XunfeiSpeechService", "build_realtime_service",
    "build_services", "extract_deadline", "extract_decisions", "extract_elements", "extract_owner",
    "extract_task", "extract_speaker_name", "format_timestamp_ms", "generate_xunfei_signa", "has_action_signal",
    "has_meaningful_text", "parse_deadline", "parse_json_lenient", "parse_llm_content",
    "repair_json_text", "strip_code_fence",
    # 本地推理（离线）
    "LocalIntelligenceService", "LocalModelUnavailable", "LocalRealtimeSpeechService",
    "LocalWhisperSpeechService", "local_asr_ready", "local_llm_ready", "local_availability",
    "refresh_local_probe", "resolve_intelligence_service", "resolve_speech_service",
    # 模型网关（端云调度）
    "SOURCE_CLOUD", "SOURCE_DEMO", "SOURCE_LABELS", "SOURCE_LOCAL", "SOURCE_RULE",
    "ExtractionResult", "ModelGateway", "build_gateway", "reset_gateway",
    # 数据合规
    "LEVEL_CONFIDENTIAL", "LEVEL_INTERNAL", "LEVEL_LABELS", "LEVEL_ORDER", "LEVEL_PUBLIC",
    "LEVEL_SENSITIVE", "ComplianceDecision", "Masker", "audit_log", "clear_audit",
    "escalate_meeting_level", "judge_sensitivity", "meeting_level", "record_audit",
    # 采集
    "FRAME_INTERVAL", "FRAME_SIZE", "INTERNAL_AUDIO_STATS", "INTERNAL_AUDIO_STATS_LOCK",
    "MIC_AUDIO_STATS", "MIC_AUDIO_STATS_LOCK", "TARGET_CHANNELS", "TARGET_SAMPLE_RATE",
    "close_mic_debug_wav", "get_audio_duration_ms", "list_input_audio_devices",
    "read_pcm_from_file", "start_mic_debug_wav", "transcode_to_wav_16k_mono",
    "write_mic_debug_pcm",
    # 管线
    "LIVE_BUFFER", "SESSION", "RealtimeLiveBuffer", "RealtimeSession",
    "current_audio_stats", "finalize_realtime_meeting", "get_live_meeting",
    "incremental_analyze", "reset_realtime", "start_realtime_file",
    "start_realtime_internal", "start_realtime_mic", "stop_realtime_internal",
    "stop_realtime_mic", "prepare_meeting", "regenerate_meeting", "transcribe_and_extract",
    # 说话人分离的界面接线（分离器会话快照 / 人工改名）
    "diarization_snapshot", "rename_speaker",
    # 应用
    "DEMO_USERS", "ROLE_EXEC", "ROLE_SECRETARY", "can_confirm", "can_edit",
    "current_role", "current_user", "login_user", "logout_user",
    "build_docx", "save_docx", "seed_demo_meeting",
]
