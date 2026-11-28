"""流式处理层 — 说话人分离器（编排）。

把「音频时间轴 → 语音活动检测 → 说话人嵌入 → 在线聚类 → 匿名标签」
串成一条可被实时链路逐句调用的流程，并提供云端角色分离的融合入口。

调用方式与识别链路的关系：

```
推送线程:  ws.send(帧) ──► AudioTimeline.append(帧)      # 保留声学证据
消费线程:  final 结果(bg, ed) ──► diarizer.assign(timeline.slice_ms(bg, ed))
                                    ↓
                         SpeakerUpdate(turn=SPK-2, merges=[...])
                                    ↓
                 asr 侧据此给 SegmentPayload.speaker 赋值并改写历史标签
```

**为什么分离与识别是「后对齐」而不是「先切分」**：讯飞 RTASR 自己决定在哪里
断句，我们无法事先知道边界，只能在结果回来后用它的 ``bg`` / ``ed`` 去回溯
取音。所以说话人分离在时间轴上跟随识别结果，而不是反过来驱动识别——这与
「目标延迟 1–2 秒」的要求一致：分离只增加一次毫秒级的特征计算，不引入等待。

**云端角色分离的定位**：讯飞 RTASR 支持握手参数 ``roleType=2`` 开启角色分离，
结果里 ``rl`` 字段给出角色编号（**仅在角色切换时非 0**）。这是权威的说话人
切换信号，但它是服务端的黑盒结果，无嵌入、无置信度，也无法在离线（本地
Whisper）链路上使用。因此本模块把它当**融合增强**而非主线：

* 主线始终是本地声学聚类，保证离线可用、可评测、可解释；
* 云端给出 ``rl`` 时，把「云端角色编号 ↔ 本地标签」建立映射并优先采信，
  使同一场会议的编号不因本地判定的偶发抖动而反复横跳；
* 云端未返回 ``rl``（未开通该能力）时行为退化为纯本地，不报错。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace

import numpy as np

from .cluster import Assignment, ClusterConfig, MergeEvent, OnlineSpeakerCluster
from .embedding import EmbeddingConfig, SegmentEmbedding, segment_embedding
from .namer import SpeakerNamer, label_text
from .timeline import AudioTimeline

#: 默认说话人标签前缀与未知说话人（与 config.DEFAULT_SPEAKER 保持一致）
UNKNOWN_SPEAKER = "SPK-0"


@dataclass(frozen=True)
class DiarizationConfig:
    """说话人分离总配置。"""

    enabled: bool = True
    #: 短于该时长的片段不参与判定（太短则统计量不稳，宁可沿用上一位说话人）
    min_segment_ms: int = 400
    #: 长于该时长的片段只取前若干秒做特征，避免长独白拖慢流式处理
    max_segment_ms: int = 30_000
    label_prefix: str = "SPK"
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    #: 是否融合云端角色分离结果（无云端结果时自动忽略）
    use_cloud_roles: bool = True
    #: 是否用**预训练说话人嵌入**（CAM++）替代内置的 26 维统计池化嵌入。
    #: 依赖 ``onnxruntime`` + ``kaldi_native_fbank`` 与一个 27 MB 模型文件；任一缺失时
    #: 自动回退统计池化（见 ``pretrained.describe()``），因此打开它是安全的。
    use_pretrained_embedding: bool = False


@dataclass(frozen=True)
class SpeakerTurn:
    """一次说话人判定结果。"""

    label: str              # 匿名标签，如 SPK-2
    speech_ratio: float
    duration_ms: int
    f0_median: float = 0.0
    created: bool = False   # 本次是否新检出说话人
    source: str = "acoustic"  # acoustic（本地声学）| cloud（云端角色分离）


@dataclass(frozen=True)
class SpeakerUpdate:
    """``assign`` 的完整返回：说话人判定 + 需要回改标签的合并事件。"""

    turn: SpeakerTurn | None
    merges: tuple[MergeEvent, ...] = ()

    @property
    def label(self) -> str:
        return self.turn.label if self.turn else ""


class SpeakerDiarizer:
    """在线说话人分离器：音频 → 匿名说话人标签。"""

    def __init__(self, config: DiarizationConfig | None = None):
        self.config = config or DiarizationConfig()
        self._lock = threading.Lock()
        self._cluster = OnlineSpeakerCluster(self.config.cluster)
        self._namer = SpeakerNamer()
        # 每个说话人的累计语音时长（毫秒）与语句数
        self._speech_ms: dict[str, int] = {}
        self._segments: dict[str, int] = {}
        # 云端角色编号 → 本地标签
        self._cloud_roles: dict[int, str] = {}
        self._current_cloud_role = 0
        self._cloud_switch_pending = False
        self._stats = {"assigned": 0, "skipped_silence": 0, "skipped_short": 0, "cloud_hits": 0}
        # 可选增强：预训练说话人嵌入（依赖/模型缺失时静默回退统计池化）
        self._pretrained = None
        self._pretrained_reason = "未启用"
        if self.config.use_pretrained_embedding:
            from .pretrained import build_embedder, describe

            self._pretrained = build_embedder(True)
            self._pretrained_reason = describe()

    # -- 属性 --

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    @property
    def namer(self) -> SpeakerNamer:
        return self._namer

    @property
    def cluster(self) -> OnlineSpeakerCluster:
        return self._cluster

    @property
    def speaker_count(self) -> int:
        return self._cluster.speaker_count

    @property
    def labels(self) -> list[str]:
        """当前说话人标签（升序，1 基）。"""
        return [f"{self.config.label_prefix}-{index}" for index in self._cluster.labels]

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    @property
    def embedding_backend(self) -> str:
        """当前**实际生效**的嵌入后端：``pretrained``（CAM++）或 ``statistical``。"""
        return "pretrained" if self._pretrained is not None else "statistical"

    @property
    def pretrained_reason(self) -> str:
        """预训练后端的状态说明（未启用/不可用原因/可用）。"""
        return self._pretrained_reason

    # -- 核心 --

    def assign(
        self,
        pcm: bytes,
        *,
        start_ms: float = 0.0,
        end_ms: float = 0.0,
        text: str = "",
        cloud_role: int = 0,
    ) -> SpeakerUpdate:
        """为一段音频判定说话人。

        ``cloud_role`` 为云端 ``rl`` 字段原始值：**仅在角色切换时非 0**，
        所以这里用「非 0 即切换」的语义维护云端当前角色。

        返回 ``turn=None`` 表示该段不含足够语音（静音/噪声/过短），
        调用方应沿用上一位说话人，而不是新造一个编号。
        """
        if not self.enabled:
            return SpeakerUpdate(turn=None)

        duration_ms = int(round(end_ms - start_ms)) if end_ms > start_ms else AudioTimeline.duration_ms(pcm)
        if duration_ms < self.config.min_segment_ms:
            with self._lock:
                self._stats["skipped_short"] += 1
            return SpeakerUpdate(turn=None)

        if duration_ms > self.config.max_segment_ms:
            keep = int(self.config.max_segment_ms * 32)  # 32 字节/毫秒
            pcm = pcm[:keep]

        embedding = segment_embedding(pcm, self.config.embedding)
        if embedding is None:
            with self._lock:
                self._stats["skipped_silence"] += 1
            return SpeakerUpdate(turn=None)

        # 可选增强：预训练嵌入替换向量（元信息仍用统计池化的，口径不变）；
        # 片段过短或后端不可用时静默沿用统计池化向量。
        if self._pretrained is not None:
            vector = self._pretrained.embed(pcm)
            if vector is not None:
                embedding = replace(embedding, vector=vector)

        with self._lock:
            cloud_label = self._cloud_label(cloud_role, embedding)
            if cloud_label is not None:
                return SpeakerUpdate(turn=self._record(cloud_label, embedding, source="cloud"))

            assignment: Assignment = self._cluster.assign(embedding.vector)
            label = f"{self.config.label_prefix}-{assignment.label}"
            turn = self._record(
                label, embedding, source="acoustic",
                created=assignment.created, merges=assignment.merges,
            )
            return SpeakerUpdate(turn=turn, merges=assignment.merges)

    def merge_speakers(self, keep: str, drop: str) -> MergeEvent | None:
        """手动把 ``drop`` 号说话人并入 ``keep`` 号。"""
        keep_index, drop_index = _label_index(keep), _label_index(drop)
        if keep_index is None or drop_index is None:
            return None
        with self._lock:
            event = self._cluster.merge(keep_index, drop_index)
            if event is None:
                return None
            keep_label = f"{self.config.label_prefix}-{event.keep}"
            drop_label = f"{self.config.label_prefix}-{event.drop}"
            self._speech_ms[keep_label] = self._speech_ms.get(keep_label, 0) + self._speech_ms.pop(drop_label, 0)
            self._segments[keep_label] = self._segments.get(keep_label, 0) + self._segments.pop(drop_label, 0)
            self._namer.rename_alias(drop_label, keep_label)
            for role, label in list(self._cloud_roles.items()):
                if label == drop_label:
                    self._cloud_roles[role] = keep_label
            return event

    def rename(self, label: str, name: str) -> bool:
        """人工给匿名标签绑定姓名（界面改名入口）。"""
        return self._namer.bind(label, name)

    def resolve(self, label: str) -> str:
        """标签 → 入库标识（姓名或匿名标签）。"""
        return self._namer.resolve(label)

    def observe_text(self, label: str, text: str) -> str:
        """用识别文本更新姓名绑定（自我介绍），返回入库标识。"""
        if not label:
            return ""
        return self._namer.observe(label, text)

    def snapshot(self) -> list[dict]:
        """供界面渲染的说话人列表。"""
        with self._lock:
            namer_map = {item["label"]: item for item in self._namer.snapshot()}
            rows: list[dict] = []
            for label in self.labels:
                binding = namer_map.get(label, {})
                rows.append({
                    "label": label,
                    "display": binding.get("display", label_text(label)),
                    "name": binding.get("name", ""),
                    "manual": bool(binding.get("manual", False)),
                    "segments": self._segments.get(label, 0),
                    "speech_ms": self._speech_ms.get(label, 0),
                    "speech_seconds": round(self._speech_ms.get(label, 0) / 1000.0, 1),
                })
            return rows

    def reset(self) -> None:
        with self._lock:
            self._cluster.reset()
            self._namer.reset()
            self._speech_ms.clear()
            self._segments.clear()
            self._cloud_roles.clear()
            self._current_cloud_role = 0
            self._cloud_switch_pending = False
            self._stats = {"assigned": 0, "skipped_silence": 0, "skipped_short": 0, "cloud_hits": 0}

    # -- 内部 --

    def _cloud_label(self, cloud_role: int, embedding: SegmentEmbedding) -> str | None:
        """按云端 ``rl`` 求说话人标签；不适用时返回 ``None`` 走本地聚类。

        ``rl`` 只在角色切换时为非 0，因此把「非 0」解释为「云端宣布换人」。
        换人时若该云端角色尚无对应本地标签，则**强制新建**一个本地簇：
        这样既尊重云端判定，又让后续本地观测把该簇的质心校准到真实音色。
        """
        if not self.config.use_cloud_roles:
            return None
        if cloud_role > 0:
            self._current_cloud_role = cloud_role
            self._cloud_switch_pending = True

        if self._current_cloud_role <= 0:
            return None

        mapped = self._cloud_roles.get(self._current_cloud_role)
        if mapped is not None:
            self._stats["cloud_hits"] += 1
            return mapped

        if self._cloud_switch_pending:
            index = self._cluster.force_new_speaker(embedding.vector)
            label = f"{self.config.label_prefix}-{index}"
            self._cloud_roles[self._current_cloud_role] = label
            self._cloud_switch_pending = False
            self._stats["cloud_hits"] += 1
            return label
        return None

    def _record(
        self,
        label: str,
        embedding: SegmentEmbedding,
        *,
        source: str,
        created: bool = False,
        merges: tuple[MergeEvent, ...] = (),
    ) -> SpeakerTurn:
        """登记一次判定，并在合并发生时归一标签与统计。"""
        for event in merges:
            keep_label = f"{self.config.label_prefix}-{event.keep}"
            drop_label = f"{self.config.label_prefix}-{event.drop}"
            self._speech_ms[keep_label] = self._speech_ms.get(keep_label, 0) + self._speech_ms.pop(drop_label, 0)
            self._segments[keep_label] = self._segments.get(keep_label, 0) + self._segments.pop(drop_label, 0)
            self._namer.rename_alias(drop_label, keep_label)
            if label == drop_label:
                label = keep_label

        self._speech_ms[label] = self._speech_ms.get(label, 0) + max(embedding.duration_ms, 0)
        self._segments[label] = self._segments.get(label, 0) + 1
        self._stats["assigned"] += 1

        return SpeakerTurn(
            label=label,
            speech_ratio=embedding.speech_ratio,
            duration_ms=embedding.duration_ms,
            f0_median=embedding.f0_median,
            created=created,
            source=source,
        )


def _label_index(label: str) -> int | None:
    from .namer import parse_label

    return parse_label(label)


# ---------------------------------------------------------------------------
# 进程内会话注册：界面需要在识别过程中读取说话人列表并改名
# ---------------------------------------------------------------------------

class DiarizationRegistry:
    """当前活跃的说话人分离器（进程内单例）。

    对应 ``pipeline.LIVE_BUFFER`` 的同一套思路：识别线程持有分离器，
    界面线程通过注册表读取快照。分离器缺失（未启用或尚未开始）时
    读取返回 ``None``，界面据此隐藏说话人面板。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._diarizer: SpeakerDiarizer | None = None

    def attach(self, diarizer: SpeakerDiarizer | None) -> None:
        with self._lock:
            self._diarizer = diarizer

    def detach(self) -> None:
        with self._lock:
            self._diarizer = None

    def current(self) -> SpeakerDiarizer | None:
        with self._lock:
            return self._diarizer

    def snapshot(self) -> list[dict]:
        diarizer = self.current()
        return diarizer.snapshot() if diarizer is not None else []

    def rename(self, label: str, name: str) -> bool:
        diarizer = self.current()
        return bool(diarizer and diarizer.rename(label, name))


REGISTRY = DiarizationRegistry()


def build_diarizer(
    enabled: bool = True,
    config: DiarizationConfig | None = None,
) -> SpeakerDiarizer:
    """构造分离器。

    恒返回可用的 ``SpeakerDiarizer``：``enabled=False`` 通过配置关闭，
    此时其 ``assign`` 直接返回「无判定」，链路自动退化为「只转写不分离」。
    这样调用方（识别服务）不必到处判空。
    """
    if config is not None:
        return SpeakerDiarizer(config)
    return SpeakerDiarizer(DiarizationConfig(enabled=bool(enabled)))
