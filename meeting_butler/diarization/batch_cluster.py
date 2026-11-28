"""流式处理层 — 离线说话人聚类（批量后处理）与标签回填。

**为什么需要它**：实时链路上的在线贪心聚类（``cluster.OnlineSpeakerCluster``）是为
内置 26 维统计池化嵌入、且为「边收边判」的流式场景设计的。换成 CAM++ 预训练嵌入后
它的自适应门限（0.05–0.35）远小于 CAM++ 的真实距离尺度（组内≈0.44 / 组间≈0.66），
实测会**把所有片段塌进同一个说话人**；改成固定门限后又会因质心漂移而链式误并。

会议结束后我们已经掌握了**全部片段**，此时用**离线平均链接凝聚聚类**更稳：不需要
初始化、不依赖质心漂移，簇间距离取成员两两余弦距离的均值，天然抵抗链式误并。

实测（AliMeeting 远场 3 场，同协议）：

    统计池化 + 在线聚类   DER 53.33%
    CAM++   + 在线聚类   DER 51.21%
    CAM++   + 凝聚聚类   DER 33.41%   ← 理论上限（一岛一标签 + 神谕标签）17.77%

因此本模块定位为**批量后处理**：实时链路继续用在线聚类给界面即时标签，会议结束时
用本模块做一次全局重聚类，把最终入库的说话人归属修正到离线结果
（接线见 ``batch.prepare_meeting``）。

两条实现要点：

1. **Lance–Williams 增量更新 + 惰性堆**：合并两簇后只更新它与其余簇的平均链接距离
   （``d(k, i∪j) = (|i|·d(k,i) + |j|·d(k,j)) / (|i|+|j|)``），复杂度 O(n² log n)，
   可支撑整场会议（数千片段）的后处理。旧的「每步重扫全对」写法是 O(n³)，只能跑
   几百个片段（204 片段约 5 s）。
2. **自动定簇数**（``threshold=None``）：先做无门限凝聚并记录每一步的合并距离，
   **在合并距离跳变最大处截断**（eigengap 思路的一维版本）。这直接针对残余误差的
   主要来源——过度切分（系统曾输出 4–32 个说话人，而参考只有 4 人）。
"""
from __future__ import annotations

import heapq
from dataclasses import replace

import numpy as np

from ..domain import SegmentPayload
from .embedding import segment_embedding, unit
from .timeline import TimelineSegment


# ---------------------------------------------------------------------------
# 嵌入与回填
# ---------------------------------------------------------------------------

def segment_embeddings(
    waveform: np.ndarray,
    segments: list[TimelineSegment],
    *,
    sample_rate: int = 16000,
    pretrained: bool = False,
    embedder=None,
) -> list[np.ndarray | None]:
    """按片段切音并算嵌入（L2 归一化）；片段过短或后端不可用时为 ``None``。"""
    if pretrained and embedder is None:
        from .pretrained import build_embedder

        embedder = build_embedder(True)
        if embedder is None:
            pretrained = False
    out: list[np.ndarray | None] = []
    for segment in segments:
        first = int(round(segment.start_ms * sample_rate / 1000.0))
        last = int(round(segment.end_ms * sample_rate / 1000.0))
        pcm = np.asarray(waveform[first:last], dtype=np.float64)
        if pcm.size == 0:
            out.append(None)
            continue
        if pretrained and embedder is not None:
            vector = embedder.embed(pcm)
        else:
            result = segment_embedding(pcm)
            vector = result.vector if result is not None else None
        out.append(unit(vector) if vector is not None else None)
    return out


def _parse_timestamp(value: str) -> int:
    """把 ``MM:SS`` 时间戳解析为毫秒（ASR 片段的时间精度即到秒）。"""
    text = (value or "").strip()
    if not text:
        return 0
    parts = text.split(":")
    try:
        numbers = [int(part) for part in parts]
    except ValueError:
        return 0
    while len(numbers) < 3:
        numbers.insert(0, 0)
    hours, minutes, seconds = numbers[-3:]
    return ((hours * 60 + minutes) * 60 + seconds) * 1000


def remap_speakers_by_overlap(
    segments: list[SegmentPayload],
    islands: list[TimelineSegment],
) -> list[SegmentPayload]:
    """把离线聚类的（VAD 片段 → 说话人）标签按**时间重叠**回填到 ASR 片段上。

    ASR 片段的时间戳只有秒级精度、且与 VAD 边界不完全对齐，故取「与该片段重叠时长
    最大的那个 VAD 片段」的标签；完全没有重叠时**沿用原标签**（宁可不动，也不要乱改）。
    """
    if not islands:
        return list(segments)
    spans = [(item.start_ms, item.end_ms, item.speaker) for item in islands]
    out: list[SegmentPayload] = []
    for segment in segments:
        start = _parse_timestamp(segment.start_time)
        end = _parse_timestamp(segment.end_time)
        if end <= start:
            end = start + 1000
        best_label, best_overlap = "", 0
        for island_start, island_end, label in spans:
            overlap = min(end, island_end) - max(start, island_start)
            if overlap > best_overlap:
                best_overlap, best_label = overlap, label
        out.append(replace(segment, speaker=best_label) if best_label else segment)
    return out


# ---------------------------------------------------------------------------
# 凝聚聚类
# ---------------------------------------------------------------------------

def _cluster_from_merges(n: int, merges: list[tuple[int, int]], stop_after: int) -> list[int]:
    """按合并日志重建「片段 → 簇编号」（只回放到 ``stop_after`` 步）。"""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for index, (keep, drop) in enumerate(merges):
        if index >= stop_after:
            break
        root_keep, root_drop = find(keep), find(drop)
        if root_keep != root_drop:
            parent[root_drop] = root_keep
    roots: dict[int, int] = {}
    labels = []
    for index in range(n):
        root = find(index)
        if root not in roots:
            roots[root] = len(roots) + 1
        labels.append(roots[root])
    return labels


def _merge_sequence(distances: np.ndarray) -> list[tuple[float, int, int]]:
    """平均链接凝聚的完整合并序列（Lance–Williams + 惰性堆）。

    返回 ``[(合并距离, 保留簇, 并入簇), ...]``，长度 n-1（不设门限）。
    """
    n = distances.shape[0]
    if n <= 1:
        return []
    sizes = np.ones(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    heap: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            heapq.heappush(heap, (float(distances[i, j]), i, j))

    merges: list[tuple[float, int, int]] = []
    while len(merges) < n - 1 and heap:
        distance, keep, drop = heapq.heappop(heap)
        if not (active[keep] and active[drop]):
            continue
        # 惰性失效：该对已在 Lance–Williams 更新中被改写过 → 这条是陈旧记录
        if abs(float(distances[keep, drop]) - distance) > 1e-9:
            continue
        merges.append((distance, keep, drop))
        size_keep, size_drop = sizes[keep], sizes[drop]
        total = size_keep + size_drop
        updated = (size_keep * distances[keep] + size_drop * distances[drop]) / total
        distances[keep, :] = updated
        distances[:, keep] = updated
        distances[keep, keep] = 0.0
        sizes[keep] = total
        active[drop] = False
        for other in np.flatnonzero(active):
            if other == keep:
                continue
            low, high = (keep, int(other)) if keep < other else (int(other), keep)
            heapq.heappush(heap, (float(distances[low, high]), low, high))
    return merges


def auto_cut_index(merge_distances: list[float], *, min_clusters: int = 1) -> int:
    """在合并距离序列的**最大跳变处**截断（自动定簇数）。"""
    n_merges = len(merge_distances)
    if n_merges < 2:
        return 0
    gaps = [merge_distances[i + 1] - merge_distances[i] for i in range(n_merges - 1)]
    cut = int(np.argmax(gaps)) + 1          # 跳变之后再合并就该跨人了 → 停在跳变前
    max_allowed = max(n_merges - max(min_clusters, 1), 0)
    return max(0, min(cut, max_allowed))


def agglomerative_labels(
    vectors: list[np.ndarray | None],
    *,
    threshold: float | None = None,
    max_clusters: int | None = None,
) -> list[str]:
    """平均链接凝聚聚类，返回每个片段的说话人标签（``SPK-1`` 起）。

    ``threshold``：余弦距离门限，超过即停止合并；``None`` = **自动定簇数**；
    ``max_clusters``：簇数上限。对 CAM++ 嵌入固定门限实测 0.55 最稳，自动模式更省事
    （不必为每场会议重新标定）。
    """
    index_of_valid = [index for index, vector in enumerate(vectors) if vector is not None]
    labels = [""] * len(vectors)
    if not index_of_valid:
        return labels
    matrix = np.stack([unit(vectors[index]) for index in index_of_valid])
    distances = 1.0 - matrix @ matrix.T

    merges = _merge_sequence(distances)
    merge_distances = [item[0] for item in merges]

    if threshold is not None:
        stop_after = sum(1 for distance in merge_distances if distance <= threshold)
    elif max_clusters is not None:
        stop_after = max(len(index_of_valid) - max_clusters, 0)
    else:
        stop_after = auto_cut_index(merge_distances, min_clusters=1)
    if max_clusters is not None:
        # 簇数上限优先：合并步数不得超过 n - max_clusters
        stop_after = max(min(stop_after, len(index_of_valid) - max_clusters), 0)

    raw = _cluster_from_merges(len(index_of_valid), [(k, d) for _, k, d in merges], stop_after)
    for position, cluster in enumerate(raw):
        labels[index_of_valid[position]] = f"SPK-{cluster}"
    return labels


def refine_by_centroids(
    vectors: list[np.ndarray | None],
    labels: list[str],
    *,
    iterations: int = 2,
) -> list[str]:
    """Lloyd 细化：重算各簇质心 → 把片段重新分到最近质心，重复若干轮。

    凝聚聚类只看「簇间平均距离」，对个别边界片段的分派未必最优；再做 1–2 轮
    质心重分配可收回这些误差。实测（AliMeeting 3 场 ×600 s）：33.75% → **31.96%**。
    轮次不宜多（×4 反而略回升到 32.15%），默认 2。
    """
    if iterations <= 0:
        return list(labels)
    valid = [index for index, vector in enumerate(vectors) if vector is not None]
    if not valid:
        return list(labels)
    matrix = np.stack([unit(vectors[index]) for index in valid])
    current = [labels[index] for index in valid]
    for _ in range(iterations):
        centroids: dict[str, np.ndarray] = {}
        for label in sorted(set(current)):
            members = matrix[[position for position, item in enumerate(current) if item == label]]
            if members.size:
                centroids[label] = unit(members.mean(axis=0))
        if not centroids:
            break
        names = list(centroids)
        centre_matrix = np.stack([centroids[name] for name in names])
        nearest = (matrix @ centre_matrix.T).argmax(axis=1)
        current = [names[int(position)] for position in nearest]
    out = list(labels)
    for position, index in enumerate(valid):
        out[index] = current[position]
    return out


def offline_diarize(
    waveform: np.ndarray,
    segments: list[TimelineSegment],
    *,
    backend: str = "statistical",
    threshold: float | None = 0.55,
    refine_iterations: int = 2,
    sample_rate: int = 16000,
    embedder=None,
) -> tuple[list[TimelineSegment], str]:
    """离线重聚类：返回 ``(带标签的片段, 实际使用的后端)``。

    默认 ``threshold=0.55``（CAM++ 嵌入实测最优）+ ``refine_iterations=2`` 的 Lloyd 细化。
    ``threshold=None`` 时走自动定簇数——实测该启发式在本数据集上**明显更差**
    （47.08% vs 33.41%），仅在无法标定门限时使用。
    """
    pretrained = backend == "pretrained"
    vectors = segment_embeddings(
        waveform, segments, sample_rate=sample_rate, pretrained=pretrained, embedder=embedder
    )
    used = "pretrained" if pretrained and any(v is not None for v in vectors) else "statistical"
    if used != backend:  # 预训练不可用 → 用统计池化向量重算
        vectors = segment_embeddings(waveform, segments, sample_rate=sample_rate, pretrained=False)
    labels = agglomerative_labels(vectors, threshold=threshold)
    labels = refine_by_centroids(vectors, labels, iterations=refine_iterations)
    hypothesis = [
        TimelineSegment(segment.start_ms, segment.end_ms, label)
        for segment, label in zip(segments, labels)
    ]
    return hypothesis, used
