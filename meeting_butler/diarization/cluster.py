"""流式处理层 — 在线说话人聚类。

对应开题报告「研究内容（1）」的「针对多人交替发言实现说话人分离与归属判定」。
会议音频只能边听边判，不能攒完整场再聚类，因此这里实现的是**在线**聚类：

* 每来一段语音嵌入，与已有各说话人的质心比余弦距离；
* 距离不超过该说话人的判定阈值 ⇒ 归入之，并把质心与内散度向新样本滑动；
* 超过阈值 ⇒ 建一个新说话人（除非已达人数上限，此时仍归入最近者，
  避免噪声造成的离群向量堆成一堆「幽灵说话人」）；
* 两个说话人的质心越走越近（低于合并阈值）⇒ 判定为同一人被拆成了两类，
  合并之，并向前抛出合并事件让上层改写已产出的标签。

**为什么阈值必须自适应而不是取固定值。** 这是本模块最关键的取舍。同一个
说话人两次发言的嵌入距离，在安静录音里约 0.01，在信噪比 20dB 的录音里可达
0.12（噪声污染了低阶 MFCC，而低阶系数恰恰是最主要的说话人线索）。若取固定
阈值：按安静场景调小（如 0.03），有噪声时同一个人会被拆成五六个说话人；按
噪声场景调大（如 0.15），安静场景下两个不同的人又会被并成一个。**一个数字
无法同时满足两种信噪比**——实测中固定阈值 0.05 在无噪声场景 DER 为 0%，
在 20dB 噪声场景 DER 高达 40%，检测出 5 个说话人（真实只有 2 个）。

因此判定阈值由**每个说话人自己的内散度**导出：

```
阈值_k = clip(内散度_k × spread_sigma, min_threshold, max_threshold)
```

内散度是该说话人各次发言到其质心的平均距离（滑动更新），它天然反映了当前
录音条件下的「同人波动幅度」。安静时内散度小、阈值自动收紧；有噪声时内散度
变大、阈值自动放宽。`spread_sigma`（默认 3）是「允许偏离质心几个标准差」的
统计口径；上下限只是兜底防爆。

合并阈值同理：两个说话人质心距离小于「两者内散度之和的 ``merge_factor`` 倍」
即合并。这样「创建时保守（新簇观测不足时只用 ``min_threshold``）＋事后按内
散度收敛合并」两条互补规则就能同时压低欠分裂与过分裂两类错误。

编号策略：标签即簇编号，**单调递增且不复用**。合并时旧编号通过别名表折叠到
保留编号，历史片段由上层按``MergeEvent``改写，因此界面上不会出现「同一人被
显示成两个人」。不复用编号是为了杜绝「历史记录里的 SPK-2 与新出现的 SPK-2
不是同一个人」这种审计歧义——本系统要求任一待办可溯源，编号复用会让溯源链
指向错误的人。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .embedding import unit


@dataclass(frozen=True)
class ClusterConfig:
    """在线聚类参数（余弦距离口径：0 = 完全同向，2 = 完全反向）。"""

    #: 判定阈值 = 内散度 × 该系数
    spread_sigma: float = 2.5
    #: 判定阈值下限（防止内散度估计过小时门限过严）。
    #: 0.05 是实测值：最接近的一对说话人（131Hz 与 159Hz，音色与音高都相近）
    #: 在无噪声下质心距离仅 0.0705，而其组内散度最大到 0.0347——可用区间只有
    #: 两倍宽。门限取 0.05 正落在这条窄带中间：再小则把同一位说话人拆成两位
    #: （2人场景从 0.0% 恶化到 27.7%），再大则把两位说话人并成一位
    #: （3人场景从 32.0% 恶化到 60.6%）。
    min_threshold: float = 0.050
    #: 判定阈值上限（防止内散度过大时无界吞并）
    max_threshold: float = 0.350
    #: 门限模式：``adaptive``=按内散度自适应（默认，面向内置 26 维统计池化嵌入）；
    #: ``fixed``=固定余弦距离门限（面向预训练嵌入）。
    #: **为什么需要 fixed**：统计池化嵌入的组内/组间距离都在 0.22–0.26 量级，而 CAM++
    #: 是 0.44/0.66——自适应门限（上限 0.35）永远判"不是同一人"，每段都新建说话人，
    #: 簇数撞 ``max_speakers`` 上限，DER 被多余簇拖死在 50% 以上（实测）。
    threshold_mode: str = "adaptive"
    #: ``fixed`` 模式下的判定门限（余弦距离）；CAM++ 实测组内≈0.44、组间≈0.66，取中点附近
    fixed_threshold: float = 0.55
    #: ``fixed`` 模式下的合并门限；``None`` 表示与 ``fixed_threshold`` 相同
    fixed_merge_threshold: float | None = None
    #: 内散度的滑动更新系数
    spread_rate: float = 0.25
    #: 观测数少于该值时不启用内散度门限，只用 min_threshold（新簇先保守）
    warmup_observations: int = 3
    #: 质心的滑动更新系数：越大越适应当前音色，越小越稳定
    centroid_rate: float = 0.25
    #: 合并门限 = 两者内散度之和 × 该系数
    merge_factor: float = 1.0
    #: 合并门限下限
    merge_floor: float = 0.020
    #: 说话人数量上限（会议场景通常 2–6 人；上限用于兜底防爆）
    max_speakers: int = 8
    #: 参与合并所需的观测次数下限（观测太少的簇先不合并，避免误并）
    min_observations_to_merge: int = 2


@dataclass(frozen=True)
class MergeEvent:
    """一次合并：``drop`` 号说话人并入 ``keep`` 号。"""

    keep: int
    drop: int


@dataclass(frozen=True)
class Assignment:
    """一次分配结果。"""

    label: int                          # 1 基的说话人编号
    created: bool = False               # 本次是否新建了说话人
    merges: tuple[MergeEvent, ...] = ()  # 本次分配连带触发的合并


class OnlineSpeakerCluster:
    """在线说话人聚类器（质心 + 内散度自适应阈值 + 余弦距离）。"""

    def __init__(self, config: ClusterConfig | None = None):
        self.config = config or ClusterConfig()
        self._centroids: dict[int, np.ndarray] = {}
        self._observations: dict[int, int] = {}
        self._spread: dict[int, float] = {}
        self._aliases: dict[int, int] = {}
        self._next_label = 1

    # -- 查询 --

    @property
    def speaker_count(self) -> int:
        """当前存活（未被合并掉）的说话人数。"""
        return len(self._centroids)

    @property
    def labels(self) -> list[int]:
        """存活说话人编号（升序）。"""
        return sorted(self._centroids)

    def centroid(self, label: int) -> np.ndarray | None:
        return self._centroids.get(self.resolve(label))

    def observations(self, label: int) -> int:
        return self._observations.get(self.resolve(label), 0)

    def spread(self, label: int) -> float:
        """该说话人的内散度估计。"""
        return self._spread.get(self.resolve(label), self.config.min_threshold)

    def threshold(self, label: int) -> float:
        """该说话人当前的判定阈值。"""
        if self.config.threshold_mode == "fixed":
            return float(self.config.fixed_threshold)
        resolved = self.resolve(label)
        if self._observations.get(resolved, 0) < self.config.warmup_observations:
            return self.config.min_threshold
        return float(np.clip(
            self.config.spread_sigma * self._spread.get(resolved, self.config.min_threshold),
            self.config.min_threshold,
            self.config.max_threshold,
        ))

    def resolve(self, label: int) -> int:
        """把（可能已被合并的）编号折叠到当前存活编号。"""
        seen: set[int] = set()
        current = label
        while current in self._aliases and current not in seen:
            seen.add(current)
            current = self._aliases[current]
        return current

    def distances(self, embedding: np.ndarray) -> dict[int, float]:
        """到各存活说话人质心的余弦距离（供调试与界面展示）。"""
        query = unit(embedding)
        return {
            label: float(1.0 - np.dot(query, self._centroids[label]))
            for label in self.labels
        }

    # -- 核心 --

    def assign(self, embedding: np.ndarray) -> Assignment:
        """为一段嵌入分配说话人编号。"""
        vector = unit(embedding)

        if not self._centroids:
            return Assignment(label=self._create(vector), created=True)

        distances = self.distances(vector)
        best_label = min(distances, key=lambda lab: (distances[lab], lab))
        best_distance = distances[best_label]

        if best_distance <= self.threshold(best_label):
            self._absorb(best_label, vector, best_distance)
            merges = self._merge_converged()
            return Assignment(label=self.resolve(best_label), merges=merges)

        if len(self._centroids) < self.config.max_speakers:
            return Assignment(label=self._create(vector), created=True)

        # 已达上限：仍归入最接近者，宁可欠分裂也不无限增类
        self._absorb(best_label, vector, best_distance)
        merges = self._merge_converged()
        return Assignment(label=self.resolve(best_label), merges=merges)

    def force_new_speaker(self, embedding: np.ndarray | None = None) -> int:
        """强制新建一个说话人（供云端角色分离等外部权威信号调用）。"""
        vector = unit(embedding) if embedding is not None else self._placeholder_vector()
        return self._create(vector)

    def merge(self, keep: int, drop: int) -> MergeEvent | None:
        """手动合并两个说话人（供界面/纠错使用）。"""
        keep = self.resolve(keep)
        drop = self.resolve(drop)
        if keep == drop or drop not in self._centroids:
            return None
        return self._do_merge(keep, drop)

    def reset(self) -> None:
        self._centroids.clear()
        self._observations.clear()
        self._spread.clear()
        self._aliases.clear()
        self._next_label = 1

    def snapshot(self) -> list[dict]:
        """供界面渲染的说话人列表。"""
        return [
            {
                "label": label,
                "observations": self._observations.get(label, 0),
                "spread": round(self._spread.get(label, 0.0), 4),
                "threshold": round(self.threshold(label), 4),
            }
            for label in self.labels
        ]

    # -- 内部 --

    def _create(self, vector: np.ndarray) -> int:
        label = self._next_label
        self._next_label += 1
        self._centroids[label] = vector.copy()
        self._observations[label] = 1
        self._spread[label] = self.config.min_threshold
        return label

    def _absorb(self, label: int, vector: np.ndarray, distance: float) -> None:
        label = self.resolve(label)
        current = self._centroids.get(label)
        observations = self._observations.get(label, 0)
        if current is None:
            self._centroids[label] = vector.copy()
            self._observations[label] = observations + 1
            self._spread[label] = self.config.min_threshold
            return

        rate = float(np.clip(self.config.centroid_rate, 0.0, 1.0))
        self._centroids[label] = unit((1.0 - rate) * current + rate * vector)

        # 内散度用「本次样本到更新前质心的距离」滑动更新，代表该说话人的波动幅度
        previous = self._spread.get(label, max(distance, self.config.min_threshold))
        self._spread[label] = (1.0 - rate) * previous + rate * max(distance, 0.0)
        self._observations[label] = observations + 1

    def _placeholder_vector(self) -> np.ndarray:
        """构造一个与现有质心都尽量正交的单位向量。"""
        dim = int(next(iter(self._centroids.values())).size) if self._centroids else 1
        candidate = np.ones(dim, dtype=np.float64) / np.sqrt(dim)
        for _ in range(4):
            for centroid in self._centroids.values():
                candidate = candidate - float(np.dot(candidate, centroid)) * centroid
            if float(np.linalg.norm(candidate)) > 0.1:
                break
            candidate = np.random.default_rng(len(self._centroids)).normal(size=dim)
        return unit(candidate)

    def _merge_limit(self, keep: int, drop: int) -> float:
        """两个说话人的合并门限（自适应模式随内散度；fixed 模式用固定值）。"""
        if self.config.threshold_mode == "fixed":
            limit = self.config.fixed_merge_threshold
            return float(self.config.fixed_threshold if limit is None else limit)
        combined = self._spread.get(keep, 0.0) + self._spread.get(drop, 0.0)
        return max(self.config.merge_floor, self.config.merge_factor * combined)

    def _merge_converged(self) -> tuple[MergeEvent, ...]:
        """把质心已经收敛到一起的说话人合并（一轮，结果确定）。"""
        events: list[MergeEvent] = []
        changed = True
        while changed:
            changed = False
            labels = self.labels
            for position, keep in enumerate(labels):
                for drop in labels[position + 1:]:
                    if self._observations.get(keep, 0) < self.config.min_observations_to_merge:
                        continue
                    if self._observations.get(drop, 0) < self.config.min_observations_to_merge:
                        continue
                    distance = float(1.0 - np.dot(self._centroids[keep], self._centroids[drop]))
                    if distance <= self._merge_limit(keep, drop):
                        event = self._do_merge(keep, drop)
                        if event is not None:
                            events.append(event)
                            changed = True
                            break
                if changed:
                    break
        return tuple(events)

    def _do_merge(self, keep: int, drop: int) -> MergeEvent | None:
        keep_centroid = self._centroids.get(keep)
        drop_centroid = self._centroids.pop(drop, None)
        if drop_centroid is None:
            return None
        keep_count = self._observations.get(keep, 1)
        drop_count = self._observations.pop(drop, 1)
        keep_spread = self._spread.get(keep, 0.0)
        drop_spread = self._spread.pop(drop, 0.0)
        total = keep_count + drop_count

        if keep_centroid is not None:
            blended = (keep_centroid * keep_count + drop_centroid * drop_count) / max(total, 1)
            self._centroids[keep] = unit(blended)
        else:
            self._centroids[keep] = drop_centroid
        self._observations[keep] = total
        # 合并后的内散度按观测数加权：并进来的簇若波动更大，会抬高整体门限
        self._spread[keep] = (keep_spread * keep_count + drop_spread * drop_count) / max(total, 1)

        # 把指向 drop 的别名（含链式）统一重指到 keep
        self._aliases[drop] = keep
        for alias, target in list(self._aliases.items()):
            if target == drop and alias != drop:
                self._aliases[alias] = keep
        return MergeEvent(keep=keep, drop=drop)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """两个向量的余弦距离（0 = 同向）。"""
    return float(1.0 - np.dot(unit(a), unit(b)))


def mean_vector(vectors: Iterable[np.ndarray]) -> np.ndarray:
    """一组嵌入的归一化均值（供离线评测构造参考质心）。"""
    collected = [unit(v) for v in vectors]
    if not collected:
        return np.zeros(1, dtype=np.float64)
    return unit(np.mean(np.stack(collected), axis=0))
