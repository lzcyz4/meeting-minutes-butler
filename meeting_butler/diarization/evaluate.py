"""流式处理层 — 说话人分离评测（DER 与说话人纯度）。

对应开题报告「研究内容（4）系统集成与对比测试」与「研究方法（3）」中
「以精确率、召回率与 F1 值评价效果」的思路——抽取用 P/R/F1，说话人分离
则用国际通用的 **DER（Diarization Error Rate，说话人日志错误率）**。

DER 的定义（时间口径）：

```
DER = (漏检 + 误报 + 混淆) / 参考语音总时长
```

* **漏检（miss）**：参考里有人在说话，系统没给说话人；
* **误报（false alarm）**：参考里是静音，系统却判出有人在说话；
* **混淆（confusion）**：两边都在说话，但系统给的说话人与正确的不是同一个。

两个实现上的关键取舍：

1. **边界容差（collar）**：参考标注的切换点前后各 ``collar_ms`` 毫秒不计分。
   人耳与人工标注都无法精确界定「换人的那一瞬」，不留容差会把 ±100ms 的
   边界抖动全部算成错误，使指标失去区分力。这是 DER 的通行做法。
2. **说话人映射**：系统产出的是匿名编号（SPK-1/SPK-2），与参考编号之间没有
   天然对应关系。因此先按「共现帧数最多」求最优映射，再算混淆。这里用
   匈牙利算法求**最优**匹配而非贪心近似——本系统的说话人数量少（≤8），
   最优解的代价可忽略，而贪心在某些重叠分布下会给出偏高的错误率，掩盖
   真实性能。

同时给出**说话人纯度**（每个参考说话人被判到其主导标签的比例）作为补充：
DER 是一个聚合数字，纯度表能直观看出「是某一个人判错了，还是全员都判错」，
便于定位问题。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .timeline import TimelineSegment

#: 帧网格步长（毫秒）：10ms 与 MFCC 帧移一致，且足以分辨正常语速的换人
DEFAULT_STEP_MS = 10.0
#: 边界容差（毫秒）
DEFAULT_COLLAR_MS = 250.0


@dataclass
class DiarizationScore:
    """一次评测的结果。时间量均以毫秒计。"""

    miss_ms: float
    false_alarm_ms: float
    confusion_ms: float
    speaker_error_ms: float
    reference_speech_ms: float
    der: float
    miss_rate: float
    false_alarm_rate: float
    confusion_rate: float
    mapping: dict[str, str] = field(default_factory=dict)      # 系统标签 → 参考说话人
    unmapped: list[str] = field(default_factory=list)          # 未参与映射的系统标签
    purity: list[dict] = field(default_factory=list)
    speaker_count_reference: int = 0
    speaker_count_hypothesis: int = 0

    def to_dict(self) -> dict:
        return {
            "der": round(self.der, 4),
            "miss_rate": round(self.miss_rate, 4),
            "false_alarm_rate": round(self.false_alarm_rate, 4),
            "confusion_rate": round(self.confusion_rate, 4),
            "reference_speech_ms": int(self.reference_speech_ms),
            "speaker_count_reference": self.speaker_count_reference,
            "speaker_count_hypothesis": self.speaker_count_hypothesis,
            "mapping": dict(self.mapping),
        }

    def summary(self) -> str:
        """一行式描述，便于写入报告与日志。"""
        return (
            f"DER={self.der * 100:.2f}%"
            f"（漏检 {self.miss_rate * 100:.2f}% / 误报 {self.false_alarm_rate * 100:.2f}%"
            f" / 混淆 {self.confusion_rate * 100:.2f}%）"
            f"｜参考说话人 {self.speaker_count_reference} 人"
            f"｜系统输出 {self.speaker_count_hypothesis} 人"
        )


# ---------------------------------------------------------------------------
# 匈牙利算法（最小代价完全匹配）
# ---------------------------------------------------------------------------

def linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """求解矩形代价矩阵的最小代价匹配，返回 ``(行索引, 列索引)``。

    实现为最短增广路形式的匈牙利算法（Kuhn–Munkres），复杂度 ``O(n²m)``。
    自行实现而非引入 scipy：本项目的说话人数量在 10 以内，规模极小；
    与之相对，多引入一个科学计算依赖只为这一处调用并不划算，而算法本身
    只有几十行、行为完全确定，更适合在论文中说明与实证。
    """
    cost_matrix = np.asarray(cost, dtype=np.float64)
    if cost_matrix.ndim != 2:
        raise ValueError("代价矩阵必须是二维数组")
    rows_count, cols_count = cost_matrix.shape
    if rows_count == 0 or cols_count == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)

    transposed = False
    if rows_count > cols_count:
        cost_matrix = cost_matrix.T
        rows_count, cols_count = cols_count, rows_count
        transposed = True

    infinity = float("inf")
    row_potential = np.zeros(rows_count + 1, dtype=np.float64)
    col_potential = np.zeros(cols_count + 1, dtype=np.float64)
    match_row = np.zeros(cols_count + 1, dtype=int)   # match_row[col] = row
    way = np.zeros(cols_count + 1, dtype=int)

    for row in range(1, rows_count + 1):
        match_row[0] = row
        col0 = 0
        min_slack = np.full(cols_count + 1, infinity, dtype=np.float64)
        used = np.zeros(cols_count + 1, dtype=bool)

        while True:
            used[col0] = True
            current_row = match_row[col0]
            delta = infinity
            col1 = 0
            for col in range(1, cols_count + 1):
                if used[col]:
                    continue
                slack = cost_matrix[current_row - 1, col - 1] - row_potential[current_row] - col_potential[col]
                if slack < min_slack[col]:
                    min_slack[col] = slack
                    way[col] = col0
                if min_slack[col] < delta:
                    delta = min_slack[col]
                    col1 = col
            for col in range(cols_count + 1):
                if used[col]:
                    row_potential[match_row[col]] += delta
                    col_potential[col] -= delta
                else:
                    min_slack[col] -= delta
            col0 = col1
            if match_row[col0] == 0:
                break

        while col0 != 0:
            col1 = way[col0]
            match_row[col0] = match_row[col1]
            col0 = col1

    assignment_rows: list[int] = []
    assignment_cols: list[int] = []
    for col in range(1, cols_count + 1):
        if match_row[col] != 0:
            assignment_rows.append(match_row[col] - 1)
            assignment_cols.append(col - 1)
    rows_out = np.array(assignment_rows, dtype=int)
    cols_out = np.array(assignment_cols, dtype=int)
    if transposed:
        return cols_out, rows_out
    return rows_out, cols_out


# ---------------------------------------------------------------------------
# 帧网格铺设与 DER 计算
# ---------------------------------------------------------------------------

def _build_grid(
    segments: list[TimelineSegment],
    num_frames: int,
    step_ms: float,
) -> np.ndarray:
    """把区间标注铺到帧网格上，返回每帧的说话人标签（``None`` 表示无语音）。

    同一帧出现多个标签时（重叠语音）取标签名最小者，保证结果确定；
    当前语料与系统输出均为非重叠语音，此分支仅为稳健性兜底。
    """
    grid: list[str | None] = [None] * num_frames
    for segment in segments:
        first = max(0, int(np.floor(segment.start_ms / step_ms)))
        last = min(num_frames, int(np.ceil(segment.end_ms / step_ms)))
        for index in range(first, last):
            existing = grid[index]
            if existing is None or segment.speaker < existing:
                grid[index] = segment.speaker
    return np.array(grid, dtype=object)


def _boundary_mask(
    segments: list[TimelineSegment],
    num_frames: int,
    step_ms: float,
    collar_ms: float,
) -> np.ndarray:
    """切换点 ±collar 的帧标记为不计分。"""
    mask = np.zeros(num_frames, dtype=bool)
    if collar_ms <= 0:
        return mask
    radius = int(np.ceil(collar_ms / step_ms))
    for segment in segments:
        for boundary in (segment.start_ms, segment.end_ms):
            center = int(round(boundary / step_ms))
            low = max(0, center - radius)
            high = min(num_frames, center + radius + 1)
            mask[low:high] = True
    return mask


def compute_der(
    reference: list[TimelineSegment],
    hypothesis: list[TimelineSegment],
    *,
    step_ms: float = DEFAULT_STEP_MS,
    collar_ms: float = DEFAULT_COLLAR_MS,
) -> DiarizationScore:
    """计算说话人日志错误率 DER。"""
    if not reference:
        raise ValueError("参考标注为空，无法计算 DER")

    total_ms = max(
        [segment.end_ms for segment in reference] + [segment.end_ms for segment in hypothesis]
    )
    num_frames = max(1, int(np.ceil(total_ms / step_ms)))

    ref_grid = _build_grid(reference, num_frames, step_ms)
    hyp_grid = _build_grid(hypothesis, num_frames, step_ms)
    ignored = _boundary_mask(reference, num_frames, step_ms, collar_ms)
    scored = ~ignored

    ref_speech = scored & (ref_grid != None)   # noqa: E711 - 逐元素比较，非真值判断
    hyp_speech = scored & (hyp_grid != None)   # noqa: E711
    both_speech = ref_speech & hyp_speech

    total_speech_frames = int(np.count_nonzero(ref_speech))
    if total_speech_frames == 0:
        raise ValueError("参考语音总时长为 0（容差设置过大或标注为空）")

    ref_speakers = sorted({grid for grid in ref_grid[ref_speech].tolist()})
    hyp_speakers = sorted({grid for grid in hyp_grid[hyp_speech].tolist()})

    # 共现矩阵：行=系统标签，列=参考说话人
    overlap = np.zeros((len(hyp_speakers), len(ref_speakers)), dtype=np.float64)
    hyp_index = {label: i for i, label in enumerate(hyp_speakers)}
    ref_index = {label: j for j, label in enumerate(ref_speakers)}
    both_labels = np.flatnonzero(both_speech)
    for frame in both_labels:
        hyp_label = hyp_grid[frame]
        ref_label = ref_grid[frame]
        overlap[hyp_index[hyp_label], ref_index[ref_label]] += 1.0

    rows, cols = linear_sum_assignment(-overlap)   # 取负 → 最大化共现
    mapping = {hyp_speakers[r]: ref_speakers[c] for r, c in zip(rows.tolist(), cols.tolist())}

    # 混淆：两边都在说话，但系统标签映射后与参考不一致
    confusion_frames = 0
    reference_by_frame = ref_grid
    for frame in both_labels:
        hyp_label = hyp_grid[frame]
        mapped = mapping.get(hyp_label)
        if mapped != reference_by_frame[frame]:
            confusion_frames += 1

    miss_frames = int(np.count_nonzero(ref_speech & ~hyp_speech))
    fa_frames = int(np.count_nonzero(hyp_speech & ~ref_speech))

    miss_ms = miss_frames * step_ms
    fa_ms = fa_frames * step_ms
    confusion_ms = confusion_frames * step_ms
    total_speech_ms = total_speech_frames * step_ms
    speaker_error_ms = miss_ms + confusion_ms

    unmapped = [label for label in hyp_speakers if label not in mapping]
    return DiarizationScore(
        miss_ms=miss_ms,
        false_alarm_ms=fa_ms,
        confusion_ms=confusion_ms,
        speaker_error_ms=speaker_error_ms,
        reference_speech_ms=total_speech_ms,
        der=(miss_ms + fa_ms + confusion_ms) / total_speech_ms,
        miss_rate=miss_ms / total_speech_ms,
        false_alarm_rate=fa_ms / total_speech_ms,
        confusion_rate=confusion_ms / total_speech_ms,
        mapping=mapping,
        unmapped=unmapped,
        purity=speaker_purity(reference, hypothesis, step_ms=step_ms, collar_ms=collar_ms),
        speaker_count_reference=len(ref_speakers),
        speaker_count_hypothesis=len(hyp_speakers),
    )


def speaker_purity(
    reference: list[TimelineSegment],
    hypothesis: list[TimelineSegment],
    *,
    step_ms: float = DEFAULT_STEP_MS,
    collar_ms: float = DEFAULT_COLLAR_MS,
) -> list[dict]:
    """逐参考说话人的纯度：他被判到哪个系统标签、占其语音时长的比例。"""
    if not reference:
        return []
    total_ms = max(segment.end_ms for segment in reference)
    num_frames = max(1, int(np.ceil(total_ms / step_ms)))
    ref_grid = _build_grid(reference, num_frames, step_ms)
    hyp_grid = _build_grid(hypothesis, num_frames, step_ms)
    ignored = _boundary_mask(reference, num_frames, step_ms, collar_ms)

    rows: list[dict] = []
    for speaker in sorted({grid for grid in ref_grid.tolist() if grid is not None}):
        mask = (~ignored) & (ref_grid == speaker)
        frames = np.flatnonzero(mask)
        if frames.size == 0:
            rows.append({"speaker": speaker, "total_ms": 0, "best_label": "", "purity": 0.0, "labels": {}})
            continue
        labels = hyp_grid[frames]
        counts: dict[str, int] = {}
        for label in labels.tolist():
            key = label if label is not None else "（未判定）"
            counts[key] = counts.get(key, 0) + 1
        best_label, best_count = max(counts.items(), key=lambda item: (item[1], str(item[0])))
        rows.append({
            "speaker": speaker,
            "total_ms": int(frames.size * step_ms),
            "best_label": best_label,
            "purity": best_count / frames.size,
            "labels": {key: round(value / frames.size, 4) for key, value in counts.items()},
        })
    return rows


def format_purity_table(score: DiarizationScore) -> str:
    """把纯度表渲染成等宽文本（供训练/评测脚本直接打印）。"""
    if not score.purity:
        return "（无纯度数据）"
    lines = [f"{'参考说话人':<12}{'主导标签':<12}{'纯度':>8}{'语音时长':>10}"]
    for row in score.purity:
        lines.append(
            f"{row['speaker']:<12}{row['best_label'] or '—':<12}"
            f"{row['purity'] * 100:>7.1f}%{row['total_ms'] / 1000:>9.1f}s"
        )
    return "\n".join(lines)
