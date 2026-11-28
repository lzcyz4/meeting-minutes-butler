"""预训练说话人嵌入（CAM++）与离线凝聚聚类 — 纯函数测试。

不联网、不写文件。依赖缺失或模型未下载的用例自动跳过，
保证无模型环境下也能验证聚类逻辑本身。
"""
from __future__ import annotations

import numpy as np
import pytest

from meeting_butler.diarization.batch_cluster import (
    agglomerative_labels,
    refine_by_centroids,
    remap_speakers_by_overlap,
)
from meeting_butler.diarization.embedding import unit
from meeting_butler.diarization.pretrained import (
    EMBED_DIM,
    PretrainedSpeakerEmbedder,
    available,
    describe,
    model_ready,
)
from meeting_butler.diarization.timeline import TimelineSegment
from meeting_butler.domain import SegmentPayload


def _group_vectors() -> list[np.ndarray]:
    """三组各自紧密、组间远离的单位向量。"""
    base = unit(np.array([1.0, 0.0, 0.0, 0.0]))
    second = unit(np.array([0.0, 1.0, 0.0, 0.0]))
    third = unit(np.array([0.0, 0.0, 1.0, 0.0]))
    vectors = []
    for center in (base, second, third):
        for _ in range(3):
            noise = np.random.default_rng(len(vectors)).normal(0, 0.01, 4)
            vectors.append(unit(center + noise))
    return vectors


def test_agglomerative_labels_recovers_groups():
    vectors = _group_vectors()
    labels = agglomerative_labels(vectors, threshold=0.55)
    assert len(set(labels)) == 3
    for offset in range(0, 9, 3):
        assert labels[offset] == labels[offset + 1] == labels[offset + 2]


def test_agglomerative_labels_threshold_controls_merge():
    vectors = _group_vectors()
    # 门限小于组内噪声距离（~1e-4）→ 每段一簇
    assert len(set(agglomerative_labels(vectors, threshold=1e-9))) == 9
    # 门限能吸收组内噪声、但远小于组间距离 → 恰好三簇
    assert len(set(agglomerative_labels(vectors, threshold=0.01))) == 3
    # 门限超过组间距离 → 全并一簇
    assert len(set(agglomerative_labels(vectors, threshold=1.9))) == 1


def test_agglomerative_labels_skips_missing_vectors():
    vectors = _group_vectors()
    vectors[1] = None
    labels = agglomerative_labels(vectors, threshold=0.55)
    assert labels[1] == ""
    assert len(set(labels) - {""}) == 3


def test_agglomerative_labels_handles_empty_input():
    assert agglomerative_labels([]) == []
    assert agglomerative_labels([None, None]) == ["", ""]


def test_agglomerative_labels_max_clusters_cap():
    vectors = _group_vectors()
    labels = agglomerative_labels(vectors, threshold=1.9, max_clusters=2)
    assert len(set(labels)) >= 2


def test_model_ready_requires_large_file():
    """模型文件过小时视为未就绪（半截下载不应被当成可用模型）。"""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    assert model_ready(root / "definitely_missing.onnx") is False
    # 仓库里的小文件（几 KB）远小于 20 MB 阈值 → 必须判为未就绪
    assert model_ready(root / "pytest.ini") is False


def test_pretrained_availability_consistent_with_description():
    """可用性与 describe() 的说法必须一致，避免界面提示与真实行为冲突。"""
    ready = available()
    statement = describe()
    if ready:
        assert "可用" in statement and "不可用" not in statement
    else:
        assert "不可用" in statement


def test_embedding_dim_constant():
    assert EMBED_DIM == 192


# ---------------------------------------------------------------------------
# 需要依赖与模型文件的用例：缺失时跳过
# ---------------------------------------------------------------------------

def test_fbank_shape_80_dims():
    pytest.importorskip("kaldi_native_fbank")
    from meeting_butler.diarization.pretrained import fbank

    samples = (0.1 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)
    features = fbank(samples, 16000)
    assert features.ndim == 2
    assert features.shape[0] > 90          # 1 秒约 100 帧（10ms 跳）
    assert features.shape[1] == 80


def test_pretrained_embedding_is_normalized_192dims():
    if not available():
        pytest.skip("预训练嵌入不可用（缺依赖或模型未下载）")
    embedder = PretrainedSpeakerEmbedder()
    samples = (0.1 * np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)).astype(np.float32)
    vector = embedder.embed(samples)
    assert vector is not None
    assert vector.shape == (EMBED_DIM,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-4)


def test_pretrained_embedding_rejects_too_short_segment():
    if not available():
        pytest.skip("预训练嵌入不可用")
    embedder = PretrainedSpeakerEmbedder()
    assert embedder.embed(np.zeros(800, dtype=np.float32)) is None   # 50 ms


# ---------------------------------------------------------------------------
# 离线重聚类接线：标签回填、质心细化、配置开关
# ---------------------------------------------------------------------------

def _payload(start: str, end: str, speaker: str = "SPK-0") -> SegmentPayload:
    return SegmentPayload(start_time=start, end_time=end, text="示例语句", speaker=speaker)


def test_remap_speakers_by_overlap_picks_max_overlap():
    segments = [
        _payload("00:00", "00:02"),     # 0–2000ms：与 SPK-1 重叠 1500、SPK-2 重叠 500
        _payload("00:03", "00:04"),     # 3000–4000ms：完全落在 SPK-2 里
    ]
    islands = [
        TimelineSegment(0, 1500, "SPK-1"),
        TimelineSegment(1500, 3000, "SPK-2"),
        TimelineSegment(3000, 5000, "SPK-2"),
    ]
    refined = remap_speakers_by_overlap(segments, islands)
    assert [item.speaker for item in refined] == ["SPK-1", "SPK-2"]
    assert refined[0].text == segments[0].text      # 其余字段不变


def test_remap_speakers_keeps_original_when_no_overlap():
    segments = [_payload("01:00", "01:02", speaker="原标签")]
    islands = [TimelineSegment(0, 1000, "SPK-1")]
    refined = remap_speakers_by_overlap(segments, islands)
    assert refined[0].speaker == "原标签"


def test_remap_speakers_without_islands_is_noop():
    segments = [_payload("00:00", "00:01", speaker="甲")]
    assert remap_speakers_by_overlap(segments, [])[0].speaker == "甲"


def test_refine_by_centroids_fixes_misassigned_points():
    """Lloyd 细化应把被错分的片段拉回它真正所属的簇。"""
    vectors = _group_vectors()
    labels = list(agglomerative_labels(vectors, threshold=0.55))
    # 故意把每组的第一个片段改到别的簇
    labels[0] = labels[3]
    labels[3] = labels[0]
    refined = refine_by_centroids(vectors, labels, iterations=3)
    assert refined[0] == refined[1] == refined[2]
    assert refined[3] == refined[4] == refined[5]
    assert refined[0] != refined[3]


def test_offline_diarization_backend_switch(monkeypatch):
    from meeting_butler.config import offline_diarization_backend

    monkeypatch.setenv("DIARIZATION_OFFLINE", "off")
    assert offline_diarization_backend() == "off"
    monkeypatch.setenv("DIARIZATION_OFFLINE", "0")
    assert offline_diarization_backend() == "off"
    monkeypatch.setenv("DIARIZATION_OFFLINE", "statistical")
    assert offline_diarization_backend() == "statistical"
    monkeypatch.setenv("DIARIZATION_OFFLINE", "pretrained")
    assert offline_diarization_backend() == "pretrained"
    monkeypatch.delenv("DIARIZATION_OFFLINE", raising=False)
    assert offline_diarization_backend() in ("statistical", "pretrained")   # auto
