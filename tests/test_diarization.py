"""说话人分离 — 单元测试（开题报告主线：研究内容 1）。

覆盖四块，全部离线运行（只依赖 numpy）：

* 帧级特征与 VAD（``diarization.features``）：分帧、MFCC 形状、基频量程、
  多判据浊音掩码、语音岛切分；
* 段级嵌入（``diarization.embedding``）：维度、加权统计、基频分块的
  z 分数不可退化、噪声鲁棒性；
* 在线聚类与命名（``diarization.cluster`` / ``namer``）：自适应阈值、
  合并、标签只增不复用、姓名绑定；
* 端到端（``diarization.diarizer`` / ``stream`` / ``evaluate`` / ``benchmark``）：
  分离器契约、流式接线的线程安全与时间对齐、DER 口径、仿真语料的
  可复现性。
"""
import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meeting_butler.diarization import (
    EMBED_DIM,
    AudioTimeline,
    ClusterConfig,
    DiarizationConfig,
    EmbeddingConfig,
    FeatureConfig,
    OnlineSpeakerCluster,
    SpeakerDiarizer,
    SpeakerNamer,
    StreamDiarization,
    build_diarizer,
    build_stream_diarization,
    compute_der,
    cosine_distance,
    extract_frames,
    segment_embedding,
    speech_islands,
    speaker_purity,
)
from meeting_butler.diarization.benchmark import (
    DEFAULT_SCENARIOS,
    run_scenario,
    segment_by_vad,
)
from meeting_butler.diarization.embedding import frame_weights
from meeting_butler.diarization.evaluate import linear_sum_assignment
from meeting_butler.diarization.features import (
    BYTES_PER_MS,
    estimate_f0,
    float_to_pcm,
    pcm_to_float,
    pitch_track,
)
from meeting_butler.diarization.namer import label_text, parse_label
from meeting_butler.diarization.simulate import (
    DEFAULT_PROFILES,
    scripted_conversation,
    synthesize_turn,
)
from meeting_butler.diarization.timeline import TimelineSegment

SR = 16_000


def _tone(freq: float, ms: int, amplitude: float = 0.35) -> np.ndarray:
    """生成一段带谐波的准周期信号（模拟人声，供特征与基频用例）。"""
    t = np.arange(int(SR * ms / 1000.0)) / SR
    wave = np.zeros_like(t)
    for k, gain in enumerate((1.0, 0.5, 0.3, 0.15), start=1):
        wave += gain * np.sin(2 * np.pi * freq * k * t)
    return wave / np.max(np.abs(wave)) * amplitude


# ---------------------------------------------------------------------------
# 帧级特征与 VAD
# ---------------------------------------------------------------------------

def test_pcm_roundtrip_preserves_signal():
    signal = _tone(150.0, 200)
    pcm = float_to_pcm(signal)
    assert isinstance(pcm, bytes)
    assert len(pcm) == signal.size * 2
    back = pcm_to_float(pcm)
    assert back.size == signal.size
    assert np.max(np.abs(back - signal)) < 2e-4


def test_frame_shapes_and_ratio_are_consistent():
    frames = extract_frames(_tone(180.0, 1000), FeatureConfig())
    assert frames.mfcc.shape[0] == frames.energy_db.size
    assert frames.mfcc.shape[1] == FeatureConfig().n_mfcc
    assert frames.f0.size == frames.energy_db.size
    assert 0.0 <= frames.speech_ratio <= 1.0


def test_base_pitch_is_estimated_for_all_voice_types():
    """基频必须能覆盖整条音域——25ms 窗在低音上只装得下 2.6 个周期，会漏检。"""
    cfg = FeatureConfig()
    for profile in DEFAULT_PROFILES:
        turn = synthesize_turn(profile, 1500, rng=np.random.default_rng(3))
        frames = extract_frames(np.asarray(turn, dtype=np.float64), cfg)
        pitches = frames.f0[np.isfinite(frames.f0)]
        assert pitches.size >= 20, f"{profile.f0}Hz 的有效基频帧过少：{pitches.size}"
        median = float(np.median(pitches))
        # 允许 ±25% 的偏差（合成语料有逐音节 ±5% 的音高漂移）
        assert abs(median - profile.f0) / profile.f0 < 0.25


def test_base_pitch_tracks_pitch_order():
    """不同说话人的基频估计必须保持单调次序，否则音高线索不可用。"""
    cfg = FeatureConfig()
    medians = []
    for profile in DEFAULT_PROFILES:
        turn = synthesize_turn(profile, 1500, rng=np.random.default_rng(3))
        pitches = extract_frames(np.asarray(turn, dtype=np.float64), cfg).f0
        pitches = pitches[np.isfinite(pitches)]
        medians.append(float(np.median(pitches)))
    assert medians == sorted(medians), f"基频次序错乱：{medians}"


def test_pitch_track_voicing_is_high_for_periodic_low_for_noise():
    rng = np.random.default_rng(0)
    cfg = FeatureConfig()
    tone = np.asarray(_tone(140.0, 300), dtype=np.float64)
    noise = rng.normal(scale=0.3, size=tone.size)

    speech_voicing, speech_f0 = pitch_track(
        __import__("meeting_butler.diarization.features", fromlist=["x"]).frame_signal(
            tone, cfg.f0_frame_len, cfg.hop_len,
        ), cfg,
    )
    noise_voicing, noise_f0 = pitch_track(
        __import__("meeting_butler.diarization.features", fromlist=["x"]).frame_signal(
            noise, cfg.f0_frame_len, cfg.hop_len,
        ), cfg,
    )
    assert np.mean(speech_voicing) > 0.5
    assert np.mean(noise_voicing) < 0.30
    assert np.isfinite(speech_f0).sum() > np.isfinite(noise_f0).sum()


def test_voicing_gate_rejects_noise_frames():
    """周期性判据必须能挡住噪声：低声噪比下能量判据会失效，靠的就是这一条。"""
    conv = scripted_conversation(turns=6, speakers=2, seed=5, snr_db=10.0)
    frames = extract_frames(np.asarray(conv.waveform, dtype=np.float64), FeatureConfig())
    hop_ms = FeatureConfig().hop_len * 1000.0 / SR
    n = frames.voiced.size
    # 把参考区间之间的空隙当作「纯噪声帧」
    gap_idx: list[int] = []
    prev = 0
    for ref in conv.reference:
        if ref.start_ms > prev:
            gap_idx.extend(range(min(int(prev / hop_ms), n), min(int(ref.start_ms / hop_ms), n)))
        prev = ref.end_ms
    assert gap_idx, "参考标注没有间歇期，无法验证噪声判据"
    gap_ratio = float(frames.voiced[np.array(gap_idx)].mean())
    assert gap_ratio < 0.25, f"间歇期被误判为语音的比例过高：{gap_ratio:.3f}"


def test_speech_islands_split_on_silence():
    signal = np.concatenate([_tone(160.0, 700), np.zeros(SR // 2), _tone(160.0, 700)])
    islands = speech_islands(signal, FeatureConfig())
    assert len(islands) == 2


# ---------------------------------------------------------------------------
# 段级嵌入
# ---------------------------------------------------------------------------

def test_embedding_dimension_and_unit_norm():
    emb = segment_embedding(_tone(150.0, 1200), EmbeddingConfig())
    assert emb is not None
    assert len(emb) == EMBED_DIM == 26
    assert abs(float(np.linalg.norm(emb.vector)) - 1.0) < 1e-4


def test_embedding_rejects_too_short_audio():
    assert segment_embedding(_tone(150.0, 30), EmbeddingConfig()) is None
    assert segment_embedding(b"", EmbeddingConfig()) is None


def test_frame_weights_are_gain_invariant():
    """权重只取决于帧能量相对本段最低浊音帧的差值，因此与录音增益无关。"""
    energy = np.array([-60.0, -50.0, -40.0, -30.0])
    assert np.allclose(frame_weights(energy, cap_db=100.0),
                       frame_weights(energy + 25.0, cap_db=100.0))
    assert frame_weights(np.zeros(0)).size == 0


def test_frame_weights_cap_prevents_one_loud_frame_from_dominating():
    energy = np.array([-60.0, -58.0, -20.0])
    capped = frame_weights(energy, cap_db=10.0)
    assert capped[-1] == pytest.approx(10.0)
    assert capped[0] == pytest.approx(0.0)
    assert capped[1] < capped[-1]


def test_frame_weights_favour_high_snr_frames():
    energy = np.array([-60.0, -50.0, -30.0, -20.0])
    weights = frame_weights(energy, cap_db=30.0)
    assert weights[3] > weights[2] > weights[1] > weights[0]
    assert np.all(weights >= 0.0)


def test_pitch_block_is_not_degenerate_across_speakers():
    """两维基频分块必须先标准化：直接单位化会把音高信息抹平，所有人几乎同向量。"""
    vectors = []
    for profile in DEFAULT_PROFILES:
        turn = synthesize_turn(profile, 1800, rng=np.random.default_rng(11))
        emb = segment_embedding(np.asarray(turn, dtype=np.float64), EmbeddingConfig())
        assert emb is not None
        vectors.append(emb.vector)
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            distance = cosine_distance(vectors[i], vectors[j])
            assert distance > 0.02, f"说话人 {i} 与 {j} 的嵌入几乎重合：{distance:.4f}"


def test_same_speaker_distance_below_cross_speaker_distance():
    """同人两次发言的距离必须小于不同人的距离——分离可行的充要条件。"""
    cfg = EmbeddingConfig()
    rng = np.random.default_rng(17)
    first = segment_embedding(
        np.asarray(synthesize_turn(DEFAULT_PROFILES[0], 1800, rng=rng), dtype=np.float64), cfg)
    second = segment_embedding(
        np.asarray(synthesize_turn(DEFAULT_PROFILES[0], 1800, rng=rng), dtype=np.float64), cfg)
    other = segment_embedding(
        np.asarray(synthesize_turn(DEFAULT_PROFILES[3], 1800, rng=rng), dtype=np.float64), cfg)
    within = cosine_distance(first.vector, second.vector)
    across = min(cosine_distance(first.vector, other.vector),
                 cosine_distance(second.vector, other.vector))
    assert within < across, f"组内 {within:.4f} 不小于组间 {across:.4f}"


def test_require_pitch_default_is_false_so_speakers_do_not_vanish():
    """基频测不出时默认「置零继续」而非「放弃该段」，否则低音说话人会整段消失。"""
    assert EmbeddingConfig().require_pitch is False


# ---------------------------------------------------------------------------
# 在线聚类与命名
# ---------------------------------------------------------------------------

def test_cluster_separates_two_well_separated_directions():
    cluster = OnlineSpeakerCluster(ClusterConfig())
    a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    first = cluster.assign(a)
    assert first.created and first.label == 1
    for _ in range(3):
        assert cluster.assign(a + 0.01).label == 1
    second = cluster.assign(b)
    assert second.created and second.label == 2
    assert cluster.speaker_count == 2


def test_cluster_labels_are_never_reused_after_merge():
    """合并后旧编号不得再被分配：编号复用会让审计轨迹出现歧义。"""
    cluster = OnlineSpeakerCluster(ClusterConfig())
    cluster.assign(np.array([1.0, 0.0, 0.0]))
    cluster.assign(np.array([0.0, 1.0, 0.0]))
    cluster.assign(np.array([1.0, 0.0, 0.0]))
    cluster.assign(np.array([0.0, 1.0, 0.0]))
    event = cluster.merge(1, 2)
    assert event is not None and event.keep == 1 and event.drop == 2
    assert cluster.resolve(2) == 1
    fresh = cluster.assign(np.array([0.0, 0.0, 1.0]))
    assert fresh.label not in (1, 2), "合并掉的编号被复用"


def test_cluster_threshold_grows_with_spread():
    cluster = OnlineSpeakerCluster(ClusterConfig(min_threshold=0.05))
    assert cluster.threshold(1) == pytest.approx(0.05)   # 观测不足时用下限
    for _ in range(6):
        cluster.assign(np.array([1.0, 0.0, 0.0]))
    assert cluster.threshold(1) >= 0.05


def test_namer_binds_name_without_stealing():
    namer = SpeakerNamer()
    # 人工改名是权威操作，必须生效
    assert namer.bind("SPK-1", "王坤")
    assert namer.resolve("SPK-1") == "王坤"
    assert namer.is_manual("SPK-1")
    assert namer.bind("SPK-1", "")           # 空名等价于解绑
    assert namer.resolve("SPK-1") == "SPK-1"
    assert not namer.is_manual("SPK-1")


def test_namer_observation_does_not_steal_name_across_labels():
    """同一姓名出现在两个编号上时只记冲突，绝不抢名——否则先说话的人会被顶掉。"""
    namer = SpeakerNamer()
    namer.observe("SPK-1", "我是王坤")
    assert namer.resolve("SPK-1") == "王坤"
    namer.observe("SPK-2", "大家好，我是王坤")
    assert namer.resolve("SPK-2") == "SPK-2"
    assert namer.resolve("SPK-1") == "王坤"
    assert namer.conflicts, "应当记录一条合并建议"


def test_namer_manual_binding_beats_later_observation():
    namer = SpeakerNamer()
    namer.bind("SPK-1", "李总")
    namer.observe("SPK-1", "我是王坤")
    assert namer.resolve("SPK-1") == "李总"


def test_label_helpers():
    assert parse_label("SPK-3") == 3
    assert parse_label("SPK-0") == 0
    assert parse_label("王坤") is None
    assert label_text("SPK-3") == "说话人 3"
    assert label_text("王坤") == "王坤"


# ---------------------------------------------------------------------------
# 分离器与流式接线
# ---------------------------------------------------------------------------

def test_build_diarizer_always_returns_usable_instance():
    """恒返回实例：关闭时通过配置生效，调用方不必到处判空。"""
    assert build_stream_diarization(enabled=False) is None
    off = build_diarizer(False)
    assert off is not None and not off.enabled
    update = off.assign(float_to_pcm(_tone(150.0, 1200)))
    assert update.turn is None and update.label == ""


def test_diarizer_assigns_and_reports_stats():
    """两位音色差异明显的说话人交替发言，应稳定判出 2 类（允许偶发多出 1 类）。"""
    diarizer = SpeakerDiarizer(DiarizationConfig())
    rng = np.random.default_rng(23)
    labels = []
    for index in (0, 3, 0, 3, 0, 3):
        pcm = float_to_pcm(np.asarray(
            synthesize_turn(DEFAULT_PROFILES[index], 3000, rng=rng), dtype=np.float64))
        update = diarizer.assign(pcm, start_ms=0, end_ms=3000)
        assert update.turn is not None
        labels.append(update.label)
    assert 2 <= diarizer.speaker_count <= 3, f"检出的说话人数异常：{diarizer.speaker_count}"
    # 两个真实说话人各自的片段必须落在各自的主要标签上
    assert labels[0] == labels[2] == labels[4]
    assert labels[1] == labels[3] == labels[5]
    assert labels[0] != labels[1]
    rows = diarizer.snapshot()
    assert all(row["segments"] > 0 and row["speech_ms"] > 0 for row in rows)
    assert sum(row["segments"] for row in rows) == 6


def test_diarizer_skips_short_and_silent_segments():
    diarizer = SpeakerDiarizer(DiarizationConfig())
    assert diarizer.assign(float_to_pcm(_tone(150.0, 120)), start_ms=0, end_ms=120).turn is None
    silence = float_to_pcm(np.zeros(SR))
    assert diarizer.assign(silence, start_ms=0, end_ms=1000).turn is None
    assert diarizer.stats["skipped_short"] == 1


def test_timeline_slices_by_milliseconds():
    timeline = AudioTimeline(keep_ms=5000)
    timeline.append(float_to_pcm(_tone(150.0, 1000)))
    assert timeline.total_ms == pytest.approx(1000.0, abs=1.0)
    chunk = timeline.slice_ms(200, 700)
    assert len(chunk) == pytest.approx(500 * BYTES_PER_MS, abs=64)
    assert timeline.slice_ms(700, 700) == b""


def test_timeline_trims_old_audio():
    timeline = AudioTimeline(keep_ms=1000)
    timeline.append(float_to_pcm(_tone(150.0, 3000)))
    assert timeline.total_ms == pytest.approx(3000.0, abs=1.0)
    assert timeline.retained_ms <= 1000 + 1
    assert timeline.slice_ms(0, 500) == b""          # 已越出保留窗口


def test_stream_diarization_aligns_timestamps_to_pushed_audio():
    stream = StreamDiarization()
    rng = np.random.default_rng(29)
    # 先推入两位说话人各一段，再按时间戳回溯取音
    first = float_to_pcm(np.asarray(synthesize_turn(DEFAULT_PROFILES[0], 2500, rng=rng), dtype=np.float64))
    second = float_to_pcm(np.asarray(synthesize_turn(DEFAULT_PROFILES[3], 2500, rng=rng), dtype=np.float64))
    stream.feed(first)
    stream.feed(second)

    a = stream.speaker_for(0, 2500)
    b = stream.speaker_for(2500, 5000)
    assert a.label and b.label
    assert a.label != b.label


def test_stream_diarization_inherits_previous_speaker_on_silence():
    stream = StreamDiarization()
    rng = np.random.default_rng(31)
    speech = float_to_pcm(np.asarray(
        synthesize_turn(DEFAULT_PROFILES[0], 2500, rng=rng), dtype=np.float64))
    stream.feed(speech)
    first = stream.speaker_for(0, 2500)
    assert first.label
    stream.feed(float_to_pcm(np.zeros(SR)))
    silent = stream.speaker_for(2500, 3500)
    assert silent.inherited and silent.label == first.label


def test_stream_diarization_is_thread_safe_under_concurrent_push():
    """推送线程写音频、消费线程读结果——真实链路的并发关系，必须不死锁。"""
    stream = StreamDiarization()
    rng = np.random.default_rng(37)
    block = float_to_pcm(np.asarray(
        synthesize_turn(DEFAULT_PROFILES[1], 1500, rng=rng), dtype=np.float64))
    stop = threading.Event()

    def pump() -> None:
        for _ in range(20):
            if stop.is_set():
                return
            stream.feed(block)
            time.sleep(0.002)

    worker = threading.Thread(target=pump, daemon=True)
    worker.start()
    labels = []
    for _ in range(6):
        labels.append(stream.speaker_for(0, 1500).label)
    stop.set()
    worker.join(timeout=5)
    assert not worker.is_alive(), "并发推送下出现阻塞"
    assert any(labels)


def test_disabled_diarization_degrades_silently():
    stream = StreamDiarization(build_diarizer(False))
    stream.feed(float_to_pcm(_tone(150.0, 500)))
    result = stream.speaker_for(0, 500)
    assert result.inherited and result.label == ""


# ---------------------------------------------------------------------------
# 流式接线的服务级契约（不依赖网络与音频设备）
# ---------------------------------------------------------------------------

def test_cloud_service_requests_role_separation_in_url():
    from meeting_butler.services.asr import XunfeiRealtimeSpeechService

    service = XunfeiRealtimeSpeechService("app", "key")
    assert "roleType=2" in service._build_ws_url()
    plain = XunfeiRealtimeSpeechService("app", "key", role_separation=False)
    assert "roleType" not in plain._build_ws_url()


def test_cloud_service_extract_role_reads_rl_field():
    from meeting_butler.services.asr import XunfeiRealtimeSpeechService
    import json

    payload = json.dumps({"cn": {"st": {"rl": "2", "bg": "0", "ed": "100", "type": "0"}}})
    assert XunfeiRealtimeSpeechService._extract_role(payload) == 2
    assert XunfeiRealtimeSpeechService._extract_role("{bad json") == 0
    assert XunfeiRealtimeSpeechService._extract_role(json.dumps({"cn": {}})) == 0


def test_local_realtime_service_accepts_diarization():
    from meeting_butler.services.local import LocalRealtimeSpeechService

    service = LocalRealtimeSpeechService(chunk_sec=1.0)
    assert service.diarization is None          # 未挂载时保持旧行为
    stream = StreamDiarization()
    attached = LocalRealtimeSpeechService(chunk_sec=1.0, diarization=stream)
    assert attached.diarization is stream


# ---------------------------------------------------------------------------
# 评测（DER）与仿真语料
# ---------------------------------------------------------------------------

def test_hungarian_matches_brute_force_on_small_cases():
    import itertools

    rng = np.random.default_rng(41)
    for size in (1, 2, 3, 4):
        cost = rng.random((size, size))
        rows, cols = linear_sum_assignment(cost)
        chosen = sum(cost[r, c] for r, c in zip(rows, cols))
        best = min(
            sum(cost[i, perm[i]] for i in range(size))
            for perm in itertools.permutations(range(size))
        )
        assert chosen == pytest.approx(best)


def test_der_is_zero_for_perfect_hypothesis():
    reference = [
        TimelineSegment(0, 2000, "A"),
        TimelineSegment(2500, 4500, "B"),
    ]
    score = compute_der(reference, list(reference))
    assert score.der == pytest.approx(0.0)
    assert score.speaker_count_reference == score.speaker_count_hypothesis == 2


def test_der_counts_miss_and_false_alarm():
    reference = [TimelineSegment(0, 2000, "A")]
    empty = compute_der(reference, [])
    assert empty.miss_ms > 0 and empty.der == pytest.approx(1.0)
    spurious = compute_der(reference, [TimelineSegment(0, 2000, "A"),
                                       TimelineSegment(3000, 4000, "B")])
    assert spurious.false_alarm_ms > 0


def test_der_is_invariant_to_label_permutation():
    """DER 必须先做最优标签映射，否则编号顺序不同会被算成全错。"""
    reference = [TimelineSegment(0, 2000, "A"), TimelineSegment(2500, 4500, "B")]
    swapped = [TimelineSegment(0, 2000, "B"), TimelineSegment(2500, 4500, "A")]
    assert compute_der(reference, swapped).der == pytest.approx(0.0)


def test_purity_reports_one_per_speaker():
    reference = [TimelineSegment(0, 2000, "A"), TimelineSegment(2500, 4500, "B")]
    hypothesis = [TimelineSegment(0, 2000, "X"), TimelineSegment(2500, 4500, "Y")]
    rows = speaker_purity(reference, hypothesis)
    assert len(rows) == 2
    assert all(row["purity"] == pytest.approx(1.0) for row in rows)


def test_simulated_conversation_is_reproducible_and_has_reference():
    first = scripted_conversation(turns=6, speakers=3, seed=99)
    second = scripted_conversation(turns=6, speakers=3, seed=99)
    assert np.array_equal(first.waveform, second.waveform)
    assert len(first.reference) == 6
    assert {seg.speaker for seg in first.reference} == {"SPK-1", "SPK-2", "SPK-3"}
    # 参考标注必须铺在同一条毫秒时间轴上，且互不重叠
    for earlier, later in zip(first.reference, first.reference[1:]):
        assert earlier.end_ms <= later.start_ms
    assert first.reference[-1].end_ms <= first.duration_ms + 1


def test_vad_segmentation_matches_turns_under_clean_audio():
    conv = scripted_conversation(turns=8, speakers=2, seed=7)
    segments = segment_by_vad(conv.waveform)
    assert len(segments) == len(conv.reference), "无噪声下语音岛数应等于发言轮数"


def test_two_speaker_clean_scenario_scores_zero_der():
    """两位音色差异明显的说话人、无噪声：系统必须完全正确（回归基准）。"""
    scenario = DEFAULT_SCENARIOS[0]
    result = run_scenario(scenario)
    assert result.acoustic.der == pytest.approx(0.0)
    assert result.acoustic.miss_ms == 0
    assert result.acoustic.false_alarm_ms == 0
    assert result.detected_speakers == 2


def test_acoustic_clustering_beats_single_speaker_baseline():
    """声学聚类的平均 DER 必须显著优于「不做分离」的基线，否则等于白做。"""
    from meeting_butler.diarization.benchmark import run_scenarios

    results = run_scenarios()
    acoustic = sum(r.acoustic.der for r in results) / len(results)
    baseline = sum(r.single.der for r in results) / len(results)
    assert acoustic < baseline * 0.5, f"聚类 {acoustic:.3f} 未明显优于单说话人 {baseline:.3f}"
