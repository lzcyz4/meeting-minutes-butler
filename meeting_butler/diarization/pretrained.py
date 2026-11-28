"""流式处理层 — 预训练说话人嵌入（可选增强后端）。

背景：内置的 26 维统计池化嵌入（MFCC 均值/标准差 + 基频统计，见 ``embedding.py``）
**零依赖、离线可运行**，在受控仿真语料上可用；但在真实远场会议上区分不开说话人——
公开语料实测 DER 55.61%，与「全场算一个人」的基线 54.55% 持平，误差几乎全在混淆项
（见 `evaluation/README.md` §6）。本模块用 3D-Speaker 的 **CAM++ 中文模型**替换这条
嵌入通路，代价是两个可选依赖与一个 27 MB 的模型文件。

分工与降级
----------
* 默认（``use_pretrained_embedding=False``）仍走统计池化：纯 numpy、无模型文件即可运行；
* 打开后若依赖缺失或模型未下载，**自动回退**到统计池化，并在 ``describe()`` 里说明原因；
* 两者产出都是「L2 归一化向量 + 元信息」，上层聚类（余弦距离）无需任何改动。

依赖（两者都**惰性导入**，未安装不影响主链路）
---------------------------------------------
* ``onnxruntime``：ONNX 推理（本项目已作为既有依赖）；
* ``kaldi_native_fbank``：与本模型训练时一致的 80 维 Kaldi fbank。自行实现易有细微偏差，
  故要求该库；缺失时本后端不可用。

模型文件
--------
默认 ``data/models/speaker_embedding/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx``
（``data/`` 已被 .gitignore 忽略）。获取：``python -m meeting_butler.diarization.pretrained --download``。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "data" / "models" / "speaker_embedding"
MODEL_FILE = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
MODEL_URLS = (
    "https://hf-mirror.com/csukuangfj/speaker-embedding-models/resolve/main/"
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
)
MODEL_MIN_BYTES = 20 << 20
EMBED_DIM = 192
SAMPLE_RATE = 16000
#: 短于该时长不做嵌入（统计量不稳，交给上层沿用上一位说话人）
MIN_EMBED_MS = 300.0

# 进程级缓存：模型 27 MB，绝不能每个片段重建
_SESSION = None
_SESSION_PATH: Path | None = None
_LAST_ERROR: str | None = None


def model_path() -> Path:
    return MODEL_DIR / MODEL_FILE


def model_ready(path: Path | None = None) -> bool:
    target = Path(path) if path else model_path()
    return target.exists() and target.stat().st_size >= MODEL_MIN_BYTES


def download_model(force: bool = False) -> Path:
    """下载 CAM++ 模型到 ``data/models/speaker_embedding/``。"""
    import requests

    target = model_path()
    if model_ready(target) and not force:
        return target
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in MODEL_URLS:
        try:
            print(f"下载 {url}")
            with requests.get(url, stream=True, timeout=300,
                              proxies={"http": None, "https": None}) as resp:
                resp.raise_for_status()
                tmp = target.with_suffix(".part")
                with tmp.open("wb") as handle:
                    for block in resp.iter_content(1 << 20):
                        handle.write(block)
            tmp.replace(target)
            print(f"完成 {target}  {target.stat().st_size / 2**20:.1f} MB")
            return target
        except Exception as exc:  # 逐个源回退
            last_error = exc
            print(f"  失败 {type(exc).__name__}: {str(exc)[:120]}")
    raise RuntimeError(f"模型下载失败：{last_error}")


def _dependencies() -> tuple[object | None, object | None, str]:
    """惰性导入两个可选依赖，返回 ``(knf, ort, 失败原因)``。"""
    try:
        import kaldi_native_fbank as knf  # noqa: F401
    except Exception as exc:
        return None, None, f"未安装 kaldi_native_fbank（{type(exc).__name__}）"
    try:
        import onnxruntime as ort  # noqa: F401
    except Exception as exc:
        return None, None, f"未安装 onnxruntime（{type(exc).__name__}）"
    return knf, ort, ""


def available(path: Path | None = None) -> bool:
    """依赖与模型是否齐备（不触发模型加载）。"""
    knf, ort, _ = _dependencies()
    return knf is not None and ort is not None and model_ready(path)


def describe(path: Path | None = None) -> str:
    """一句话说明当前后端状态，便于界面/日志展示。"""
    knf, ort, reason = _dependencies()
    if knf is None or ort is None:
        return f"预训练嵌入不可用：{reason}（回退统计池化）"
    if not model_ready(path):
        return (
            "预训练嵌入不可用：模型文件缺失（回退统计池化）；"
            "可执行 python -m meeting_butler.diarization.pretrained --download"
        )
    return f"预训练嵌入可用：CAM++ 中文模型（{EMBED_DIM} 维）"


def fbank(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """80 维 Kaldi fbank（参数与 3D-Speaker / sherpa-onnx 训练配置一致）。"""
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = float(sample_rate)
    opts.frame_opts.dither = 0.0            # 推理阶段禁用抖动
    opts.frame_opts.snip_edges = False      # 与模型训练一致（不裁边）
    opts.frame_opts.window_type = "povey"
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20.0
    opts.mel_opts.high_freq = -400.0
    opts.use_energy = False

    computer = knf.OnlineFbank(opts)
    computer.accept_waveform(int(sample_rate), np.asarray(samples, dtype=np.float32).tolist())
    computer.input_finished()
    frames = computer.num_frames_ready
    if frames <= 0:
        return np.zeros((0, 80), dtype=np.float32)
    return np.array([computer.get_frame(i) for i in range(frames)], dtype=np.float32)


def _as_float(samples: bytes | np.ndarray) -> np.ndarray:
    """把 ``int16 PCM 字节`` 或浮点数组统一成 [-1, 1] 的 float32 单声道。"""
    if isinstance(samples, (bytes, bytearray)):
        array = np.frombuffer(bytes(samples), dtype="<i2").astype(np.float32) / 32768.0
    else:
        array = np.asarray(samples, dtype=np.float32)
        if array.size and np.max(np.abs(array)) > 1.5:   # 传进来的可能是 int16 量级
            array = array / 32768.0
    if array.ndim > 1:
        array = array[:, 0]
    return np.ascontiguousarray(array, dtype=np.float32)


class PretrainedSpeakerEmbedder:
    """CAM++ 说话人嵌入（懒加载 ONNX 会话，进程内复用）。"""

    def __init__(self, path: Path | None = None, *, num_threads: int = 1):
        self._path = Path(path) if path else model_path()
        self._num_threads = num_threads
        self._session = None
        self._input_name = "x"
        self._reason = ""

    @property
    def available(self) -> bool:
        if self._session is not None:
            return True
        return available(self._path)

    @property
    def reason(self) -> str:
        return self._reason or describe(self._path)

    def _load(self):
        global _SESSION, _SESSION_PATH, _LAST_ERROR
        if _SESSION is not None and _SESSION_PATH == self._path:
            self._session = _SESSION
            self._input_name = _SESSION.get_inputs()[0].name
            return True
        _, ort, reason = _dependencies()
        if ort is None:
            self._reason = reason
            return False
        if not model_ready(self._path):
            self._reason = "模型文件缺失"
            return False
        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, int(self._num_threads))
            session = ort.InferenceSession(
                str(self._path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # pragma: no cover - 依赖/文件损坏
            self._reason = f"模型加载失败：{type(exc).__name__}"
            _LAST_ERROR = self._reason
            return False
        _SESSION, _SESSION_PATH = session, self._path
        self._session = session
        self._input_name = session.get_inputs()[0].name
        return True

    def embed(self, samples: bytes | np.ndarray, *, sample_rate: int = SAMPLE_RATE) -> np.ndarray | None:
        """返回 L2 归一化的 192 维嵌入；不可用或片段过短时返回 ``None``。"""
        wave = _as_float(samples)
        duration_ms = wave.size * 1000.0 / max(sample_rate, 1)
        if duration_ms < MIN_EMBED_MS:
            return None
        if not self._load():
            return None
        feats = fbank(wave, sample_rate)
        if feats.shape[0] < 3:
            return None
        output = self._session.run(None, {self._input_name: feats[None, :, :]})[0]
        vector = np.asarray(output, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-12:
            return None
        return (vector / norm).astype(np.float32)


def build_embedder(enable: bool = True, path: Path | None = None) -> PretrainedSpeakerEmbedder | None:
    """按可用性返回嵌入器；关闭或不可用时返回 ``None``（调用方回退统计池化）。"""
    if not enable:
        return None
    embedder = PretrainedSpeakerEmbedder(path)
    return embedder if embedder.available else None


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="预训练说话人嵌入（CAM++）")
    parser.add_argument("--download", action="store_true", help="下载模型文件")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    parser.add_argument("--probe", action="store_true", help="打印可用性诊断")
    args = parser.parse_args(argv)

    if args.download:
        download_model(force=args.force)
    if args.probe or not args.download:
        print(describe())
        print(f"模型路径：{model_path()}")
        print(f"模型就绪：{model_ready()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
