"""推理层 — 本地模型实现（离线可运行）。

对应开题报告「混合架构（本地模型 + 云端模型）」中的**本地推理**一侧：

* ``LocalIntelligenceService``：本地大模型（Ollama / vLLM / LM Studio 等
  OpenAI 兼容端点），承担**高敏感**会议内容的摘要与决策抽取，数据不出内网；
* ``LocalWhisperSpeechService``：批量语音转写（faster-whisper / CTranslate2）；
* ``LocalRealtimeSpeechService``：实时流式转写（VAD 切分 + 分段识别），
  在无云端连接时以近似 partial / final 双态输出。

设计约束（与云端实现保持同一套契约，上层管线零改动）：

1. **惰性导入**：第三方推理库全部在函数内部 ``import``，未安装时本模块仍可被
   导入，云端路径完全不受影响；
2. **契约一致**：实现 ``SpeechService`` / ``IntelligenceService`` /
   ``RealtimeSpeechService``，出入参与原实现完全相同；
3. **双态约定**：本地实时转写不产生真正的中间结果，故用「收音中…▍」占位表示
   partial（尾缀 ``▍`` 是上层判定 final 的依据，必须保留）；
4. **质量兜底**：本地模型输出统一交给 ``json_parser.parse_json_lenient()``
   三级降级解析，解析失败再回落规则抽取，链路不中断。
"""
from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import Generator

from ..config import DEFAULT_SPEAKER
from ..domain import DecisionPayload, SegmentPayload
from ..diarization.stream import StreamDiarization
from .extraction import RuleElementExtractor, parse_deadline
from .json_parser import parse_llm_content
from .rule_extractor import extract_deadline, extract_speaker_name

# 默认本地服务地址（Ollama 默认端口）
DEFAULT_LLM_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_LLM_MODEL = "qwen2.5:3b-instruct"
DEFAULT_ASR_MODEL = "small"
DEFAULT_ASR_DEVICE = "auto"       # auto | cpu | cuda
DEFAULT_ASR_COMPUTE = "int8"
DEFAULT_REALTIME_CHUNK_SEC = 2.0  # 实时分段时长
DEFAULT_REALTIME_MAX_SEC = 14.0   # 单段最长时长（防长句无限累积）

# HuggingFace 模型下载镜像（国内网络必需；证书校验失败时自动启用）
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"


class LocalModelUnavailable(RuntimeError):
    """本地模型依赖缺失或未就绪时抛出，供网关决定是否降级到云端/规则。"""


def _ensure_hf_endpoint() -> None:
    """确保 HuggingFace 模型下载在国内网络与 Windows 上都能成功。

    处理两类与业务无关、但会直接卡住用户的下载问题：

    1. **镜像**：国内直连 huggingface.co 通常报 ``CERTIFICATE_VERIFY_FAILED``；
    2. **Windows 符号链接**：``huggingface_hub`` 默认在缓存目录用软链接把
       ``snapshots/`` 指向 ``blobs/``，而 Windows 未开启开发者模式时**创建软链接会静默失败**，
       结果是 ``model.bin`` 变成 0 字节文件，加载时报
       ``File model.bin is incomplete``（实测踩坑）。

    因此这里在用户未显式配置时自动切镜像并禁用软链接（改为复制/硬链接）。
    用户已显式配置的变量一律尊重，不做覆盖。
    """
    os.environ.setdefault("HF_ENDPOINT", HF_MIRROR_ENDPOINT)
    # Windows 上禁用软链接，避免 snapshots 出现 0 字节文件
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    # 镜像站点证书链在某些环境仍不完整，关闭 HF 传输层的严格校验
    os.environ.setdefault("HF_HUB_DISABLE_SSL_VERIFY", "1")
    # 避免 xet 传输协议在镜像上不可用导致回退缓慢
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


# ---------------------------------------------------------------------------
# 本地大模型（OpenAI 兼容端点：Ollama / vLLM / LM Studio）
# ---------------------------------------------------------------------------

#: 视为「本机」的主机名，对这些地址必须绕开代理
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})

#: 模型把 Prompt 示例值原样回显时的取值（小参数量模型常见），一律视为「未给出」。
#: 实测 ``qwen2.5:3b-instruct`` 会照抄示例里的 ``"YYYY-MM-DD"`` 与
#: ``"明确决策结论"``，若不识别，决策的期限会丢、任务名会被写成模板文案。
_PLACEHOLDER_ECHOES = frozenset({
    # deadline 示例值
    "yyyy-mm-dd", "yyyy/mm/dd", "yy-mm-dd", "yy/mm/dd",
    "xxxx-xx-xx", "xxxx/xx/xx",
    # 通用「未给出」写法
    "日期", "未指定", "未知", "无", "none", "null", "n/a",
    # task / content / owner 的示例文案
    "明确决策结论", "可执行待办", "待办", "任务",
    "负责人；没有则填未指定", "负责人", "没有则填未指定",
})


def _is_placeholder(value) -> bool:
    """判断取值是否为「模型回显了 Prompt 示例」或「明确表示未给出」。"""
    return str(value or "").strip().lower() in _PLACEHOLDER_ECHOES


def _proxies_for(url: str) -> dict[str, None] | None:
    """回环地址不走代理；远端端点返回 ``None``，交回 ``requests`` 按环境变量处理。

    动机来自「本地部署模型在离线状态下也能正常运行」这一要求。``requests`` 默认
    读取 ``HTTP_PROXY`` / ``HTTPS_PROXY`` 环境变量，并且**对 127.0.0.1 同样生效**。
    于是机器上只要残留一个失效的代理配置（或代理进程已经退出），本地推理就会整体
    调不通——这与模型是否部署成功无关，却会让「离线运行」直接失效。实测本机环境
    即设置了 ``HTTP_PROXY``，故此处在客户端层面显式绕过，而不是依赖用户去配置
    ``NO_PROXY``（最终用户不会配，也不该被要求配）。

    只对回环地址绕过：vLLM / LM Studio 等部署在远端主机时，仍按环境变量走代理。
    """
    try:
        from urllib.parse import urlsplit

        host = (urlsplit(url).hostname or "").lower()
    except ValueError:  # 非法 URL 交给 requests 自己报错
        return None
    if host in _LOOPBACK_HOSTS or host.startswith("127."):
        return {"http": None, "https": None}
    return None


class LocalIntelligenceService:
    """本地大模型服务：与 ``XunfeiIntelligenceService`` 同契约、同 Prompt。

    ``base_url`` 指向任意 OpenAI 兼容端点（默认 Ollama 的 11434 端口）。
    与云端的关键差异：本地响应**没有** ``code`` 字段，因此校验逻辑必须改为
    「仅当存在 code 且非 0 时才判错」，否则所有请求都会被误判为失败。
    """

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        *,
        json_mode: bool | None = None,
        timeout: float = 600.0,
    ):
        self.base_url = (base_url or os.getenv("LOCAL_LLM_BASE_URL", DEFAULT_LLM_BASE_URL)).rstrip("/")
        self.model = model or os.getenv("LOCAL_LLM_MODEL", DEFAULT_LLM_MODEL)
        self.timeout = timeout
        if json_mode is None:
            json_mode = os.getenv("LOCAL_LLM_JSON_MODE", "1") != "0"
        self.json_mode = json_mode

    # -- 对外契约 --

    def analyze(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload]]:
        """分析片段，返回 ``(摘要, 决策列表)``；实现与云端完全一致。"""
        from .llm import PROMPT_TEMPLATE, SYSTEM_PROMPT, WINDOW_SIZE

        if not segments:
            return "未生成摘要（转写内容为空）。", []

        if len(segments) <= WINDOW_SIZE:
            data = self._request(segments, PROMPT_TEMPLATE, SYSTEM_PROMPT)
            decisions = self._build_decisions(data.get("decisions", []), segments)
            return self._finalize_summary(data.get("summary"), segments), decisions

        # 滑窗：本地模型上下文较小，逐窗处理更稳妥
        decisions: list[DecisionPayload] = []
        summary_parts: list[str] = []
        for start in range(0, len(segments), WINDOW_SIZE):
            window = segments[start:start + WINDOW_SIZE]
            data = self._request(window, PROMPT_TEMPLATE, SYSTEM_PROMPT)
            decisions.extend(self._build_decisions(data.get("decisions", []), window))
            part = str(data.get("summary", "") or "").strip()
            if part:
                summary_parts.append(part)
        summary = " ".join(summary_parts)[:400] or self._fallback_summary(segments)
        return summary, self._dedupe(decisions)

    # -- 内部 --

    def _request(self, segments: list[SegmentPayload], prompt_tpl: str, system: str) -> dict:
        try:
            import requests as req
        except ImportError as error:  # pragma: no cover
            raise LocalModelUnavailable("缺少 requests 依赖。") from error

        transcript = self._render(segments)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt_tpl.format(transcript=transcript)},
            ],
            "stream": False,
            "temperature": 0.2,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = req.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=self.timeout,
                proxies=_proxies_for(self.base_url),
            )
        except Exception as error:
            raise LocalModelUnavailable(
                f"无法连接本地大模型（{self.base_url}）：{error}。请确认 Ollama/本地推理服务已启动。"
            ) from error

        try:
            result = response.json()
        except ValueError as error:
            raise LocalModelUnavailable(
                f"本地大模型返回非 JSON（HTTP {response.status_code}）：{response.text[:200]}"
            ) from error

        # 关键差异：本地无 code 字段，只有「存在且非 0」才算错误
        code = result.get("code")
        if isinstance(code, int) and code != 0:
            raise LocalModelUnavailable(f"本地大模型请求失败：{result.get('message', code)}")
        err = result.get("error")
        if isinstance(err, dict) and err:
            raise LocalModelUnavailable(f"本地大模型返回错误：{err.get('message', err)}")

        if "choices" not in result:
            raise LocalModelUnavailable(f"本地大模型返回结构异常：{str(result)[:200]}")

        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise LocalModelUnavailable(f"本地大模型返回结构异常：{str(result)[:200]}") from error

        try:
            return parse_llm_content(content)
        except (ValueError, SyntaxError, json.JSONDecodeError) as error:
            raise LocalModelUnavailable(
                f"本地大模型未返回可解析的 JSON 纪要结果。原始返回: {content[:200]}"
            ) from error

    @staticmethod
    def _render(segments: list[SegmentPayload]) -> str:
        lines = []
        for s in segments:
            if s.speaker and s.speaker != DEFAULT_SPEAKER:
                lines.append(f"{s.speaker}：{s.text}")
            else:
                lines.append(s.text)
        return "\n".join(lines)

    @staticmethod
    def _resolve_deadline(raw, *fallback_texts):
        """解析模型给出的 ``deadline``；拿不到就从句子的原文里按规则归一化。

        小参数量的本地模型会把 Prompt 中的示例值**原样回显**——实测
        ``qwen2.5:3b-instruct`` 对「下周五之前完成」返回 ``"deadline": "YYYY-MM-DD"``，
        而 ``parse_deadline()`` 对占位符只能得到 ``None``，于是每一条决策的期限都
        会被静默丢掉。这里做两步处理：

        1. 占位符与「无/未知」类取值一律视为未给出；
        2. 仍未得到日期时，用规则抽取器从句子的**引用原文**里归一化
           （如「下周五之前完成」→ 具体日期）。这不是猜测——取值来源是原文本身，
           与规则抽取路径同源。

        任何一步都取不到就返回 ``None``，保持「未明确的日期不得编造」。
        """
        text = str(raw or "").strip()
        if _is_placeholder(text):
            text = ""
        parsed = parse_deadline(text)
        if parsed is not None:
            return parsed
        for candidate in fallback_texts:
            found = extract_deadline(candidate or "")
            if found is not None:
                return found
        return None

    @staticmethod
    def _build_decisions(raw_decisions: list, segments: list[SegmentPayload]) -> list[DecisionPayload]:
        from .llm import _infer_owner, _match_source

        decisions: list[DecisionPayload] = []
        for item in raw_decisions:
            if not isinstance(item, dict) or not item.get("content"):
                continue
            source_text = str(item.get("source_text", "未提供原文依据")).strip() or "未提供原文依据"
            matched = _match_source(source_text, segments)
            speaker = matched.speaker if matched else DEFAULT_SPEAKER
            start_time = matched.start_time if matched else ""
            content = str(item.get("content", "")).strip()
            task = str(item.get("task", "")).strip()
            if not task or _is_placeholder(task):
                # 小模型常把示例文案塞进 task；此时退回用 content 作为待办描述
                task = content
            owner = str(item.get("owner", "")).strip()
            if not owner or _is_placeholder(owner):
                owner = _infer_owner(task or content, source_text, speaker)
            decisions.append(DecisionPayload(
                content=content,
                source_text=source_text,
                task=task,
                owner=owner,
                deadline=LocalIntelligenceService._resolve_deadline(
                    item.get("deadline"), source_text, content,
                ),
                extractor="local",
                confidence=0.75,
                speaker=speaker,
                source_start_time=start_time,
            ))
        return decisions

    @staticmethod
    def _finalize_summary(summary, segments: list[SegmentPayload]) -> str:
        summary = str(summary or "").strip()
        if summary:
            return summary
        return LocalIntelligenceService._fallback_summary(segments)

    @staticmethod
    def _fallback_summary(segments: list[SegmentPayload]) -> str:
        preview = "\n".join(s.text for s in segments)[:120].replace("\n", " ")
        return f"转写内容较短，未生成有效摘要。原文：{preview}" if preview else "未生成摘要（转写内容为空）。"

    @staticmethod
    def _dedupe(decisions: list[DecisionPayload]) -> list[DecisionPayload]:
        seen: set[str] = set()
        out: list[DecisionPayload] = []
        for d in decisions:
            key = d.content.strip()
            if key and key not in seen:
                seen.add(key)
                out.append(d)
        return out

    # -- 可用性探测 --

    def is_available(self) -> tuple[bool, str]:
        """探测本地推理服务是否可用，返回 ``(可用, 说明)``。

        ⚠️ 超时压到 0.8 s：该探测会被界面在启动/切页/状态栏等处调用，Ollama 未运行时
        原来两次 3 s 超时会让 GUI 线程各卡约 3–4 s（实测 MainWindow 构造 9.4 s 的主因）。
        探测结果另有 :func:`local_availability` 的 20 s 缓存兜底。
        """
        proxies = _proxies_for(self.base_url)
        try:
            import requests as req
            resp = req.get(f"{self.base_url}/api/tags", timeout=0.8, proxies=proxies)
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if any(self.model.split(":")[0] in name for name in models):
                    return True, f"本地大模型就绪：{self.model}"
                return False, (
                    f"本地服务在线但未找到模型 {self.model}。已安装：{', '.join(models) or '无'}。"
                    f"请执行 ollama pull {self.model}"
                )
        except Exception:
            pass
        # 非 Ollama 端点（vLLM 等）退化为尝试 models 接口
        try:
            import requests as req
            resp = req.get(f"{self.base_url}/v1/models", timeout=0.8, proxies=proxies)
            if resp.status_code == 200:
                return True, f"本地推理服务就绪（{self.base_url}）。"
        except Exception as error:
            return False, f"本地推理服务不可用（{self.base_url}）：{error}"
        return False, f"本地推理服务不可用（{self.base_url}）。"


# ---------------------------------------------------------------------------
# 本地批量语音转写（faster-whisper）
# ---------------------------------------------------------------------------

class LocalWhisperSpeechService:
    """本地批量转写服务：基于 faster-whisper（CTranslate2）。

    与讯飞长语音 API 的差异：一次性本地转录，无需五步轮询；
    输出同样是带起止时间戳的 ``SegmentPayload`` 列表。
    """

    def __init__(
        self,
        model_size: str = "",
        *,
        device: str = "",
        compute_type: str = "",
    ):
        self.model_size = model_size or os.getenv("LOCAL_ASR_MODEL", DEFAULT_ASR_MODEL)
        self.device = (device or os.getenv("LOCAL_ASR_DEVICE", DEFAULT_ASR_DEVICE)).lower()
        self.compute_type = compute_type or os.getenv("LOCAL_ASR_COMPUTE", DEFAULT_ASR_COMPUTE)
        # 批量转写提速：beam_size=1（贪心解码）+ 显式线程数；可用环境变量覆盖回 5 追求精度
        try:
            self.beam_size = max(1, int(os.getenv("LOCAL_ASR_BEAM_SIZE", "1") or 1))
        except ValueError:
            self.beam_size = 1
        try:
            self.cpu_threads = max(0, int(os.getenv("LOCAL_ASR_CPU_THREADS", "0") or 0))
        except ValueError:
            self.cpu_threads = 0
        self._model = None
        self._lock = threading.Lock()

    # -- 模型加载 --

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise LocalModelUnavailable(
                "未安装 faster-whisper。请执行：pip install -r requirements-local.txt"
            ) from error

        _ensure_hf_endpoint()

        device = self.device
        if device == "auto":
            device = "cuda" if self._cuda_available() else "cpu"
        compute = self.compute_type
        if device == "cpu" and compute in ("float16", "auto"):
            compute = "int8"

        with self._lock:
            if self._model is None:
                extra = {"cpu_threads": self.cpu_threads} if self.cpu_threads else {}
                try:
                    self._model = WhisperModel(
                        self.model_size, device=device, compute_type=compute, **extra,
                    )
                except Exception as error:
                    if device == "cuda":
                        # GPU 不可用时回落 CPU，保证链路可运行
                        try:
                            self._model = WhisperModel(
                                self.model_size, device="cpu", compute_type="int8", **extra,
                            )
                        except Exception as cpu_error:
                            raise LocalModelUnavailable(
                                _model_load_hint(self.model_size, cpu_error)
                            ) from cpu_error
                    else:
                        raise LocalModelUnavailable(
                            _model_load_hint(self.model_size, error)
                        ) from error
        return self._model

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch  # noqa: F401
            return torch.cuda.is_available()
        except Exception:
            try:
                import ctranslate2
                return ctranslate2.get_cuda_device_count() > 0
            except Exception:
                return False

    # -- 对外契约 --

    def transcribe(self, audio_path: str | None) -> list[SegmentPayload]:
        if not audio_path or not Path(audio_path).exists():
            raise RuntimeError("未找到上传的音频文件，无法进行本地语音识别。")

        import numpy as np

        from ..audio import read_pcm_from_file
        from .asr import format_timestamp_ms

        model = self._load()
        # 用项目自己的 miniaudio 解码，避免 faster-whisper 内部走 av 触发
        # av 19.x 的兼容性错误（av.open(metadata_errors=...) 已被移除）
        pcm = read_pcm_from_file(audio_path)
        audio_array = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        try:
            segments_iter, info = model.transcribe(
                audio_array, language="zh", vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                beam_size=self.beam_size,
                condition_on_previous_text=False,
                # whisper 对中文容易输出繁体，用提示词把输出拉到简体书面语
                initial_prompt="以下是普通话会议内容，请使用简体中文转写。",
            )
            segments: list[SegmentPayload] = []
            for item in segments_iter:
                text = (item.text or "").strip()
                # whisper 中文标点偶尔用「﹐﹑﹒」等小标点，统一成常用标点，便于 Word 导出
                text = (text.replace("﹐", "，").replace("﹑", "，").replace("﹒", "。")
                        .replace("﹗", "！").replace("﹖", "？"))
                if not text:
                    continue
                segments.append(SegmentPayload(
                    format_timestamp_ms(int(item.start * 1000)),
                    format_timestamp_ms(int(item.end * 1000)),
                    text,
                    "会议转写片段。",
                ))
        except Exception as error:
            raise RuntimeError(f"本地语音识别失败：{error}") from error

        if not segments:
            raise RuntimeError("本地识别未返回任何文本，请检查音频内容是否含清晰人声。")
        return segments

    def is_available(self) -> tuple[bool, str]:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False, "未安装 faster-whisper（pip install -r requirements-local.txt）。"
        return True, f"本地识别就绪：faster-whisper {self.model_size}"


# ---------------------------------------------------------------------------
# 本地实时流式转写（VAD 切分 + 分段识别）
# ---------------------------------------------------------------------------

class LocalRealtimeSpeechService:
    """本地实时转写：用 VAD 切分语音段，逐段送入 Whisper 识别。

    与云端 RTASR 的差异：本地**没有**真正的中间识别结果，因此：

    * 未成段的音频以 ``收音中…▍`` 占位作为 partial（``▍`` 是上层判定 final 的依据）；
    * 成段（达到 ``chunk_sec`` 或检测到长静音）后识别，产出 final 片段；
    * 端到端延迟 ≈ chunk_sec + 单次推理耗时（GPU 约 2.5–3.5s，CPU 约 4–8s）。

    **说话人分离接线**：本地链路的切分边界由本模块自己决定，所以时间戳是
    自己算出来的（累计已消费字节数 ÷ 32 字节/毫秒），与云端「等引擎回传
    ``bg``/``ed``」不同。挂上 ``diarization`` 后即可在离线环境下也给出
    说话人归属——这正是报告里「本地声学聚类是主线、云端角色分离只是增强」
    的落地依据：断网时分离能力不退化。
    """

    def __init__(
        self,
        model_size: str = "",
        *,
        chunk_sec: float | None = None,
        max_sec: float | None = None,
        diarization: "StreamDiarization | None" = None,
    ):
        self._asr = LocalWhisperSpeechService(model_size)
        self.chunk_sec = chunk_sec or float(os.getenv("LOCAL_ASR_CHUNK_SEC", DEFAULT_REALTIME_CHUNK_SEC))
        self.max_sec = max_sec or DEFAULT_REALTIME_MAX_SEC
        self.tracker = SpeakerTracker()
        #: 流式说话人分离器（可选）；None 时退化为「按姓名传播」的旧行为
        self.diarization = diarization

    # -- 契约实现 --

    def transcribe_stream(self, audio_path: str) -> Generator[list[SegmentPayload], None, None]:
        """文件来源：整段读入 PCM，按帧模拟推送后逐段识别。"""
        from ..audio import read_pcm_from_file

        if not audio_path or not Path(audio_path).exists():
            raise RuntimeError("未找到音频文件，无法进行本地实时转写。")
        pcm = read_pcm_from_file(audio_path)

        def _frames():
            chunk_bytes = int(self.chunk_sec * 32000)
            for i in range(0, len(pcm), chunk_bytes):
                yield pcm[i:i + chunk_bytes]
                time.sleep(min(self.chunk_sec, 1.0))  # 模拟实时推进

        yield from self._consume_frames(_frames(), None)

    def transcribe_stream_from_queue(
        self,
        audio_queue: "queue.Queue",
        stop_event: "threading.Event | None" = None,
    ) -> Generator[list[SegmentPayload], None, None]:
        """设备来源：从采集队列边取边识别，支持随时停止。"""
        yield from self._consume_frames(self._queue_frames(audio_queue, stop_event), stop_event)

    # -- 内部 --

    def _queue_frames(self, audio_queue: "queue.Queue", stop_event):
        chunk_bytes = int(self.chunk_sec * 32000)
        buffer = b""
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                chunk = audio_queue.get(timeout=0.3)
            except queue.Empty:
                if buffer:
                    yield buffer
                    buffer = b""
                continue
            if chunk is None:
                break
            buffer += chunk
            if len(buffer) >= chunk_bytes:
                yield buffer
                buffer = b""
        if buffer:
            yield buffer

    def _consume_frames(self, frames, stop_event) -> Generator[list[SegmentPayload], None, None]:
        segments: list[SegmentPayload] = []
        pending = b""
        consumed_ms = 0.0          # 已送入分离时间轴的音频时长
        #: 上一次判定的说话人，供「本段无判定」时沿用
        last_label = ""

        def _label(chunk_ms: float, text: str) -> str:
            nonlocal last_label
            if self.diarization is None:
                # 未启用分离：退化为按自我介绍传播姓名
                return self.tracker.update(text)
            start_ms = consumed_ms - chunk_ms
            result = self.diarization.speaker_for(start_ms, consumed_ms, text=text)
            prefix = self.diarization.diarizer.config.label_prefix
            for event in result.merges:
                old = self.diarization.resolve(f"{prefix}-{event.drop}")
                new = self.diarization.resolve(f"{prefix}-{event.keep}")
                if not old or old == new:
                    continue
                for payload in segments:
                    if payload.speaker == old:
                        payload.speaker = new
            label = result.label
            if label:
                name = extract_speaker_name(text)
                if name:
                    self.diarization.diarizer.rename(label, name)
                last_label = self.diarization.resolve(label)
            return last_label

        for chunk in frames:
            if stop_event is not None and stop_event.is_set():
                break
            pending += chunk
            if self.diarization is not None:
                self.diarization.feed(chunk)
            consumed_ms += len(chunk) / 32.0        # 16kHz/16bit 单声道 = 32 字节/毫秒
            # 先产出「收音中」partial，保证界面持续刷新
            if pending:
                yield segments[:] + [SegmentPayload("LIVE", "", "收音中…▍", "正在识别…")]

            chunk_ms = len(pending) / 32.0
            text = self._transcribe_chunk(pending)
            pending = b""
            if not text:
                continue
            speaker = _label(chunk_ms, text)
            end_sec = len(segments) * self.chunk_sec
            segments.append(SegmentPayload(
                self._fmt(end_sec), self._fmt(end_sec + self.chunk_sec),
                text, "会议转写片段。", speaker,
            ))
            yield segments[:]

        # 收尾：处理残余音频（``pending`` 里的字节已在循环中计入 ``consumed_ms``，
        # 此处不再重复累加，否则时间戳会整体后移）
        if pending and (stop_event is None or not stop_event.is_set()):
            chunk_ms = len(pending) / 32.0
            text = self._transcribe_chunk(pending)
            if text:
                speaker = _label(chunk_ms, text)
                end_sec = len(segments) * self.chunk_sec
                segments.append(SegmentPayload(
                    self._fmt(end_sec), self._fmt(end_sec + self.chunk_sec),
                    text, "会议转写片段。", speaker,
                ))
        if segments:
            yield segments[:]

    def _transcribe_chunk(self, pcm: bytes) -> str:
        if len(pcm) < 3200:  # 少于 0.1 秒视为噪声
            return ""
        import numpy as np
        try:
            model = self._asr._load()
        except LocalModelUnavailable:
            raise
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        try:
            seg_iter, _ = model.transcribe(audio, language="zh", beam_size=1, vad_filter=False)
            return "".join(s.text or "" for s in seg_iter).strip()
        except Exception:
            return ""

    @staticmethod
    def _fmt(seconds: float) -> str:
        seconds = int(seconds)
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def is_available(self) -> tuple[bool, str]:
        return self._asr.is_available()


class SpeakerTracker:
    """说话人归属传播（本地与云端共用同一套规则）。"""

    def __init__(self) -> None:
        self.current = DEFAULT_SPEAKER

    def update(self, text: str) -> str:
        name = extract_speaker_name(text)
        if name:
            self.current = name
        return self.current


def _model_load_hint(model_size: str, error: Exception) -> str:
    """把模型加载失败翻译成可操作的排查步骤（避免只抛出一串英文异常）。"""
    text = str(error)
    lowered = text.lower()
    if "incomplete" in lowered or "failed to read" in lowered:
        return (
            f"本地识别模型 {model_size} 文件不完整：{text}。\n"
            f"Windows 上未开启开发者模式时，huggingface_hub 创建软链接会静默失败，"
            f"导致 snapshots 下的模型文件为 0 字节。\n"
            f"处理：设置 HF_HUB_DISABLE_SYMLINKS=1 后删除缓存重下：\n"
            f"  PowerShell:  $env:HF_HUB_DISABLE_SYMLINKS=\"1\"\n"
            f"  然后删除 %USERPROFILE%\\.cache\\huggingface\\hub\\models--Systran--faster-whisper-{model_size}\n"
            f"（本系统已自动设置该变量；若仍报此错，说明旧缓存未清理干净）"
        )
    if "metadata_errors" in lowered:
        return (
            f"av 与 faster-whisper 版本不兼容：{text}。\n"
            f"原因：av 19.x 改了 ffmpeg 绑定 API，av.open() 不再接受 metadata_errors 参数。\n"
            f"修复：降级 av 到 15 以下，例如  pip install \"av==13.1.0\"\n"
            f"（Python 3.13 上没有 av 14.x 的预编译包，13.1.0 是最早支持 3.13 的版本）。"
        )
    if "certificate" in lowered or "ssl" in lowered or "connect" in lowered:
        return (
            f"下载本地识别模型 {model_size} 失败（网络/证书问题）：{text}。\n"
            f"国内网络建议手动设置镜像后重试：\n"
            f"  PowerShell:  $env:HF_ENDPOINT=\"https://hf-mirror.com\"\n"
            f"  Bash:        export HF_ENDPOINT=https://hf-mirror.com\n"
            f"或预先下载模型到本地目录，再用 LOCAL_ASR_MODEL 指向该目录。"
        )
    if "cuda" in lowered or "cudnn" in lowered or "cublas" in lowered:
        return (
            f"加载本地识别模型 {model_size} 的 GPU 版本失败：{text}。\n"
            f"请改用 CPU 运行：在 .env 中设置 LOCAL_ASR_DEVICE=cpu（会自动使用 int8）。"
        )
    if "no space" in lowered or "disk" in lowered:
        return f"磁盘空间不足，无法下载本地识别模型 {model_size}：{text}"
    return (
        f"加载本地识别模型 {model_size} 失败：{text}。\n"
        f"请确认模型名有效（如 tiny/base/small/medium/large-v3），且首次运行时有网络下载模型。"
    )


# ---------------------------------------------------------------------------
# 可用性汇总（供网关与界面展示）
# ---------------------------------------------------------------------------

#: 本地能力探测缓存（避免界面线程在启动/切页时反复被网络超时阻塞）
_AVAIL_CACHE: tuple[float, dict[str, tuple[bool, str]]] | None = None
_AVAIL_LOCK = threading.Lock()
_AVAIL_TTL = 20.0


def refresh_local_availability() -> None:
    """清空本地能力探测缓存（用户点「检测」或配置变化时调用）。"""
    global _AVAIL_CACHE
    with _AVAIL_LOCK:
        _AVAIL_CACHE = None


def _asr_availability() -> tuple[bool, str]:
    """按当前 LOCAL_ASR_ENGINE 报告本地识别状态（实时引擎 + 批量 whisper 分开说）。"""
    try:
        whisper_ok, whisper_msg = LocalWhisperSpeechService().is_available()
    except Exception as error:  # pragma: no cover - 探测失败按不可用处理
        whisper_ok, whisper_msg = False, str(error)

    from ..config import local_asr_engine

    if local_asr_engine() != "funasr":
        return whisper_ok, whisper_msg

    from .funasr_asr import default_model_dir

    model_dir = default_model_dir()
    model_ready = model_dir.exists() and (model_dir / "model.pt").exists()
    if model_ready and whisper_ok:
        return True, "本地识别就绪：FunASR 流式（实时）+ faster-whisper（批量）"
    if model_ready:
        return True, f"本地识别就绪：FunASR 流式（实时）；批量 faster-whisper 不可用（{whisper_msg}）"
    if whisper_ok:
        return True, "FunASR 模型未找到，实时将回落 faster-whisper（批量就绪）"
    return False, "本地识别不可用：未找到 FunASR 模型，faster-whisper 也未安装"


def local_availability() -> dict[str, tuple[bool, str]]:
    """检测三类本地能力的可用性（20 s 缓存，避免重复阻塞界面线程）。"""
    global _AVAIL_CACHE
    now = time.time()
    with _AVAIL_LOCK:
        if _AVAIL_CACHE is not None and now - _AVAIL_CACHE[0] < _AVAIL_TTL:
            return dict(_AVAIL_CACHE[1])

    result: dict[str, tuple[bool, str]] = {}
    try:
        result["llm"] = LocalIntelligenceService().is_available()
    except Exception as error:
        result["llm"] = (False, str(error))
    try:
        result["asr"] = _asr_availability()
    except Exception as error:
        result["asr"] = (False, str(error))
    with _AVAIL_LOCK:
        _AVAIL_CACHE = (now, dict(result))
    return result
