"""流式处理层 — 语音识别服务（批量长语音 + 实时流式）。

对应开题报告「接入层 / 流式处理层」：

* ``XunfeiSpeechService``：讯飞长语音转写 HTTP API（batch），用于离线批处理；
* ``XunfeiRealtimeSpeechService``：讯飞实时语音转写 WebSocket API（RTASR），
  以 1280 字节 / 40ms 分帧推送 PCM，区分 partial / final 两态回传。

两者都实现 ``SpeechService`` 契约，上层管线不感知具体实现。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import queue
import threading
import time
from pathlib import Path
from typing import Generator, Protocol
from urllib.parse import urlencode

from ..audio import (
    FRAME_INTERVAL,
    FRAME_SIZE,
    read_pcm_from_file,
)
from ..config import DEFAULT_SPEAKER
from ..domain import DecisionPayload, SegmentPayload
from ..diarization.stream import StreamDiarization
from .rule_extractor import extract_speaker_name


def infer_speaker(text: str) -> str:
    """从单句文本推断说话人姓名（自我介绍），无则返回空串。

    供实时转写链路做「说话人归属传播」：一旦某句出现「我是王坤」，
    后续未自报家门的语句都归到王坤名下，使决策可溯源到具体发言人。
    """
    return extract_speaker_name(text)


class SpeechService(Protocol):
    """语音识别契约：给定音频路径返回片段列表。"""

    def transcribe(self, audio_path: str | None) -> list[SegmentPayload]: ...


class IntelligenceService(Protocol):
    """决策要素抽取契约：给定片段返回 ``(摘要, 决策列表)``。"""

    def analyze(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload]]: ...


class RealtimeSpeechService(Protocol):
    """实时语音识别契约：以生成器逐帧产出当前累计片段。"""

    def transcribe_stream(self, audio_path: str) -> Generator[list[SegmentPayload], None, None]: ...


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def generate_xunfei_signa(app_id: str, secret_key: str, ts: str) -> str:
    """生成讯飞 API 所需 HMAC-SHA1 签名。"""
    md5_hex = hashlib.md5((app_id + ts).encode("utf-8")).hexdigest()
    digest = hmac.new(secret_key.encode("utf-8"), md5_hex.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("utf-8")


def format_timestamp_ms(ms: int) -> str:
    seconds = ms // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def has_meaningful_text(text: str) -> bool:
    """判断文本是否含有效字符（过滤纯标点 / 空白片段）。"""
    import re
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text or ""))


class SliceIdGenerator:
    """讯飞长语音 API 所需的递增 slice_id 生成器。"""

    def __init__(self) -> None:
        self._chars = list("aaaaaaaaaa")

    def next_id(self) -> str:
        for i in range(len(self._chars) - 1, -1, -1):
            if self._chars[i] != "z":
                self._chars[i] = chr(ord(self._chars[i]) + 1)
                break
            self._chars[i] = "a"
        return "".join(self._chars)


def _read_file_bytes(audio_path: str) -> bytes:
    return Path(audio_path).read_bytes()


# ---------------------------------------------------------------------------
# 批量长语音转写（HTTP API）
# ---------------------------------------------------------------------------

class XunfeiSpeechService:
    """讯飞长语音转写服务（prepare / upload / merge / getProgress / getResult 五步）。"""

    BASE_URL = "https://raasr.xfyun.cn/api"
    SLICE_SIZE = 10 * 1024 * 1024

    def __init__(self, app_id: str, secret_key: str):
        self.app_id = app_id
        self.secret_key = secret_key

    def _params(self, ts: str, **extra) -> dict[str, str]:
        signa = generate_xunfei_signa(self.app_id, self.secret_key, ts)
        params = {"app_id": self.app_id, "signa": signa, "ts": ts}
        params.update(extra)
        return params

    @staticmethod
    def _check(resp_json: dict, action: str, request_params: dict | None = None) -> None:
        if resp_json.get("ok") != 0:
            detail = (
                resp_json.get("failed")
                or resp_json.get("err_no")
                or resp_json.get("desc")
                or resp_json.get("message")
                or "未知错误"
            )
            detail_str = str(detail)
            hint = ""
            if "appId" in detail_str or "应用信息" in detail_str:
                hint = (
                    "｜排查建议：① 确认 IFLYTEK_APP_ID 是控制台'我的应用'里的真实 APPID；"
                    "② 确认该应用已开通'长语音转写（语音转写）'服务；"
                    "③ 确认 IFLYTEK_ASR_SECRET_KEY 对应的是这个 APPID 的 ASR 密钥。"
                )
            elif "鉴权" in detail_str or "signa" in detail_str.lower() or "auth" in detail_str.lower():
                hint = "｜排查建议：检查 IFLYTEK_ASR_SECRET_KEY 是否与 APPID 匹配，以及系统时间是否准确（讯飞签名对时间敏感）。"
            elif "file_len" in detail_str.lower() or "duration" in detail_str.lower():
                hint = (
                    "｜排查建议：duration 字段值不合法（讯飞要求为毫秒，且需与 fileSize 匹配）。"
                    "请确认已安装 mutagen 依赖，或先用 ffmpeg 重编码音频为 16kHz/16bit 单声道 WAV 再上传。"
                )
            debug = ""
            if request_params:
                safe = {k: ("***" if "signa" in k or "secret" in k else v) for k, v in request_params.items()}
                debug = f"｜请求参数: {safe}｜返回: {resp_json}"
            raise RuntimeError(f"讯飞{action}失败：{detail}{hint}{debug}")

    def transcribe(self, audio_path: str | None) -> list[SegmentPayload]:
        if not audio_path or not Path(audio_path).exists():
            raise RuntimeError("未找到上传的音频文件，无法进行语音识别。")
        try:
            import requests as req
        except ImportError as error:
            raise RuntimeError("缺少 requests 依赖。请执行：pip install -r requirements.txt") from error

        from ..audio import get_audio_duration_ms, transcode_to_wav_16k_mono
        import math
        import os

        ts = str(int(time.time()))
        audio_path = transcode_to_wav_16k_mono(audio_path)
        file_size = os.path.getsize(audio_path)
        file_name = Path(audio_path).name
        if Path(audio_path).suffix.lower() == ".wav":
            duration_ms = (file_size - 44) * 1000 // 32000
        else:
            duration_ms = get_audio_duration_ms(audio_path)

        if duration_ms < 60_000:
            raise RuntimeError(
                f"音频时长仅 {duration_ms / 1000:.1f} 秒，讯飞长语音转写要求音频时长至少 1 分钟。"
                "请上传更长的会议录音（建议 5 分钟以上）。"
            )
        estimated_bitrate_kbps = (file_size * 8) / duration_ms
        if estimated_bitrate_kbps > 512:
            raise RuntimeError(
                f"音频比特率异常（{estimated_bitrate_kbps:.0f} kbps），"
                "讯飞长语音转写不接受。建议先用 ffmpeg 重编码为 16kHz/16bit 单声道 WAV 再上传。"
            )

        slice_num = math.ceil(file_size / self.SLICE_SIZE)
        prepare_data = self._params(ts, file_len=str(file_size), file_name=file_name, slice_num=str(slice_num))
        resp = req.post(f"{self.BASE_URL}/prepare", data=prepare_data, timeout=30)
        result = resp.json()
        self._check(result, "预处理", prepare_data)
        task_id = result["data"]

        generator = SliceIdGenerator()
        with open(audio_path, "rb") as handle:
            while True:
                chunk = handle.read(self.SLICE_SIZE)
                if not chunk:
                    break
                upload_data = self._params(ts, task_id=task_id, slice_id=generator.next_id())
                resp = req.post(
                    f"{self.BASE_URL}/upload",
                    data=upload_data,
                    files={"content": (file_name, chunk, "application/octet-stream")},
                    timeout=120,
                )
                self._check(resp.json(), "分片上传", upload_data)

        merge_data = self._params(ts, task_id=task_id, file_name=file_name)
        resp = req.post(f"{self.BASE_URL}/merge", data=merge_data, timeout=30)
        self._check(resp.json(), "文件合并", merge_data)

        for _ in range(120):
            time.sleep(5)
            progress_data = self._params(ts, task_id=task_id)
            resp = req.post(f"{self.BASE_URL}/getProgress", data=progress_data, timeout=30)
            result = resp.json()
            self._check(result, "查询进度", progress_data)
            raw = result.get("data", "")
            if isinstance(raw, str) and raw.startswith("{"):
                status = json.loads(raw).get("status", 0)
            else:
                status = int(raw) if raw else 0
            if status == 9:
                break
        else:
            raise RuntimeError("讯飞语音转写超时（10 分钟内未完成），请稍后重试或检查音频时长。")

        result_data = self._params(ts, task_id=task_id)
        resp = req.post(f"{self.BASE_URL}/getResult", data=result_data, timeout=60)
        result = resp.json()
        self._check(result, "获取结果", result_data)

        raw_segments = json.loads(result["data"])
        segments: list[SegmentPayload] = []
        for item in raw_segments:
            text = (item.get("onebest") or "").strip()
            if not text:
                continue
            segments.append(SegmentPayload(
                format_timestamp_ms(int(item.get("bg", 0))),
                format_timestamp_ms(int(item.get("ed", 0))),
                text,
                "正在生成片段摘要…",
            ))
        if not segments:
            raise RuntimeError("讯飞返回了空转写结果，请检查音频内容和服务状态。")
        return segments


# ---------------------------------------------------------------------------
# 实时流式转写（WebSocket RTASR）
# ---------------------------------------------------------------------------

class XunfeiRealtimeSpeechService:
    """讯飞实时语音转写服务（RTASR）：WebSocket 长连接 + 分帧推送 PCM。

    同一 APPID 同时只能保持一个连接，故以类级 ``_connection_lock`` 做互斥，
    避免多窗口抢占导致 10800 错误。

    **说话人分离接线**：构造时挂上 ``diarization``（``StreamDiarization``）后，
    推送线程把每帧音频留在时间轴上，拿到 final 结果时按 ``bg`` / ``ed`` 回溯
    取音判定说话人。未挂载时行为与从前完全一致（转写照常，说话人沿用上一段），
    因此断网、未开通角色分离等情况下链路都不会因此失败。
    """

    RTASR_URL = "wss://rtasr.xfyun.cn/v1/ws"

    _connection_lock = threading.Lock()

    def __init__(
        self,
        app_id: str,
        api_key: str,
        *,
        diarization: "StreamDiarization | None" = None,
        role_separation: bool = True,
    ):
        self.app_id = app_id
        self.api_key = api_key
        #: 流式说话人分离器（可选）；None 表示只转写不分离
        self.diarization = diarization
        #: 是否请求云端角色分离（``roleType=2``）。云端结果只作为**融合增强**，
        #: 本地声学聚类始终是主线，故即使服务端未开通该能力也不影响可用性。
        self.role_separation = role_separation

    def _build_ws_url(self) -> str:
        ts = str(int(time.time()))
        signa = generate_xunfei_signa(self.app_id, self.api_key, ts)
        params = {"appid": self.app_id, "ts": ts, "signa": signa}
        if self.role_separation:
            # roleType=2 开启角色分离，结果中会多出 rl 字段（角色编号，
            # 仅在角色切换时非 0）。不支持的账号会忽略该参数，不影响识别。
            params["roleType"] = "2"
        return f"{self.RTASR_URL}?{urlencode(params)}"

    @staticmethod
    def _extract_text(data_str: str) -> tuple[str, int, int, str]:
        """从 RTASR JSON 帧解析 ``(文本, 起始ms, 结束ms, 段类型)``。

        段类型：``0`` = final（已锁定），``1`` = partial（识别中）。
        """
        parsed = json.loads(data_str)
        st = parsed.get("cn", {}).get("st", {})
        bg = int(st.get("bg", 0))
        ed = int(st.get("ed", 0))
        seg_type = st.get("type", "1")
        words: list[str] = []
        for rt in st.get("rt", []):
            for ws_item in rt.get("ws", []):
                for cw in ws_item.get("cw", []):
                    w = cw.get("w", "")
                    if w:
                        words.append(w)
        return "".join(words), bg, ed, seg_type

    @staticmethod
    def _extract_role(data_str: str) -> int:
        """提取云端角色编号 ``rl``（**仅在角色切换时非 0**），无则返回 0。

        单独一个方法而不是塞进 ``_extract_text`` 的返回值：后者是四元组，
        已被多处调用与测试固定，扩展它会把「解析文本」和「解析角色」两件
        不相关的事绑死。
        """
        try:
            parsed = json.loads(data_str)
            st = parsed.get("cn", {}).get("st", {}) or {}
            return int(st.get("rl", 0) or 0)
        except (json.JSONDecodeError, TypeError, ValueError):
            return 0

    # -- 供设备来源（麦克风 / 系统内录）复用的队列消费协议 --

    def _run_websocket_session(
        self,
        sender,
        *,
        stop_event: threading.Event | None,
        idle_seconds: float = 120.0,
    ) -> Generator[list[SegmentPayload], None, None]:
        """驱动物理 WebSocket 会话：``sender(ws, stop_event)`` 负责推送音频。"""
        try:
            import websocket
        except ImportError:
            raise RuntimeError("缺少 websocket-client 依赖。请执行：pip install websocket-client")

        if not XunfeiRealtimeSpeechService._connection_lock.acquire(blocking=False):
            raise RuntimeError(
                "已有实时转写任务在运行。讯飞 RTASR 同一 APPID 同时只能保持一个连接，"
                "请等待当前任务完成，或关闭其他窗口。"
            )
        ws_app: websocket.WebSocketApp | None = None
        try:
            ws_url = self._build_ws_url()
            result_queue: queue.Queue = queue.Queue()
            handshake = threading.Event()

            def on_message(_ws, message: str) -> None:
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    return
                action = data.get("action")
                if action == "started" and data.get("code") == "0":
                    handshake.set()
                elif action == "result" and data.get("code") == "0":
                    result_queue.put(("result", data["data"]))
                elif action == "error":
                    result_queue.put(("error", f"{data.get('desc', '未知错误')}（code={data.get('code')}）"))

            def on_error(_ws, error: Exception) -> None:
                err_str = str(error)
                err_type = type(error).__name__
                is_close = (
                    "opcode=8" in err_str or "close" in err_str.lower()
                    or "rcode=1000" in err_str or "rcode=1001" in err_str
                    or "1000" in err_str or "ConnectionClosed" in err_type
                    or "websocket" in err_type.lower()
                )
                if is_close:
                    return
                result_queue.put(("error", err_str))

            def on_close(_ws, _status, _msg) -> None:
                result_queue.put(("done", None))

            def on_open(_ws) -> None:
                def _send() -> None:
                    try:
                        handshake.wait(timeout=10)
                        if not handshake.is_set():
                            result_queue.put(("error", "WebSocket 握手超时，请检查网络或凭据。"))
                            return
                        sender(_ws, stop_event)
                    except Exception as exc:
                        print(f"[RTASR _send] error: {exc}")

                threading.Thread(target=_send, daemon=True).start()

            ws_app = websocket.WebSocketApp(
                ws_url, on_open=on_open, on_message=on_message,
                on_error=on_error, on_close=on_close,
            )
            threading.Thread(target=ws_app.run_forever, daemon=True).start()

            yield from self._consume_results(result_queue, stop_event, ws_app, idle_seconds)
        finally:
            if ws_app is not None:
                try:
                    ws_app.close()
                except Exception:
                    pass
            XunfeiRealtimeSpeechService._connection_lock.release()

    def _consume_results(
        self,
        result_queue: "queue.Queue",
        stop_event: threading.Event | None,
        ws_app,
        idle_seconds: float,
    ) -> Generator[list[SegmentPayload], None, None]:
        """消费识别结果队列，维护 partial / final 双态并逐帧产出累计片段。"""
        segments: list[SegmentPayload] = []
        cur_text = ""
        cur_bg = 0
        last_partial_text = ""
        last_partial_bg = 0
        halted_by_user = False
        overall_deadline = time.time() + idle_seconds
        current_speaker = DEFAULT_SPEAKER  # 上一段判定出的说话人（回声/静音时沿用）

        def _relabel(merges) -> None:
            """把在线聚类事后发生的「合并」回写到已经产出的片段上。

            在线聚类有可能先判出 SPK-3、随后发现它其实与前文某人是同一人而将其
            并入 SPK-1。若不回写，同一份记录里就会出现「开头 SPK-3、后面 SPK-1」
            的同一个人两个编号，决策溯源时会以为是两位参会者。所有导出与界面
            展示都以这份 ``segments`` 为准，因此**必须**在这里回改。
            """
            prefix = self.diarization.diarizer.config.label_prefix
            for event in merges:
                old = self.diarization.resolve(f"{prefix}-{event.drop}")
                new = self.diarization.resolve(f"{prefix}-{event.keep}")
                if not old or old == new:
                    continue
                for payload in segments:
                    if payload.speaker == old:
                        payload.speaker = new

        def _label_for(payload: str, text: str, bg: int, ed: int) -> str:
            """判定本段说话人：优先声学分离，其次本段自报姓名，最后沿用上一段。

            **为什么不再用「全局姓名传播」**：原先只要某句出现「我是王坤」，
            后续所有语句都归到王坤——这在两人会议里勉强成立，一旦多人交替
            发言就会把别人的话全记到王坤名下，决策溯源随之失效。现在由声学
            分离给出「是不是同一个人」的**匿名编号**，姓名只在**该编号自己**
            的自我介绍里绑定一次（见 ``SpeakerNamer``），两者职责分离。
            """
            nonlocal current_speaker
            if self.diarization is None:
                # 未启用分离：退化为旧行为（按自我介绍传播姓名）
                name = infer_speaker(text) or current_speaker
                current_speaker = name
                return name

            result = self.diarization.speaker_for(
                bg, ed, text=text, cloud_role=self._extract_role(payload),
            )
            label = result.label or ""
            if result.merges:
                _relabel(result.merges)
            if label:
                name = infer_speaker(text)
                if name:
                    # 本段自报姓名 ⇒ 绑定到本段的匿名编号（只影响这一个编号）
                    self.diarization.diarizer.rename(label, name)
                current_speaker = self.diarization.resolve(label)
            return current_speaker

        while True:
            if stop_event is not None and stop_event.is_set():
                halted_by_user = True
                try:
                    ws_app.close()
                except Exception:
                    pass
                while not result_queue.empty():
                    try:
                        result_queue.get_nowait()
                    except queue.Empty:
                        break
                break
            try:
                msg_type, payload = result_queue.get(timeout=0.5)
            except queue.Empty:
                if time.time() > overall_deadline:
                    raise RuntimeError("实时转写超时（长时间无数据返回），请检查网络连接或音频内容。")
                continue

            if msg_type == "error":
                raise RuntimeError(f"讯飞实时转写失败：{payload}")
            if msg_type == "done":
                break
            if msg_type != "result":
                continue

            # 收到数据就续期，否则超过 idle_seconds 后**第一个 0.5s 空档就会被误判超时**
            # （长会议里说话间隙很常见，实测 5 分钟音频必然触发）。
            overall_deadline = time.time() + idle_seconds

            try:
                text, bg, ed, seg_type = self._extract_text(payload)
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

            if seg_type == "0":
                # final：锁定段落，送入后续抽取
                if has_meaningful_text(text):
                    speaker = _label_for(payload, text, bg, ed)
                    segments.append(SegmentPayload(
                        format_timestamp_ms(bg),
                        format_timestamp_ms(ed) if ed else "",
                        text,
                        "正在生成片段摘要…",
                        speaker,
                    ))
                cur_text = ""
                last_partial_text = ""
            else:
                # partial：识别中，仅用于界面预览，不进入抽取
                cur_text = text
                cur_bg = bg
                if has_meaningful_text(text):
                    last_partial_text = text
                    last_partial_bg = bg

            display = segments[:]
            if has_meaningful_text(cur_text):
                display.append(SegmentPayload(
                    format_timestamp_ms(cur_bg), "",
                    cur_text + " ▍", "正在识别…", current_speaker,
                ))
                yield display
            else:
                yield display

        # 收尾：把最后一段未锁定的 partial 补进结果
        final_text = cur_text if has_meaningful_text(cur_text) else last_partial_text
        final_bg = cur_bg if has_meaningful_text(cur_text) else last_partial_bg
        if has_meaningful_text(final_text):
            segments.append(SegmentPayload(
                format_timestamp_ms(final_bg), "", final_text, "正在生成片段摘要…",
                current_speaker,
            ))
        if segments:
            yield segments[:]

    # -- 三种来源 --

    def transcribe_stream(self, audio_path: str) -> Generator[list[SegmentPayload], None, None]:
        """文件来源：整段读入 PCM 后按帧推送。"""
        if not audio_path or not Path(audio_path).exists():
            raise RuntimeError("未找到音频文件，无法进行实时语音转写。")
        try:
            import websocket
        except ImportError:
            raise RuntimeError("缺少 websocket-client 依赖。请执行：pip install websocket-client")

        pcm_data = read_pcm_from_file(audio_path)

        def _sender(ws, stop_event):
            for i in range(0, len(pcm_data), FRAME_SIZE):
                chunk = pcm_data[i:i + FRAME_SIZE]
                if len(chunk) < FRAME_SIZE:
                    chunk += b"\x00" * (FRAME_SIZE - len(chunk))
                ws.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
                if self.diarization is not None:
                    # 留在时间轴上：识别结果是稍后才回来的，没有历史音频就无从判定说话人
                    self.diarization.feed(chunk)
                time.sleep(FRAME_INTERVAL)
            ws.send(json.dumps({"end": True}))

        yield from self._run_websocket_session(_sender, stop_event=None)

    def transcribe_stream_from_queue(
        self,
        audio_queue: "queue.Queue",
        stop_event: threading.Event | None = None,
    ) -> Generator[list[SegmentPayload], None, None]:
        """设备来源：从采集队列边取边推，支持用户随时停止。"""
        try:
            import websocket
        except ImportError:
            raise RuntimeError("缺少 websocket-client 依赖。请执行：pip install websocket-client")

        def _sender(ws, stop_ev):
            if stop_ev is not None and stop_ev.is_set():
                return
            buffer = b""
            empty_loops = 0
            while True:
                if stop_ev is not None and stop_ev.is_set():
                    break
                try:
                    chunk = audio_queue.get(timeout=0.2)
                except queue.Empty:
                    empty_loops += 1
                    if empty_loops > 10 and not buffer:
                        break
                    continue
                if chunk is None:
                    break
                if stop_ev is not None and stop_ev.is_set():
                    break
                empty_loops = 0
                buffer += chunk
                while len(buffer) >= FRAME_SIZE:
                    try:
                        ws.send(buffer[:FRAME_SIZE], opcode=websocket.ABNF.OPCODE_BINARY)
                    except Exception:
                        break
                    if self.diarization is not None:
                        self.diarization.feed(buffer[:FRAME_SIZE])
                    buffer = buffer[FRAME_SIZE:]
                    time.sleep(FRAME_INTERVAL)
            # 正常结束：补齐末帧并发送 end 标记
            if stop_ev is None or not stop_ev.is_set():
                try:
                    if buffer:
                        if len(buffer) < FRAME_SIZE:
                            buffer += b"\x00" * (FRAME_SIZE - len(buffer))
                        ws.send(buffer[:FRAME_SIZE], opcode=websocket.ABNF.OPCODE_BINARY)
                    ws.send(json.dumps({"end": True}))
                except Exception:
                    pass
                time.sleep(0.1)
            try:
                ws.close()
            except Exception:
                pass

        yield from self._run_websocket_session(_sender, stop_event=stop_event)
