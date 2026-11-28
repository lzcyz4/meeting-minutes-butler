"""流式处理层 — 决策项结构化抽取的大模型服务（讯飞星火 4.0Ultra）。

对应开题报告「决策项结构化抽取」：

* 以**结构化 Prompt** 约束模型按固定 JSON Schema 输出摘要 / 决策 / 待办；
* 以 ``temperature=0.2`` + ``response_format=json_object`` 降低发散；
* 显式要求「未明确的负责人或日期不得猜测」，抑制幻觉；
* 对超长会议做**滑窗分块**，避免单次请求上下文溢出；
* 输出统一交给 ``json_parser`` 做三级降级解析。

讯飞星火使用 OpenAI 兼容的 chat/completions 端点，因此更换为本地
Ollama / vLLM（同协议）时只需改 ``SPARK_URL`` 与密钥。
"""
from __future__ import annotations

import json
import os

from ..domain import DecisionPayload, SegmentPayload
from .extraction import parse_deadline, summarize_fallback
from .json_parser import parse_llm_content

SYSTEM_PROMPT = "你是企业会议纪要助手，必须以 JSON 格式输出。"

PROMPT_TEMPLATE = """请根据以下中文会议转写，生成严格 JSON 对象，禁止编造。

JSON 格式：
{{
  "summary": "不超过180字的高管会议摘要",
  "segment_summaries": ["按原句顺序对应的简短摘要"],
  "decisions": [
    {{
      "content": "明确决策结论",
      "source_text": "支持该决策的原文",
      "task": "可执行待办",
      "owner": "负责人；没有则填未指定",
      "deadline": "YYYY-MM-DD；没有明确日期则填空字符串"
    }}
  ]
}}

规则：
1. 只提取转写中明确表达的决策、共识和待办事项；未明确的负责人或日期不得猜测。
2. 若没有决策，decisions 返回空数组。
3. 每条转写已标注发言人（如「王坤：」）。指派任务时，若原文说「由X负责」「请X牵头」，
   则 owner 为 X；若说话人明确表示自己承担（如「我来负责」「我这边跟进」），
   owner 取该发言人姓名。无法确定时填「未指定」。

会议转写：
{transcript}"""

# 单次请求容纳的最大片段数（超出则滑窗分块）
WINDOW_SIZE = 60

# 模型候选顺序：若首选模型未授权（11200 AppIdNoAuthError），自动依次回退。
# 星火 OpenAI 兼容端点不同套餐的授权模型不同，`lite` 为最常见的免费/基础模型。
MODEL_CANDIDATES = ["4.0Ultra", "max-32k", "generalv3.5", "lite"]


class XunfeiIntelligenceService:
    """讯飞星火大模型服务：会议摘要 + 决策要素抽取。

    兼容性设计：不同星的套餐授权的模型名不同，默认模型若返回
    ``11200 AppIdNoAuthError``，本服务会自动回退到候选列表中的下一个可用模型，
    并在进程内缓存命中的模型，避免每次请求都重试失败模型。
    """

    SPARK_URL = "https://spark-api-open.xf-yun.com/v1/chat/completions"

    # 进程内缓存已确认可用的模型（跨实例共享），避免重复探测
    _resolved_model: str | None = None

    def __init__(self, api_password: str):
        self.api_password = api_password

    # -- 模型选择 --

    @classmethod
    def _model_candidates(cls) -> list[str]:
        configured = os.getenv("LLM_PROVIDER", "").strip()
        order: list[str] = []
        if cls._resolved_model:
            order.append(cls._resolved_model)
        if configured and configured not in order:
            order.append(configured)
        for model in MODEL_CANDIDATES:
            if model not in order:
                order.append(model)
        return order

    @staticmethod
    def _extract_error(result: dict) -> tuple[str, str]:
        """从星火返回体中提取 ``(错误码, 错误信息)``，兼容两种错误结构。"""
        err = result.get("error")
        if isinstance(err, dict):
            return str(err.get("code", "")), str(err.get("message", "") or "")
        code = result.get("code")
        if code not in (0, None):
            msg = result.get("message") or result.get("desc") or ""
            return str(code), str(msg)
        return "", ""

    @staticmethod
    def _model_error_hint(message: str) -> str:
        if "AppIdNoAuthError" in message or "11200" in message:
            return (
                "（该 APIPassword 对应的应用未开通此模型；已自动尝试其他可用模型，"
                "若仍失败请在讯飞控制台为应用开通对应星火模型，或在 .env 设置 LLM_PROVIDER=lite）"
            )
        return ""

    # -- 单窗口请求 --

    def _post(self, req, model: str, transcript: str) -> dict:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": PROMPT_TEMPLATE.format(transcript=transcript)},
            ],
            "stream": False,
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
        }
        headers = {
            "Authorization": f"Bearer {self.api_password}",
            "Content-Type": "application/json",
        }
        response = req.post(self.SPARK_URL, json=payload, headers=headers, timeout=120)
        try:
            return response.json()
        except ValueError as error:
            raise RuntimeError(f"星火返回非 JSON（HTTP {response.status_code}）：{response.text[:200]}") from error

    def _request(self, segments: list[SegmentPayload]) -> dict:
        try:
            import requests as req
        except ImportError as error:
            raise RuntimeError("缺少 requests 依赖。请执行：pip install -r requirements.txt") from error

        transcript = self._render(segments)
        last_error = ""
        for model in self._model_candidates():
            result = self._post(req, model, transcript)
            if "choices" in result:
                XunfeiIntelligenceService._resolved_model = model
                try:
                    content = result["choices"][0]["message"]["content"]
                    return parse_llm_content(content)
                except (KeyError, IndexError, TypeError, ValueError, SyntaxError, json.JSONDecodeError) as error:
                    detail = result.get("choices", [{}])[0].get("message", {}).get("content", repr(result))
                    raise RuntimeError(f"星火未返回可解析的 JSON 纪要结果。原始返回: {detail}") from error

            code, message = self._extract_error(result)
            last_error = f"模型 {model} 调用失败：{message or code or '未知错误'}{self._model_error_hint(message)}"
            # 仅在「模型未授权」时继续回退；其余错误（如限额、网络）直接中止
            if "AppIdNoAuthError" not in message and "11200" not in message:
                break

        raise RuntimeError(last_error or "星火大模型请求失败（无可用模型）。")

    # -- 对外契约 --

    def analyze(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload]]:
        """分析已锁定片段，返回 ``(摘要, 决策列表)``。超长会议按窗口分块汇总。"""
        if not segments:
            return "未生成摘要（转写内容为空）。", []

        if len(segments) <= WINDOW_SIZE:
            data = self._request(segments)
            self._apply_segment_summaries(segments, data.get("segment_summaries", []))
            decisions = self._build_decisions(data.get("decisions", []), segments)
            return self._finalize_summary(data.get("summary"), segments), decisions

        # 滑窗分块：逐块抽取后合并，摘要拼接
        decisions: list[DecisionPayload] = []
        summary_parts: list[str] = []
        for start in range(0, len(segments), WINDOW_SIZE):
            window = segments[start:start + WINDOW_SIZE]
            data = self._request(window)
            self._apply_segment_summaries(window, data.get("segment_summaries", []))
            decisions.extend(self._build_decisions(data.get("decisions", []), window))
            part = str(data.get("summary", "") or "").strip()
            if part:
                summary_parts.append(part)
        summary = " ".join(summary_parts)[:400] or summarize_fallback(
            "\n".join(s.text for s in segments)
        )
        return summary, self._dedupe(decisions)

    # -- 内部工具 --

    @staticmethod
    def _render(segments: list[SegmentPayload]) -> str:
        """把片段渲染为带发言人的转写文本，便于模型做任务归属。"""
        from ..config import DEFAULT_SPEAKER
        lines = []
        for s in segments:
            if s.speaker and s.speaker != DEFAULT_SPEAKER:
                lines.append(f"{s.speaker}：{s.text}")
            else:
                lines.append(s.text)
        return "\n".join(lines)

    @staticmethod
    def _apply_segment_summaries(segments: list[SegmentPayload], summaries: list) -> None:
        """把模型返回的片段摘要原位写回（SegmentPayload 不可变，整体替换）。"""
        for index, segment in enumerate(segments):
            text = summaries[index] if index < len(summaries) else ""
            if isinstance(text, str) and text.strip():
                segments[index] = SegmentPayload(
                    segment.start_time, segment.end_time, segment.text,
                    text.strip(), segment.speaker,
                )
            else:
                segments[index] = SegmentPayload(
                    segment.start_time, segment.end_time, segment.text,
                    segment.summary or "会议转写片段。", segment.speaker,
                )

    @staticmethod
    def _build_decisions(raw_decisions: list, segments: list[SegmentPayload]) -> list[DecisionPayload]:
        """把模型原始决策项转换为 ``DecisionPayload``，并回填来源片段信息。"""
        text_index = {s.text.strip(): s for s in segments}
        decisions: list[DecisionPayload] = []
        for item in raw_decisions:
            if not isinstance(item, dict) or not item.get("content"):
                continue
            source_text = str(item.get("source_text", "未提供原文依据")).strip() or "未提供原文依据"
            matched = _match_source(source_text, segments)
            speaker = matched.speaker if matched else "SPK-0"
            start_time = matched.start_time if matched else ""

            content = str(item.get("content", "")).strip()
            task = str(item.get("task", item.get("content", ""))).strip()
            owner = str(item.get("owner", "")).strip()
            # 负责人兜底：模型未给出时，先用规则从原文抽取；仍无则，
            # 若为「我来承担」类自述，归到发言人名下（避免负责人空白）。
            if not owner or owner in ("未指定", "无", "None"):
                owner = _infer_owner(task or content, source_text, speaker)

            decisions.append(DecisionPayload(
                content=content,
                source_text=source_text,
                task=task,
                owner=owner,
                deadline=parse_deadline(item.get("deadline")),
                extractor="llm",
                confidence=0.85,
                speaker=speaker,
                source_start_time=start_time,
            ))
        return decisions

    @staticmethod
    def _finalize_summary(summary, segments: list[SegmentPayload]) -> str:
        summary = str(summary or "").strip()
        if summary:
            return summary
        return summarize_fallback("\n".join(s.text for s in segments))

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


def _match_source(source_text: str, segments: list[SegmentPayload]):
    """把决策原文依据匹配回某个转写片段（用于结论溯源）。"""
    probe = (source_text or "").strip()
    if not probe:
        return None
    for seg in segments:
        if probe in seg.text or seg.text.strip() in probe:
            return seg
    # 退化：按前 12 字模糊匹配
    head = probe[:12]
    if head:
        for seg in segments:
            if head in seg.text:
                return seg


# 自述承担信号：出现则表示发言人本人承接任务
_SELF_ASSUME_MARKERS = ("我来", "我负责", "我这边", "我会", "我去", "由我", "我牵头", "我承担")


def _infer_owner(task: str, source_text: str, speaker: str) -> str:
    """模型未给出负责人时的兜底推断。

    1. 先用规则抽取器从任务/原文中抽取明确负责人（「由X负责」）；
    2. 若为「我来负责」类自述，且已知发言人姓名，则归到发言人；
    3. 都不满足则返回「未指定」（不猜测，符合开题报告要求）。
    """
    from ..config import DEFAULT_SPEAKER
    from .rule_extractor import extract_owner

    for text in (task, source_text):
        found = extract_owner(text or "")
        if found and found != "未指定":
            return found

    joined = f"{task} {source_text}"
    if speaker and speaker != DEFAULT_SPEAKER:
        if any(marker in joined for marker in _SELF_ASSUME_MARKERS):
            return speaker
    return "未指定"
    return None
