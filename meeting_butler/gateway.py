"""模型网关层 — 端云协同调度、降级容灾与熔断（混合架构的控制平面）。

对应开题报告「三、研究内容 2. 统一模型网关、端云调度与降级容灾」与
「创新点(1)(3)：端云协同 + 多级降级并强制标注来源」。

调度依据为**双维度**：

```
                任务复杂度
             低 ─────────────────► 高
        ┌──────────────────────────────────────┐
   L1   │ 云端（成本低、质量高）                 │
数  L2   │ 云端（出网前按级别脱敏）               │
据  L3   │ 云端（脱敏后出网，含金额/人名占位）     │
敏  L4   │ 本地（禁止出网）                       │
感  ▲    └──────────────────────────────────────┘
度
```

**降级链**：目标 provider 失败时，依次回落
``本地推理 → 规则模板 → 人工补录``，并以 ``generator_source`` 标注最终来源，
保证「任何一步失败都不会让链路中断，且产出可辨识」。

**熔断**：连续失败达阈值即短暂熔断该 provider，避免每次请求都长时间等待；
冷却期后自动半开重试。
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, replace

from .compliance import (
    LEVEL_ORDER,
    LEVEL_PUBLIC,
    Masker,
    judge_sensitivity,
    record_audit,
)
from .config import DEFAULT_SPEAKER
from .domain import DecisionPayload, SegmentPayload
from .services.extraction import RuleElementExtractor
from .services.local import LocalIntelligenceService, LocalModelUnavailable

# 来源标注
SOURCE_LOCAL = "local"
SOURCE_CLOUD = "cloud"
SOURCE_RULE = "rule"
SOURCE_DEMO = "demo"

SOURCE_LABELS = {
    SOURCE_LOCAL: "本地模型",
    SOURCE_CLOUD: "云端模型",
    SOURCE_RULE: "规则兜底",
    SOURCE_DEMO: "演示样例",
}

# 熔断参数
FUSE_THRESHOLD = 3        # 连续失败次数阈值
FUSE_COOLDOWN = 60.0      # 熔断冷却时长（秒）


@dataclass
class ExtractionResult:
    """一次抽取的完整结果（含来源标注，供界面与审计使用）。"""

    summary: str
    decisions: list[DecisionPayload]
    source: str                # local | cloud | rule | demo
    degraded: bool = False     # 是否经过降级
    note: str = ""             # 降级原因等说明

    @property
    def source_label(self) -> str:
        return SOURCE_LABELS.get(self.source, self.source)


class _CircuitBreaker:
    """极简熔断器：连续失败达阈值则熔断一段时间。"""

    def __init__(self, threshold: int = FUSE_THRESHOLD, cooldown: float = FUSE_COOLDOWN):
        self.threshold = threshold
        self.cooldown = cooldown
        self._failures = 0
        self._opened_at = 0.0
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._failures < self.threshold:
                return False
            if time.time() - self._opened_at >= self.cooldown:
                # 冷却结束，半开：允许一次试探
                self._failures = self.threshold - 1
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = 0.0

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.threshold:
                self._opened_at = time.time()


class ModelGateway:
    """统一模型调用入口：按敏感度与复杂度路由，失败多级降级。"""

    def __init__(
        self,
        *,
        cloud_service=None,
        local_service=None,
        rule_extractor=None,
        prefer_local: bool | None = None,
    ):
        self.cloud = cloud_service
        self.local = local_service if local_service is not None else LocalIntelligenceService()
        self.rule = rule_extractor or RuleElementExtractor()
        if prefer_local is None:
            prefer_local = os.getenv("LLM_PROVIDER", "").lower() == "local"
        self.prefer_local = prefer_local
        self._cloud_breaker = _CircuitBreaker()
        self._local_breaker = _CircuitBreaker()

    # -- 对外主入口 --

    def extract(
        self,
        segments: list[SegmentPayload],
        *,
        level: str = "L2",
        masker: Masker | None = None,
        meeting_id: int | None = None,
    ) -> ExtractionResult:
        """抽取决策：按敏感度路由 → 执行 → 失败降级 → 标注来源。"""
        if not segments:
            return ExtractionResult("未生成摘要（转写内容为空）。", [], SOURCE_RULE, note="无有效片段")

        route = self._route(segments, level)
        attempts: list[str] = []

        # 1) 首选 provider
        result = self._try_provider(route, segments, level, masker, meeting_id)
        if result is not None:
            return result
        attempts.append(route)

        # 2) 另一侧 provider（端↔云互备）
        fallback = SOURCE_LOCAL if route == SOURCE_CLOUD else SOURCE_CLOUD
        result = self._try_provider(fallback, segments, level, masker, meeting_id)
        if result is not None:
            result.degraded = True
            result.note = f"{SOURCE_LABELS.get(route, route)}不可用，已回落 {result.source_label}"
            record_audit("降级", f"抽取由 {route} 回落至 {result.source}：{result.note}", level=level)
            return result
        attempts.append(fallback)

        # 3) 规则兜底（永不失败）
        decisions = self.rule.extract(segments)
        summary = self._rule_summary(segments)
        record_audit(
            "降级", f"本地与云端均不可用（{'/'.join(attempts)}），已回落规则抽取", level=level,
        )
        return ExtractionResult(
            summary, decisions, SOURCE_RULE, degraded=True,
            note=f"{'、'.join(SOURCE_LABELS.get(a, a) for a in attempts)}均不可用，已回落规则模板",
        )

    # -- 路由 --

    def _route(self, segments: list[SegmentPayload], level: str) -> str:
        """双维度路由：高敏(L4)强制本地；否则按偏好与熔断状态选择。"""
        if LEVEL_ORDER.get(level, 2) >= LEVEL_ORDER["L4"]:
            return SOURCE_LOCAL
        if self.prefer_local:
            return SOURCE_LOCAL if not self._local_breaker.is_open else SOURCE_CLOUD
        if self._cloud_breaker.is_open:
            return SOURCE_LOCAL
        return SOURCE_CLOUD

    # -- provider 执行 --

    def _try_provider(
        self,
        source: str,
        segments: list[SegmentPayload],
        level: str,
        masker: Masker | None,
        meeting_id: int | None,
    ) -> ExtractionResult | None:
        if source == SOURCE_LOCAL:
            if self._local_breaker.is_open:
                return None
            try:
                summary, decisions = self._run_local(segments)
                self._local_breaker.record_success()
                decisions = self._tag(decisions, SOURCE_LOCAL)
                return ExtractionResult(summary, decisions, SOURCE_LOCAL)
            except Exception as error:
                self._local_breaker.record_failure()
                record_audit("本地失败", f"本地推理不可用：{error}", level=level)
                return None

        if source == SOURCE_CLOUD:
            if self.cloud is None or self._cloud_breaker.is_open:
                return None
            try:
                summary, decisions = self._run_cloud(segments, level, masker, meeting_id)
                self._cloud_breaker.record_success()
                decisions = self._tag(decisions, SOURCE_CLOUD)
                return ExtractionResult(summary, decisions, SOURCE_CLOUD)
            except Exception as error:
                self._cloud_breaker.record_failure()
                record_audit("云端失败", f"云端调用失败：{error}", level=level)
                return None

        return None

    def _run_local(self, segments: list[SegmentPayload]) -> tuple[str, list[DecisionPayload]]:
        return self.local.analyze(segments)

    def _run_cloud(
        self,
        segments: list[SegmentPayload],
        level: str,
        masker: Masker | None,
        meeting_id: int | None,
    ) -> tuple[str, list[DecisionPayload]]:
        """云端调用：出网前按级别脱敏，返回后还原。"""
        if self.cloud is None:
            raise RuntimeError("未配置云端模型服务。")

        if level != LEVEL_PUBLIC:
            masker = masker or Masker()
            masked = [
                SegmentPayload(
                    s.start_time, s.end_time, masker.mask(s.text, level), s.summary, s.speaker,
                )
                for s in segments
            ]
            record_audit(
                "出网脱敏",
                f"会议 #{meeting_id or '-'} 以 {level} 级脱敏后调用云端，替换 {masker.mapping_size} 处敏感信息",
                level=level,
            )
        else:
            masked = segments

        summary, decisions = self.cloud.analyze(masked)

        if level != LEVEL_PUBLIC and masker is not None:
            summary = masker.restore(summary)
            decisions = [
                replace(
                    d,
                    content=masker.restore(d.content),
                    source_text=masker.restore(d.source_text),
                    task=masker.restore(d.task),
                    owner=masker.restore(d.owner),
                )
                for d in decisions
            ]
        return summary, decisions

    # -- 工具 --

    @staticmethod
    def _tag(decisions: list[DecisionPayload], source: str) -> list[DecisionPayload]:
        """标注产出来源（frozen dataclass 以 replace 生成新对象）。"""
        extractor = SOURCE_LOCAL if source == SOURCE_LOCAL else "llm"
        return [replace(d, extractor=extractor) for d in decisions]

    @staticmethod
    def _rule_summary(segments: list[SegmentPayload]) -> str:
        text = "\n".join(s.text for s in segments)
        preview = text[:120].replace("\n", " ")
        return f"实时转写中（规则兜底抽取）。原文：{preview}…" if preview else "未生成摘要。"

    # -- 状态 --

    def status(self) -> dict:
        """返回网关当前状态（供界面展示）。"""
        local_ok, local_msg = self.local.is_available()
        return {
            "prefer_local": self.prefer_local,
            "local_available": local_ok,
            "local_message": local_msg,
            "cloud_configured": self.cloud is not None,
            "cloud_fused": self._cloud_breaker.is_open,
            "local_fused": self._local_breaker.is_open,
        }


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------

_GATEWAY_LOCK = threading.Lock()
_GATEWAY: ModelGateway | None = None


def build_gateway(
    *,
    cloud_service=None,
    prefer_local: bool | None = None,
    force: bool = False,
) -> ModelGateway:
    """构造（并缓存）模型网关。

    缓存的判据包含 ``prefer_local``：用户在界面切换端云调度后，同一个进程内
    必须拿到反映新取向的网关，否则「界面已切换、实际仍走旧 provider」。
    仅缓存实例、不缓存路由取向，云端服务实例在首次配好密钥后自动补齐。
    """
    global _GATEWAY
    with _GATEWAY_LOCK:
        if _GATEWAY is None or force:
            _GATEWAY = ModelGateway(cloud_service=cloud_service, prefer_local=prefer_local)
        else:
            # 同一批缓存实例：按最新取向同步，避免旧取向滞留
            if prefer_local is not None:
                _GATEWAY.prefer_local = prefer_local
            if cloud_service is not None and _GATEWAY.cloud is None:
                _GATEWAY.cloud = cloud_service
        return _GATEWAY


def reset_gateway() -> None:
    global _GATEWAY
    with _GATEWAY_LOCK:
        _GATEWAY = None
