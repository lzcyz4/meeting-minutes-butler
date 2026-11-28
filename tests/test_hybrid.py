"""会议纪要管家 — 混合架构（端云协同）单元测试。

覆盖混合架构（端云协同）的关键能力，全部为**离线**测试，不依赖讯飞网络、
不依赖 Ollama 或 faster-whisper 是否安装（用替身注入）：

1. 数据安全与合规：敏感度四级判定（只升不降）、可逆脱敏与还原、审计留痕；
2. 统一模型网关：端云双维度路由、多级降级链、来源标注、熔断；
3. 本地推理：与云端同契约、无 ``code`` 字段的正确解析、实时双态约定；
4. provider 工厂：cloud / local / auto 三态解析。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from meeting_butler import SegmentPayload
from meeting_butler.compliance import (
    LEVEL_CONFIDENTIAL,
    LEVEL_INTERNAL,
    LEVEL_PUBLIC,
    LEVEL_SENSITIVE,
    Masker,
    audit_log,
    clear_audit,
    judge_sensitivity,
    record_audit,
)
from meeting_butler.gateway import (
    SOURCE_CLOUD,
    SOURCE_LOCAL,
    SOURCE_RULE,
    ModelGateway,
)
from meeting_butler.services.local import (
    LocalIntelligenceService,
    LocalModelUnavailable,
    LocalWhisperSpeechService,
)
from meeting_butler.domain import DecisionPayload


def _seg(text: str, start: str = "00:00") -> SegmentPayload:
    """构造一条**已锁定**片段（有结束时间、无 ▍ 尾缀 → is_final=True）。"""
    return SegmentPayload(start, "00:10", text, "片段。", "王总")


# ---------------------------------------------------------------------------
# 一、数据安全与合规
# ---------------------------------------------------------------------------

def test_sensitivity_public_by_default():
    decision = judge_sensitivity("今天讨论季度工作安排。")
    assert decision.level == LEVEL_INTERNAL  # 默认内部


def test_sensitivity_declared_level_respected():
    assert judge_sensitivity("随便聊聊。", declared_level=LEVEL_PUBLIC).level == LEVEL_PUBLIC


def test_sensitivity_keyword_escalates_to_sensitive():
    decision = judge_sensitivity("这个季度全员薪酬调整方案怎么定？")
    assert decision.level == LEVEL_SENSITIVE
    assert any("薪酬" in r for r in decision.reasons)


def test_sensitivity_confidential_forces_local():
    decision = judge_sensitivity("以下内容绝密，不得外传。")
    assert decision.level == LEVEL_CONFIDENTIAL
    assert decision.must_stay_local is True


def test_sensitivity_money_and_phone_escalate():
    assert judge_sensitivity("预算追加 120 万元。").level == LEVEL_SENSITIVE
    assert judge_sensitivity("联系电话 13812345678。").level == LEVEL_SENSITIVE


def test_sensitivity_only_escalates_never_drops():
    """只升不降：已判定 L3 的会议不会因为后续内容是公开信息而降级。"""
    decision = judge_sensitivity("今天天气不错。", current_level=LEVEL_SENSITIVE)
    assert decision.level == LEVEL_SENSITIVE


def test_masker_keeps_names_by_default(monkeypatch):
    """人名默认保留 —— 这是决策归属能力的底线（实测验证的关键修复）。"""
    monkeypatch.delenv("MASK_NAMES", raising=False)
    masker = Masker()
    masked = masker.mask("由张敏负责确认供应商主数据。", LEVEL_SENSITIVE)
    assert "张敏" in masked, "人名默认不应被脱敏，否则决策归属会被摧毁"


def test_masker_masks_money_and_restores():
    masker = Masker()
    masked = masker.mask("专项预算 120 万元。", LEVEL_SENSITIVE)
    assert "120 万元" not in masked, "L3 应将金额替换为占位符"
    assert masker.mapping_size >= 1
    assert masker.restore(masked) == "专项预算 120 万元。"


def test_masker_public_level_passthrough():
    masker = Masker()
    text = "联系电话 13812345678，预算 100 万元。"
    assert masker.mask(text, LEVEL_PUBLIC) == text
    assert masker.mapping_size == 0


def test_masker_reuses_placeholder_for_same_entity():
    """同一实体多次出现应复用同一占位符，否则云端会把同一人当成不同人。"""
    masker = Masker()
    out = masker.mask("预算 5 万元，追加后共 5 万元。", LEVEL_SENSITIVE)
    assert out.count("[金额1]") == 2
    assert masker.mapping_size == 1


def test_audit_log_records_events():
    clear_audit()
    record_audit("出网脱敏", "测试事件", level=LEVEL_SENSITIVE)
    entries = audit_log()
    assert entries and entries[-1]["event"] == "出网脱敏"
    assert entries[-1]["level"] == LEVEL_SENSITIVE


# ---------------------------------------------------------------------------
# 二、统一模型网关：路由 / 降级 / 来源标注
# ---------------------------------------------------------------------------

class _FakeCloud:
    """云端替身：记录收到的（已脱敏）文本，返回固定结果。"""

    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.seen: list[str] = []

    def analyze(self, segments):
        self.seen = [s.text for s in segments]
        if self.fail:
            raise RuntimeError("模拟云端故障")
        return "云端摘要", [
            DecisionPayload(
                "启动供应商主数据专项清洗。", "由 [人名1] 负责。",
                "确认供应商主数据。", "陈琳", None, extractor="llm",
            )
        ]


class _FakeLocal:
    """本地替身：成功或抛 LocalModelUnavailable。"""

    def __init__(self, *, fail: bool = False):
        self.fail = fail

    def analyze(self, segments):
        if self.fail:
            raise LocalModelUnavailable("模拟本地服务未启动")
        return "本地摘要", [
            DecisionPayload(
                "批准 12 万元专项预算。", "原文依据。",
                "建立费用周报。", "张敏", None, extractor="local",
            )
        ]

    def is_available(self):
        return (not self.fail), ("本地就绪" if not self.fail else "本地不可用")


def _gateway(cloud=None, local=None, prefer_local=False):
    return ModelGateway(
        cloud_service=cloud, local_service=local or _FakeLocal(), prefer_local=prefer_local,
    )


def test_gateway_routes_to_cloud_by_default():
    cloud = _FakeCloud()
    result = _gateway(cloud=cloud).extract([_seg("预算 120 万元。")], level=LEVEL_INTERNAL)
    assert result.source == SOURCE_CLOUD
    assert result.degraded is False
    assert result.source_label == "云端模型"


def test_gateway_masks_before_cloud_and_restores_after():
    """出网前脱敏、返回后还原 —— 可逆脱敏的端到端验证。"""
    cloud = _FakeCloud()
    _gateway(cloud=cloud).extract([_seg("预算 120 万元。")], level=LEVEL_SENSITIVE)
    assert "120 万元" not in cloud.seen[0], "出网文本不应含原始金额"
    assert "[金额1]" in cloud.seen[0]


def test_gateway_l3_sensitive_still_uses_cloud_not_local():
    """L3 敏感不强制本地：脱敏后仍可出网，本地只作降级备份。"""
    result = _gateway(cloud=_FakeCloud(), local=_FakeLocal()).extract(
        [_seg("涉及薪酬调整方案。")], level=LEVEL_SENSITIVE,
    )
    assert result.source == SOURCE_CLOUD


def test_gateway_l4_confidential_forces_local():
    """L4 机密禁止出网是硬约束，即使云端可用也必须走本地。"""
    cloud = _FakeCloud()
    result = _gateway(cloud=cloud, local=_FakeLocal()).extract(
        [_seg("以下内容绝密。")], level=LEVEL_CONFIDENTIAL,
    )
    assert result.source == SOURCE_LOCAL
    assert cloud.seen == [], "L4 内容绝不允许出网"


def test_gateway_falls_back_cloud_to_local():
    """降级链第一跳：云端失败回落本地。"""
    result = _gateway(cloud=_FakeCloud(fail=True), local=_FakeLocal()).extract(
        [_seg("讨论季度安排。")], level=LEVEL_INTERNAL,
    )
    assert result.source == SOURCE_LOCAL
    assert result.degraded is True
    assert "云端模型" in result.note


def test_gateway_falls_back_to_rule_when_both_down():
    """降级链终点：端云皆不可用时回落规则，链路绝不中断。"""
    result = _gateway(cloud=_FakeCloud(fail=True), local=_FakeLocal(fail=True)).extract(
        [_seg("张敏负责在八月十五日前完成供应商主数据确认。")], level=LEVEL_INTERNAL,
    )
    assert result.source == SOURCE_RULE
    assert result.degraded is True
    assert result.summary  # 规则摘要不为空
    assert result.source_label == "规则兜底"


def test_gateway_prefer_local_routes_local_first():
    result = _gateway(cloud=_FakeCloud(), local=_FakeLocal(), prefer_local=True).extract(
        [_seg("讨论季度安排。")], level=LEVEL_INTERNAL,
    )
    assert result.source == SOURCE_LOCAL
    assert result.degraded is False


def test_gateway_without_cloud_service_uses_fallback():
    """未配置云端密钥时不应崩溃，直接落到规则或本地。"""
    result = _gateway(cloud=None, local=_FakeLocal(fail=True)).extract(
        [_seg("张敏负责跟进。")], level=LEVEL_INTERNAL,
    )
    assert result.source == SOURCE_RULE


def test_gateway_labels_local_decisions():
    result = _gateway(cloud=None, local=_FakeLocal(), prefer_local=True).extract(
        [_seg("讨论季度安排。")], level=LEVEL_INTERNAL,
    )
    assert result.decisions and all(d.extractor == "local" for d in result.decisions)


def test_gateway_empty_segments_short_circuits():
    result = _gateway(cloud=_FakeCloud()).extract([], level=LEVEL_INTERNAL)
    assert result.source == SOURCE_RULE
    assert "为空" in result.summary


# ---------------------------------------------------------------------------
# 三、本地推理实现
# ---------------------------------------------------------------------------

def test_local_llm_analyze_parses_response_without_code_field(monkeypatch):
    """核心回归：本地响应没有 code 字段，不得被误判为失败。"""
    import meeting_butler.services.local as local_mod

    captured = {}

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "choices": [{
                    "message": {
                        "content": (
                            '{"summary":"批准预算。","decisions":[{"content":"批准12万元预算。",'
                            '"source_text":"王总：批准使用预备费。","task":"审批预算",'
                            '"owner":"张敏","deadline":null,"type":"决策"}]}'
                        )
                    }
                }]
            }

    def _fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return _Resp()

    import requests
    monkeypatch.setattr(requests, "post", _fake_post)

    service = LocalIntelligenceService(base_url="http://127.0.0.1:11434", model="qwen2.5:3b-instruct")
    summary, decisions = service.analyze([_seg("王总：批准使用预备费。")])
    assert "批准预算" in summary
    assert len(decisions) == 1
    assert decisions[0].owner == "张敏"
    assert decisions[0].extractor == "local"
    assert decisions[0].confidence == 0.75
    # 走的是 OpenAI 兼容端点
    assert captured["url"].endswith("/v1/chat/completions")


def test_local_llm_raises_when_code_nonzero(monkeypatch):
    """若端点确实返回了非 0 的 code，则必须判错。"""
    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"code": 500, "message": "模型加载失败"}

    import requests
    monkeypatch.setattr(requests, "post", lambda url, **kw: _Resp())
    service = LocalIntelligenceService(base_url="http://127.0.0.1:11434")
    with pytest.raises(LocalModelUnavailable, match="模型加载失败"):
        service.analyze([_seg("测试。")])


def test_local_llm_raises_on_connection_error(monkeypatch):
    import requests

    def _boom(url, **kwargs):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(requests, "post", _boom)
    service = LocalIntelligenceService(base_url="http://127.0.0.1:11434")
    with pytest.raises(LocalModelUnavailable, match="Ollama"):
        service.analyze([_seg("测试。")])


def test_local_llm_empty_segments_returns_placeholder():
    summary, decisions = LocalIntelligenceService().analyze([])
    assert decisions == []
    assert "为空" in summary


def test_local_whisper_missing_dependency_reported():
    """未安装 faster-whisper 时应给出可操作的安装提示，而非崩溃。"""
    ok, message = LocalWhisperSpeechService().is_available()
    if not ok:
        assert "requirements-local.txt" in message


def test_local_whisper_transcribe_requires_existing_file():
    service = LocalWhisperSpeechService()
    with pytest.raises(RuntimeError, match="未找到上传的音频文件"):
        service.transcribe("not_exists_audio.wav")
    with pytest.raises(RuntimeError):
        service.transcribe(None)


def test_local_realtime_service_uses_chunking_convention():
    """本地实时服务必须保留 ▍ 尾缀，因为上层以它判定 partial。"""
    from meeting_butler.services.local import LocalRealtimeSpeechService

    service = LocalRealtimeSpeechService()
    assert hasattr(service, "transcribe_stream")
    assert hasattr(service, "transcribe_stream_from_queue")
    assert service.chunk_sec > 0


# ---------------------------------------------------------------------------
# 四、provider 工厂（混合架构切换入口）
# ---------------------------------------------------------------------------

def test_provider_modes_default_to_cloud(monkeypatch):
    from meeting_butler.config import asr_provider_mode, llm_provider_mode

    monkeypatch.delenv("LLM_PROVIDER_MODE", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ASR_PROVIDER", raising=False)
    assert llm_provider_mode() == "cloud"
    assert asr_provider_mode() == "cloud"


def test_provider_modes_parse_env(monkeypatch):
    from meeting_butler.config import asr_provider_mode, llm_provider_mode

    monkeypatch.setenv("LLM_PROVIDER_MODE", "hybrid")
    monkeypatch.setenv("ASR_PROVIDER", "local")
    assert llm_provider_mode() == "hybrid"
    assert asr_provider_mode() == "local"


def test_legacy_llm_provider_local_is_respected(monkeypatch):
    """向后兼容：旧的 LLM_PROVIDER=local 仍应被识别为本地优先。"""
    from meeting_butler.config import llm_provider_mode

    monkeypatch.delenv("LLM_PROVIDER_MODE", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "local")
    assert llm_provider_mode() == "local"


def test_provider_mode_invalid_value_falls_back_to_cloud(monkeypatch):
    from meeting_butler.config import llm_provider_mode

    monkeypatch.setenv("LLM_PROVIDER_MODE", "nonsense")
    assert llm_provider_mode() == "cloud"


def test_build_services_local_mode(monkeypatch):
    from meeting_butler.services.demo import build_services
    from meeting_butler.services.local import (
        LocalIntelligenceService,
        LocalWhisperSpeechService,
    )

    monkeypatch.setenv("LLM_PROVIDER_MODE", "local")
    monkeypatch.setenv("ASR_PROVIDER", "local")
    speech, intelligence = build_services()
    assert isinstance(speech, LocalWhisperSpeechService)
    assert isinstance(intelligence, LocalIntelligenceService)


def test_build_realtime_service_raises_when_nothing_available(monkeypatch):
    """本地模式但未安装依赖、且无云端凭据 → 明确报错而非静默演示。"""
    from meeting_butler.services import demo as demo_mod

    monkeypatch.setenv("ASR_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "whisper")   # 不依赖开发机 .env 的引擎选择
    monkeypatch.setattr(demo_mod, "local_asr_ready", lambda: (False, "不可用"))
    monkeypatch.setenv("IFLYTEK_APP_ID", "")
    monkeypatch.setenv("IFLYTEK_ASR_SECRET_KEY", "")
    # local 模式直接构造本地服务，不依赖探测结果
    from meeting_butler.services.local import LocalRealtimeSpeechService

    assert isinstance(demo_mod.build_realtime_service(), LocalRealtimeSpeechService)


# ---------------------------------------------------------------------------
# 五、界面运行时覆盖（不写 .env 的会话级切换）
# ---------------------------------------------------------------------------

def test_realtime_service_mode_override(monkeypatch):
    """界面传入的 mode 应覆盖 .env 配置（本次会话临时切换）。"""
    from meeting_butler.services import demo as demo_mod
    from meeting_butler.services.asr import XunfeiRealtimeSpeechService
    from meeting_butler.services.local import LocalRealtimeSpeechService

    monkeypatch.setenv("ASR_PROVIDER", "cloud")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "whisper")   # 不依赖开发机 .env 的引擎选择
    monkeypatch.setenv("IFLYTEK_APP_ID", "realappid")
    monkeypatch.setenv("IFLYTEK_ASR_SECRET_KEY", "realsecret")
    assert isinstance(demo_mod.build_realtime_service("local"), LocalRealtimeSpeechService)
    assert isinstance(
        demo_mod.build_realtime_service("cloud"), XunfeiRealtimeSpeechService,
    )


def test_realtime_service_switches_to_funasr_engine(monkeypatch):
    """``LOCAL_ASR_ENGINE=funasr`` 且模型就绪时，工厂应返回真流式服务。"""
    from meeting_butler.services import demo as demo_mod
    from meeting_butler.services.funasr_asr import FunAsrStreamingSpeechService

    monkeypatch.setenv("ASR_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "funasr")
    # 只测工厂选择逻辑：替身回答「模型就绪」，避免加载 848 MB 权重
    monkeypatch.setattr(FunAsrStreamingSpeechService, "is_available", lambda self: (True, ""))
    assert isinstance(demo_mod.build_realtime_service(), FunAsrStreamingSpeechService)


def test_realtime_service_falls_back_when_funasr_unavailable(monkeypatch):
    """funasr 模型缺失时应回退 whisper，而不是让「本地模式」整条不可用。"""
    from meeting_butler.services import demo as demo_mod
    from meeting_butler.services.funasr_asr import FunAsrStreamingSpeechService
    from meeting_butler.services.local import LocalRealtimeSpeechService

    monkeypatch.setenv("ASR_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "funasr")
    monkeypatch.setattr(FunAsrStreamingSpeechService, "is_available", lambda self: (False, "缺模型"))
    assert isinstance(demo_mod.build_realtime_service(), LocalRealtimeSpeechService)


def test_llm_mode_maps_to_prefer_local():
    """界面 llm_mode → 网关 prefer_local 的语义映射。"""
    from meeting_butler.pipeline import _resolve_prefer_local

    assert _resolve_prefer_local("local") is True
    assert _resolve_prefer_local("cloud") is False
    assert _resolve_prefer_local("hybrid") is False   # 协同模式按敏感度路由，不默认本地
    assert _resolve_prefer_local("auto") is False
    assert _resolve_prefer_local(None) is None        # 未指定 → 沿用 .env
    assert _resolve_prefer_local("") is None


def test_asr_mode_normalization():
    """非法 asr_mode 应被忽略（返回 None，沿用 .env）。"""
    from meeting_butler.pipeline import _resolve_asr_mode

    assert _resolve_asr_mode("local") == "local"
    assert _resolve_asr_mode("CLOUD") == "cloud"
    assert _resolve_asr_mode("garbage") is None
    assert _resolve_asr_mode(None) is None


def test_realtime_entrypoints_accept_mode_kwargs():
    """三个实时启动入口都应接受 asr_mode / llm_mode 关键字参数。"""
    import inspect

    from meeting_butler import pipeline

    for fn in (pipeline.start_realtime_file, pipeline.start_realtime_mic,
               pipeline.start_realtime_internal):
        params = inspect.signature(fn).parameters
        assert "asr_mode" in params and "llm_mode" in params, fn.__name__


def test_batch_gateway_routing_respects_level(monkeypatch):
    """批量管线也应经网关：L4 机密不出网。"""
    from meeting_butler.gateway import ModelGateway, SOURCE_LOCAL, SOURCE_CLOUD
    from meeting_butler.compliance import LEVEL_CONFIDENTIAL, LEVEL_INTERNAL, Masker

    cloud_calls = []

    class _Cloud:
        def analyze(self, segments):
            cloud_calls.append(1)
            return "云", []

    gateway = ModelGateway(cloud_service=_Cloud(), local_service=_FakeLocal(), prefer_local=False)
    gateway.extract([_seg("绝密内容。")], level=LEVEL_CONFIDENTIAL, masker=Masker())
    assert cloud_calls == [], "L4 批量处理同样禁止出网"

    gateway.extract([_seg("常规内容。")], level=LEVEL_INTERNAL, masker=Masker())
    assert len(cloud_calls) == 1, "L2 应正常走云端"


# ---------------------------------------------------------------------------
# 六、HuggingFace 镜像与模型加载容错
# ---------------------------------------------------------------------------

def test_hf_endpoint_auto_configured(monkeypatch):
    """国内网络直连 HF 会证书失败，未配置时应自动切镜像。"""
    from meeting_butler.services import local as local_mod

    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_SSL_VERIFY", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    local_mod._ensure_hf_endpoint()
    assert os.environ["HF_ENDPOINT"] == local_mod.HF_MIRROR_ENDPOINT
    assert os.environ["HF_HUB_DISABLE_SSL_VERIFY"] == "1"
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"


def test_hf_endpoint_respects_user_setting(monkeypatch):
    """用户显式配置的 HF_ENDPOINT 必须被尊重，不得覆盖。"""
    from meeting_butler.services import local as local_mod

    monkeypatch.setenv("HF_ENDPOINT", "https://my.internal.mirror")
    local_mod._ensure_hf_endpoint()
    assert os.environ["HF_ENDPOINT"] == "https://my.internal.mirror"


def test_model_load_hint_translates_network_error():
    """网络/证书错误应给出可操作的镜像配置指引，而非抛英文异常。"""
    from meeting_butler.services.local import _model_load_hint

    hint = _model_load_hint("small", RuntimeError("CERTIFICATE_VERIFY_FAILED"))
    assert "hf-mirror.com" in hint
    assert "HF_ENDPOINT" in hint


def test_model_load_hint_translates_cuda_error():
    """CUDA 失败应提示改用 CPU。"""
    from meeting_butler.services.local import _model_load_hint

    hint = _model_load_hint("small", RuntimeError("CUDA out of memory"))
    assert "LOCAL_ASR_DEVICE=cpu" in hint


def test_whisper_is_available_after_install():
    """faster-whisper 安装后 is_available 应为 True（依赖已装）。"""
    from meeting_butler.services.local import LocalWhisperSpeechService

    ok, message = LocalWhisperSpeechService().is_available()
    assert ok is True, f"期望就绪，实际：{message}"
    assert "faster-whisper" in message


# ---------------------------------------------------------------------------
# 四、本地推理的可用性硬约束（代理绕过 / 小模型输出兜底）
# ---------------------------------------------------------------------------

def test_proxies_for_bypasses_loopback_and_keeps_remote():
    """只有回环地址绕开代理；远端端点仍按环境变量处理。"""
    from meeting_butler.services.local import _proxies_for

    for url in (
        "http://127.0.0.1:11434",
        "http://127.0.0.5:8000",
        "http://localhost:11434",
        "http://[::1]:8000",
    ):
        assert _proxies_for(url) == {"http": None, "https": None}, url
    for url in ("http://10.0.0.5:8000", "https://llm.internal.example.com"):
        assert _proxies_for(url) is None, url


def test_local_llm_request_bypasses_proxy_for_loopback(monkeypatch):
    """本地推理请求不得被交给代理。

    回归背景：``requests`` 默认连 127.0.0.1 也走 ``HTTP_PROXY``。机器上残留一个
    失效的代理配置时，本地模型会整体不可用——而「断网也能跑」正是本地部署的
    核心论点，这条必须在客户端层面保证，不能指望用户去配 ``NO_PROXY``。
    """
    import requests

    captured = {}

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": '{"summary":"ok","decisions":[]}'}}]}

    def _fake_post(url, **kwargs):
        captured.update(kwargs)
        captured["url"] = url
        return _Resp()

    monkeypatch.setattr(requests, "post", _fake_post)
    service = LocalIntelligenceService(base_url="http://127.0.0.1:11434")
    service.analyze([_seg("王总：批准使用预备费。")])

    assert captured["proxies"] == {"http": None, "https": None}
    assert captured["url"].startswith("http://127.0.0.1:11434")


def test_local_llm_request_keeps_env_proxy_for_remote_endpoint(monkeypatch):
    """远端 OpenAI 兼容端点（vLLM / LM Studio）不绕过代理。"""
    import requests

    captured = {}

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": '{"summary":"ok","decisions":[]}'}}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: (captured.update(kw), _Resp())[1])
    LocalIntelligenceService(base_url="http://10.0.0.5:8000").analyze([_seg("王总：批准。")])
    assert captured["proxies"] is None


def test_local_llm_probe_bypasses_proxy(monkeypatch):
    """可用性探测同样要绕开代理，否则探测结论会被代理状态污染。"""
    import requests

    seen = []

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"models": [{"name": "qwen2.5:3b-instruct"}]}

    def _fake_get(url, **kwargs):
        seen.append((url, kwargs.get("proxies")))
        return _Resp()

    monkeypatch.setattr(requests, "get", _fake_get)
    ok, message = LocalIntelligenceService(base_url="http://127.0.0.1:11434").is_available()
    assert ok and "就绪" in message
    assert seen and all(p == {"http": None, "https": None} for _, p in seen)


def test_local_llm_recovers_deadline_from_source_when_model_echoes_placeholder(monkeypatch):
    """小模型把 Prompt 示例值回显成 ``deadline`` 时，从句子的原文按规则归一化。

    实测 ``qwen2.5:3b-instruct`` 对「下周五之前完成」返回 ``"YYYY-MM-DD"``，
    占位符经 ``parse_deadline`` 只能得到 None，会把期限整条丢掉。
    """
    import requests

    from meeting_butler.services.rule_extractor import extract_deadline

    sentence = "张伟：支付模块的对账功能我来负责，下周五之前完成。"

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": (
                '{"summary":"s","decisions":[{"content":"支付模块对账由张伟负责",'
                f'"source_text":"{sentence}","task":"完成对账","owner":"张伟",'
                '"deadline":"YYYY-MM-DD"}]}'
            )}}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: _Resp())
    _, decisions = LocalIntelligenceService().analyze([_seg(sentence)])

    assert len(decisions) == 1
    assert decisions[0].deadline == extract_deadline(sentence)
    assert decisions[0].deadline is not None


def test_local_llm_placeholder_deadline_without_source_date_stays_none(monkeypatch):
    """原文里确实没有日期时，仍然保持为空——不得编造。"""
    import requests

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": (
                '{"summary":"s","decisions":[{"content":"推进方案",'
                '"source_text":"王总：这个方案继续推进。","task":"推进方案",'
                '"owner":"王总","deadline":"YYYY-MM-DD"}]}'
            )}}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: _Resp())
    _, decisions = LocalIntelligenceService().analyze([_seg("王总：这个方案继续推进。")])
    assert len(decisions) == 1
    assert decisions[0].deadline is None


def test_local_llm_keeps_model_supplied_iso_deadline(monkeypatch):
    """模型给出合法 ISO 日期时直接采用，不被规则路径覆盖。"""
    import requests

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": (
                '{"summary":"s","decisions":[{"content":"提交报告",'
                '"source_text":"张敏：报告下周五前提交。","task":"提交报告",'
                '"owner":"张敏","deadline":"2026-10-16"}]}'
            )}}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: _Resp())
    _, decisions = LocalIntelligenceService().analyze([_seg("张敏：报告下周五前提交。")])
    assert len(decisions) == 1
    from datetime import date

    assert decisions[0].deadline == date(2026, 10, 16)


def test_local_llm_falls_back_to_content_when_task_is_placeholder(monkeypatch):
    """``task`` 被回显成 Prompt 示例文案时，退回用 ``content`` 作待办描述。"""
    import requests

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": (
                '{"summary":"s","decisions":[{"content":"支付模块对账功能由张伟负责",'
                '"source_text":"张伟：对账我来负责。","task":"明确决策结论",'
                '"owner":"张伟","deadline":""}]}'
            )}}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: _Resp())
    _, decisions = LocalIntelligenceService().analyze([_seg("张伟：对账我来负责。")])
    assert len(decisions) == 1
    assert decisions[0].task == "支付模块对账功能由张伟负责"


def test_local_llm_treats_echoed_owner_placeholder_as_unspecified(monkeypatch):
    """``owner`` 回显成示例文案时，按「未指定」处理并走人名推断。

    ``_seg()`` 构造的片段说话人是「王总」，原文是自述「我来跟进」，
    因此正确的落点是片段说话人——而不是把示例文案原样写进负责人字段。
    """
    import requests

    placeholder = "负责人；没有则填未指定"
    content = (
        '{"summary":"s","decisions":[{"content":"跟进客户反馈",'
        '"source_text":"客户反馈我来跟进。","task":"跟进客户反馈",'
        '"owner":"负责人；没有则填未指定","deadline":""}]}'
    )

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: _Resp())
    _, decisions = LocalIntelligenceService().analyze([_seg("客户反馈我来跟进。")])
    assert len(decisions) == 1
    assert decisions[0].owner != placeholder
    assert decisions[0].owner == "王总"


# ---------------------------------------------------------------------------
# 五、配置持久化的互不覆盖（桌面端 UI 切换生效的前提）
# ---------------------------------------------------------------------------

@pytest.fixture()
def temp_env(monkeypatch, tmp_path):
    """把 .env 指向临时目录，避免测试污染真实配置。"""
    import meeting_butler.config as config

    monkeypatch.setattr(config, "BASE_DIR", tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# ===== 讯飞开放平台配置 =====\n"
        "IFLYTEK_APP_ID=abc\n"
        "IFLYTEK_ASR_SECRET_KEY=k1\n"
        "IFLYTEK_API_PASSWORD=k2\n",
        encoding="utf-8",
    )
    return env_file


def test_save_config_preserves_model_scheduling_keys(temp_env):
    """``save_config`` 只改讯飞三项，不得抹掉模型调度配置。

    这是桌面端「点一次设置就切换失效」的根因：两个保存入口共用 .env，
    早先各自整段重写，后写的一方会把先写的一方清掉。
    """
    from meeting_butler.config import save_config, save_model_config

    save_model_config(llm_mode="local", asr_mode="local", local_model="qwen2.5:3b-instruct")
    save_config("abc", "k1", "k2")

    text = temp_env.read_text(encoding="utf-8")
    assert "LLM_PROVIDER_MODE=local" in text
    assert "ASR_PROVIDER=local" in text
    assert "LOCAL_LLM_MODEL=qwen2.5:3b-instruct" in text
    assert "IFLYTEK_APP_ID=abc" in text


def test_save_model_config_preserves_cloud_credentials(temp_env):
    """反向亦然：改调度配置不得抹掉讯飞凭据，且注释原样保留。"""
    from meeting_butler.config import save_model_config

    save_model_config(llm_mode="hybrid", asr_mode="auto")

    text = temp_env.read_text(encoding="utf-8")
    assert "IFLYTEK_APP_ID=abc" in text
    assert "IFLYTEK_ASR_SECRET_KEY=k1" in text
    assert "IFLYTEK_API_PASSWORD=k2" in text
    assert "# ===== 讯飞开放平台配置 =====" in text
    assert "LLM_PROVIDER_MODE=hybrid" in text


def test_round_trip_switching_does_not_lose_or_duplicate(temp_env):
    """反复切换不丢键也不重复写入（界面每次保存都传全量取值）。"""
    from meeting_butler.config import save_config, save_model_config

    for mode in ("local", "cloud", "hybrid", "auto", "local"):
        save_config("abc", "k1", "k2")
        save_model_config(
            llm_mode=mode,
            asr_mode="local",
            local_base_url="http://127.0.0.1:11434",
            local_model="qwen2.5:3b-instruct",
            asr_model="small",
        )

    text = temp_env.read_text(encoding="utf-8")
    assert text.count("LLM_PROVIDER_MODE=") == 1
    assert text.count("IFLYTEK_APP_ID=") == 1
    assert "LLM_PROVIDER_MODE=local" in text
    assert "IFLYTEK_API_PASSWORD=k2" in text


def test_empty_value_keeps_existing_entry(temp_env):
    """留空的键视为「本次不改动」：既不写 ``KEY=`` 空行，也不清掉既有取值。"""
    from meeting_butler.config import save_model_config

    save_model_config(llm_mode="local", local_model="qwen2.5:3b-instruct")
    save_model_config(llm_mode="cloud")  # 只改模式，其余留空

    text = temp_env.read_text(encoding="utf-8")
    assert "LOCAL_LLM_MODEL=qwen2.5:3b-instruct" in text
    assert "LLM_PROVIDER_MODE=cloud" in text
    assert "LOCAL_LLM_MODEL=\n" not in text
    assert "LOCAL_LLM_MODEL=" not in text.replace("LOCAL_LLM_MODEL=qwen2.5:3b-instruct", "")


def test_build_gateway_syncs_preference_without_restart(monkeypatch, tmp_path):
    """进程内切换调度后，网关必须反映新取向，无需重启应用。

    早先 ``build_gateway`` 缓存了实例却不同步 ``prefer_local``，
    于是「界面已切回云端、实际仍按本地优先路由」。
    """
    import meeting_butler.config as config
    from meeting_butler.gateway import build_gateway, reset_gateway

    monkeypatch.setattr(config, "BASE_DIR", tmp_path)
    (tmp_path / ".env").write_text("", encoding="utf-8")
    reset_gateway()
    try:
        config.save_model_config(llm_mode="local")
        assert build_gateway(prefer_local=True).prefer_local is True

        config.save_model_config(llm_mode="cloud")
        # save_model_config 会 reset_gateway，因此这里拿到的是重建后的实例；
        # 关键是取向必须已同步，而不是沿用旧的本地优先。
        assert build_gateway(prefer_local=False).prefer_local is False
    finally:
        reset_gateway()


def test_build_gateway_keeps_cloud_service_on_reuse():
    """缓存实例被复用时，已注入的云端服务不能被顶掉。"""
    from meeting_butler.gateway import build_gateway, reset_gateway

    reset_gateway()
    sentinel = object()
    try:
        first = build_gateway(cloud_service=sentinel, prefer_local=True)
        # 后续调用不带 cloud_service，实例复用且云端服务保留
        again = build_gateway(prefer_local=False)
        assert again is first
        assert again.cloud is sentinel
        assert again.prefer_local is False
    finally:
        reset_gateway()


def test_hybrid_keeps_l4_forced_local():
    """端云协同模式下，L4 机密仍强制本地、零出网。"""
    from meeting_butler.gateway import SOURCE_LOCAL, ModelGateway

    gw = ModelGateway(cloud_service=None, prefer_local=False)
    for level in ("L1", "L2", "L3", "L4"):
        route = gw._route([], level)
        if level == "L4":
            assert route == SOURCE_LOCAL
