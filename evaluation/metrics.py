"""会议纪要管家 — 评估指标工具。

用于毕业设计「实验与评估」章节量化系统效果：
- 转写准确率：词错误率 WER（需参考文本）
- 端到端时延：从音频输入到纪要/决策输出的耗时

本文件仅依赖项目内模块，无需联网即可运行时延基线；
真实 WER 评估请将系统转写结果（hypothesis）与人工标注（reference）对照。
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import DEMO_SEGMENTS, DemoIntelligenceService


def compute_wer(reference: str, hypothesis: str) -> float:
    """计算词错误率 (Word Error Rate)。

    WER = (S + D + I) / N，S/D/I 为替换/删除/插入错误数，N 为参考词数。
    中文按字切分、英文/数字按词切分。返回值范围 [0, 1+]。
    """
    import re

    def tokenize(text: str) -> list[str]:
        tokens: list[str] = []
        for chunk in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", text or ""):
            if re.fullmatch(r"[A-Za-z0-9]+", chunk):
                tokens.append(chunk)
            else:
                tokens.extend(list(chunk))
        return tokens

    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    n = len(ref)
    if n == 0:
        return 1.0 if hyp else 0.0

    # 编辑距离（Levenshtein）
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)] / n


def measure_pipeline_latency() -> float:
    """测量纪要生成（不含网络 ASR）的基线时延，单位秒。"""
    service = DemoIntelligenceService()
    start = time.perf_counter()
    service.analyze(DEMO_SEGMENTS)
    return time.perf_counter() - start


if __name__ == "__main__":
    latency = measure_pipeline_latency()
    print(f"纪要生成基线时延: {latency * 1000:.1f} ms")

    sample_ref = "王总同意方案采购部周五前确认"
    sample_hyp = "王总同意方案采购部周五前确认"
    print(f"示例 WER: {compute_wer(sample_ref, sample_hyp):.3f}")

    noisy_hyp = "王总同意方案采购部周五确认"
    print(f"含错 WER 示例: {compute_wer(sample_ref, noisy_hyp):.3f}")
