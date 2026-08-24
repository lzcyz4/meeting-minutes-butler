# 评估说明（论文「实验与评估」章节用）

本目录提供量化系统效果的指标工具，供毕业设计实验章节使用。

## 1. 时延评估（`metrics.py`）

`measure_pipeline_latency()` 测量「纪要生成」环节的基线时延（不含网络 ASR），
运行无需联网：

```bash
.venv/Scripts/python.exe evaluation/metrics.py
```

真实端到端时延 = 音频录制时长 + 网络传输 + 实时转写耗时 + 纪要生成耗时。
实时转写耗时可按 `音频时长` 近似（RTASR 为实时速率），纪要生成耗时可取本脚本基线值。

## 2. 准确率评估（WER）

`compute_wer(reference, hypothesis)` 计算词错误率：

- `reference`：人工标注的正确文本
- `hypothesis`：系统转写文本

```python
from evaluation.metrics import compute_wer
wer = compute_wer("参考文本", "系统转写文本")
```

建议：取 N 段会议音频，分别用讯飞控制台返回与本项目返回做对照，
统计平均 WER 作为「转写准确率」指标（准确率 ≈ 1 − 平均 WER）。

## 3. 决策抽取评估

对 `XunfeiIntelligenceService.analyze` 返回的 `decisions`：
- 抽取准确率 = 系统抽取的正确决策数 / 人工标注决策数
- 可结合「决策追踪看板」中「已确认决策」比例辅助说明

> 注意：评估数据（参考文本、标注结果）请单独留存，不要提交到公开仓库。
