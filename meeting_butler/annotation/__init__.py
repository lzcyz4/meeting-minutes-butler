"""抽取与知识层 — BIO 标注子包。

对应开题报告「三、研究内容 2. 基于 BIO 标注的决策要素实体抽取」与
「四、研究方法（3）决策要素抽取模型」：

    design  BIO 标注规范（TASK / PERSON / TIME 三类实体的边界与完整性规则）
    corpus  标注语料的读写、校验与统计
    model   序列标注模型（字符级 BiLSTM-CRF）与推理器
    train   训练脚本（含合成语料冷启动与真实语料微调两条路径）

设计原则
--------
* **零重依赖**：模型只用 ``torch``（可选依赖）。未安装 torch 时，
  ``model`` 子模块会给出明确提示而不是导入即崩，保证主链路可用。
* **可替换**：``BioElementExtractor`` 实现 ``ElementExtractor`` 契约，
  接入后上层管线与界面无需任何改动。
* **可评测**：``corpus`` 内置 train/dev/test 划分，``metrics`` 复用
  ``evaluation.metrics`` 的 P/R/F1 口径。
"""
from __future__ import annotations

from .design import (
    BIO_TAGS,
    ELEMENT_ENTITY_TYPES,
    ENTITY_LABELS,
    ID2LABEL,
    LABEL2ID,
    VALID_BIO_TAGS,
    Span,
    TaggedSample,
    build_tag_sequence,
    decode_bio,
    entity_counts,
    is_well_formed,
    label_counts,
    spans_to_elements,
    validate_bio_sequence,
)
from .corpus import (
    build_seed_corpus,
    corpus_statistics,
    default_corpus_path,
    load_corpus,
    load_or_build_corpus,
    save_corpus,
    slot_pools,
    split_corpus,
)
from .extractor import BioElementExtractor, build_default_extractor, extractor_status

# ``model`` / ``train`` 依赖可选依赖 torch。这里用惰性导入：
# 未安装 torch 时 ``meeting_butler`` 仍能整体导入，只有真正调用模型相关
# 能力时才要求 torch，符合「零重依赖」的设计原则。
_LAZY = {
    "BioTagger": ".model",
    "ModelUnavailable": ".model",
    "model_available": ".model",
    "load_tagger": ".model",
    "torch_available": ".model",
    "EntityScore": ".train",
    "TrainConfig": ".train",
    "evaluate_spans": ".train",
    "train_model": ".train",
}


def __getattr__(name: str):
    """按需从 ``model`` / ``train`` 子模块取符号（缺 torch 时抛出明确错误）。"""
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = __import__(f"{__name__}{target}", fromlist=[name])
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "BIO_TAGS",
    "ELEMENT_ENTITY_TYPES",
    "ENTITY_LABELS",
    "ID2LABEL",
    "LABEL2ID",
    "VALID_BIO_TAGS",
    "Span",
    "TaggedSample",
    "build_tag_sequence",
    "decode_bio",
    "entity_counts",
    "is_well_formed",
    "label_counts",
    "spans_to_elements",
    "validate_bio_sequence",
    "build_seed_corpus",
    "corpus_statistics",
    "default_corpus_path",
    "load_corpus",
    "load_or_build_corpus",
    "save_corpus",
    "slot_pools",
    "split_corpus",
    "BioElementExtractor",
    "build_default_extractor",
    "extractor_status",
    # 惰性符号（需要 torch）
    "BioTagger",
    "ModelUnavailable",
    "model_available",
    "load_tagger",
    "torch_available",
    "EntityScore",
    "TrainConfig",
    "evaluate_spans",
    "train_model",
]
