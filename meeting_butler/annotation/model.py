"""决策要素抽取模型 — 字符级 BiLSTM-CRF 序列标注。

对应开题报告「研究方法（3）决策要素抽取模型」的**序列标注主干**：

    报告原文为「以预训练语言模型为编码器接入序列标注层微调，输出要素边界与类型」。
    本模块实现其中的**序列标注层**（``BiLSTM + CRF``），编码器基座取字嵌入。

关于编码器选型（中期已对齐）
----------------------------
报告可行性分析写明「本课题所需**模型规模与标注数据量可控**」，且「人工标注工作量
较大是本课题的主要风险」。据此本模块以字嵌入作编码器基座：参数量在百万级、
CPU 即可训练与推理，与单机桌面形态和数百句量级的标注数据相匹配。
预训练编码器（BERT / RoBERTa 等）**作为可替换选项预留**：替换点仅在
``self.embedding`` 一层（见 :class:`ModelConfig` 的 ``encoder`` 字段），
标注层与 CRF 解码逻辑完全复用。若后续标注语料规模显著扩大，可在此处平滑升级。
对齐说明见 ``thesis/中期检查-实现与报告表述对齐说明.md``。

为什么需要 CRF 层
-----------------
* **CRF 层是刚需**：BIO 标签存在硬性转移约束（``O`` 后不能直接接 ``I-X``），
  纯 softmax 逐字分类会产生大量非法序列。CRF 通过学习转移矩阵把这类
  非法路径的概率压到接近零，是序列标注的成熟做法（报告文献 [5][6]）；
* **与文献综述呼应**：报告综述了「隐马尔可夫模型与条件随机场构成概率图
  基础」[6] 与「深度学习方法以端到端方式自动学习文本特征」[8]，
  BiLSTM-CRF 正是二者的结合点。

指标口径
--------
合成语料测试集 P = R = F1 = 1.000 属**该语料上的上界**，不可作为泛化读数。
真实泛化请引用 ``evaluation/extraction_comparison.py`` 的**未登录槽位**结果：
微平均 F1 0.876 / TASK 边界 0.709 / 三要素全中率 65.0%。

依赖策略
--------
``torch`` 是**可选依赖**：未安装时本模块导入不报错，模型类会以
``__init__`` 抛 :class:`ModelUnavailable`，主链路（规则抽取 / 大模型抽取）
不受影响；安装后即可训练。这与项目既有的 `services/local.py` 对
`faster-whisper` 的处理方式一致。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .design import (
    BIO_TAGS,
    ELEMENT_ENTITY_TYPES,
    ID2LABEL,
    LABEL2ID,
    Span,
    TaggedSample,
    build_tag_sequence,
    decode_bio,
    spans_to_elements,
)

#: 模型产物默认目录（相对 data/）
MODEL_DIR_NAME = "bio_extractor"
MODEL_FILE = "model.pt"
VOCAB_FILE = "vocab.json"

PAD = "<PAD>"
UNK = "<UNK>"

# 未登录字符按**类别**分桶，而不是一律塌缩到同一个 <UNK>。
#
# 为什么必须分类：字符级模型判断未登录人名，本该依靠「句首 2–3 个汉字 +
# 逗号」这一结构特征。但如果所有未登录字都映射到同一个向量，模型连「这是
# 汉字、还是数字、还是标点」都无从得知，判断退化成靠位置碰运气——实测同一
# 个句式下，三字全未登录的人名有时标对、有时整段标成 TASK。
# 按类别分桶后，未登录汉字仍保留「汉字」这一信息，人名边界因此可判。
UNK_HAN = "<UNK-HAN>"      # 未登录汉字（含日文假名，均按表意文字处理）
UNK_DIGIT = "<UNK-DIGIT>"
UNK_ALPHA = "<UNK-ALPHA>"
UNK_SPACE = "<UNK-SPACE>"
UNK_PUNCT = "<UNK-PUNCT>"

#: 全部特殊标记（顺序固定；置于词表最前，保证编号稳定）
SPECIAL_TOKENS: tuple[str, ...] = (PAD, UNK, UNK_HAN, UNK_DIGIT, UNK_ALPHA, UNK_SPACE, UNK_PUNCT)


def _unk_token(ch: str) -> str:
    """返回某个未登录字符所属的类别标记。"""
    code = ord(ch)
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0x3040 <= code <= 0x30FF:
        return UNK_HAN
    if ch.isdigit():
        return UNK_DIGIT
    if ch.isascii() and ch.isalpha():
        return UNK_ALPHA
    if ch.isspace():
        return UNK_SPACE
    return UNK_PUNCT

# 默认超参：面向 CPU 训练的小规模配置
DEFAULT_EMBED_DIM = 96
DEFAULT_HIDDEN_DIM = 128
DEFAULT_DROPOUT = 0.2


class ModelUnavailable(RuntimeError):
    """torch 未安装或模型文件缺失时抛出。"""


def torch_available() -> bool:
    """torch 是否可用。"""
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def _require_torch():
    try:
        import torch

        return torch
    except Exception as error:  # pragma: no cover - 取决于运行环境
        raise ModelUnavailable(
            "未安装 torch，无法使用序列标注模型。安装："
            "pip install torch --index-url https://download.pytorch.org/whl/cpu"
        ) from error


# ---------------------------------------------------------------------------
# 词表
# ---------------------------------------------------------------------------

class Vocab:
    """字符级词表：字符 → 编号，含 ``<PAD>`` 与各类别未登录标记。"""

    def __init__(self, chars: list[str] | None = None):
        self.itos: list[str] = list(SPECIAL_TOKENS) + list(dict.fromkeys(chars or []))
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.itos)}

    @property
    def size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    def encode(
        self,
        text: str,
        *,
        unk_prob: float = 0.0,
        rng=None,
    ) -> list[int]:
        """把文本编码为字符编号序列。

        ``unk_prob > 0`` 时，以该概率把**已知字符**也替换为其类别未登录标记，
        这是**仅在训练期使用**的增强手段。之所以必须有它：词表由训练语料
        自身的字符构成，若不主动注入，训练集中一个未登录字都不存在，未登录
        标记的向量永远得不到梯度，模型对生僻人名（三字全不在词表内）的输出
        就完全随机。注入后模型见过「人名位置上是未登录汉字」的情形，才会
        转而依赖位置与标点这类结构特征，而不是记住具体用字。
        """
        out: list[int] = []
        for ch in text:
            idx = self.stoi.get(ch)
            if idx is None:
                idx = self.stoi.get(_unk_token(ch), self.unk_id)
            elif unk_prob > 0.0 and rng is not None and rng.random() < unk_prob:
                idx = self.stoi.get(_unk_token(ch), idx)
            out.append(idx)
        return out

    def to_json(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_json(cls, payload: dict) -> "Vocab":
        """按文件中的原始顺序还原词表。

        刻意**不重排**编号：``state_dict`` 的嵌入行与 ``itos`` 逐一对应，
        任何重排都会让已保存的权重整体错位。旧版本文件若不含类别标记，
        编码时会自动退回 ``<UNK>``（见 :meth:`encode`）。
        """
        vocab = cls.__new__(cls)
        vocab.itos = list(payload["itos"])
        vocab.stoi = {ch: i for i, ch in enumerate(vocab.itos)}
        return vocab

    @classmethod
    def build(cls, samples: list[TaggedSample], min_freq: int = 1) -> "Vocab":
        from collections import Counter

        counter: Counter[str] = Counter()
        for sample in samples:
            counter.update(sample.text)
        chars = [
            ch for ch, n in counter.most_common()
            if n >= min_freq and ch not in SPECIAL_TOKENS
        ]
        return cls(chars)


# ---------------------------------------------------------------------------
# 模型定义（仅在有 torch 时构建）
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """模型超参与元信息（随模型一同落盘，保证加载时可复现结构）。"""

    vocab_size: int = 0
    embed_dim: int = DEFAULT_EMBED_DIM
    hidden_dim: int = DEFAULT_HIDDEN_DIM
    dropout: float = DEFAULT_DROPOUT
    num_labels: int = len(BIO_TAGS)
    max_len: int = 256
    encoder: str = "char-embedding"   # 预留：可替换为 bert / roberta 等

    def to_json(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "num_labels": self.num_labels,
            "max_len": self.max_len,
            "encoder": self.encoder,
        }

    @classmethod
    def from_json(cls, payload: dict) -> "ModelConfig":
        return cls(**{k: payload[k] for k in payload if k in cls.__dataclass_fields__})


def _build_network(config: ModelConfig):
    """构造 ``BiLSTM-CRF`` 网络（延迟导入 torch）。"""
    torch = _require_torch()
    import torch.nn as nn

    class BiLstmCrf(nn.Module):
        """字符级 BiLSTM + CRF。

        结构：``Embedding → Dropout → BiLSTM → Linear(→num_labels) → CRF``。

        关于 CRF：此处实现的是**线性链 CRF 的转移打分 + 维特比解码**，
        与逐字 softmax 的区别在于引入了相邻标签之间的转移分数矩阵，
        从而在训练时显式惩罚非法转移，在解码时保证输出路径全局最优。
        """

        def __init__(self, cfg: ModelConfig):
            super().__init__()
            self.cfg = cfg
            self.embedding = nn.Embedding(cfg.vocab_size, cfg.embed_dim, padding_idx=0)
            self.dropout = nn.Dropout(cfg.dropout)
            self.lstm = nn.LSTM(
                cfg.embed_dim, cfg.hidden_dim, batch_first=True, bidirectional=True,
            )
            self.hidden2tag = nn.Linear(cfg.hidden_dim * 2, cfg.num_labels)
            # 转移矩阵：transitions[i][j] = 由标签 i 转移到 j 的分数
            self.transitions = nn.Parameter(torch.zeros(cfg.num_labels, cfg.num_labels))
            # 起止转移（用两个虚拟位置处理句首/句尾约束）
            self.start_transitions = nn.Parameter(torch.zeros(cfg.num_labels))
            self.end_transitions = nn.Parameter(torch.zeros(cfg.num_labels))
            self._init_transitions()

        def _init_transitions(self) -> None:
            """用 BIO 的合法转移先验初始化三类转移参数。

            这是本项目的一处工程取舍：随机初始化时，模型需要大量样本才能
            学到「O → I-X 非法」这一硬约束；用先验初始化把非法转移直接压到
            一个很大的负值，收敛显著更快，在中小规模语料上尤为重要。

            要约束的是**三处**而不是一处（漏掉后两处是本模块曾真实踩过的坑）：

            1. ``transitions[prev][cur]``：位置间转移，``I-X`` 只能来自
               ``B-X``/``I-X``；
            2. ``start_transitions[t]``：**句首**约束，序列不得以 ``I-X`` 起头。
               漏掉它时模型会在没有 ``B-`` 前缀的情况下直接输出 ``I-TASK``，
               实测表现为未登录人名被整段标成 ``I-TASK``（「谢文轩，投标文件
               由你牵头」把「谢文轩」标为任务）；``decode_bio`` 虽能容错降级，
               但那属于「先产出非法序列再补救」，会把本可判对的实体判错；
            3. ``end_transitions[t]``：任何标签都可以收尾，显式置零以表明
               「此处有意不加约束」，避免后人误以为是漏初始化。
            """
            torch = _require_torch()
            with torch.no_grad():
                # 1) 位置间转移
                self.transitions.fill_(-1e4)
                for src, src_tag in enumerate(BIO_TAGS):
                    for dst, dst_tag in enumerate(BIO_TAGS):
                        src_entity, _ = _BIO_TAG_UTIL(src_tag)
                        dst_entity, dst_is_begin = _BIO_TAG_UTIL(dst_tag)
                        if dst_tag == "O":
                            self.transitions[src][dst] = 0.0
                        elif dst_is_begin:
                            # B-X 可以由任何非 X 的标签转移而来
                            self.transitions[src][dst] = 0.0 if src_entity != dst_entity else -1.0
                        else:
                            # I-X 只能来自 B-X 或 I-X
                            self.transitions[src][dst] = 0.0 if src_entity == dst_entity else -1e4
                # 2) 句首约束：O / B-X 合法，I-X 非法
                for tag, index in LABEL2ID.items():
                    entity, is_begin = _BIO_TAG_UTIL(tag)
                    self.start_transitions[index] = (
                        -1e4 if (entity is not None and not is_begin) else 0.0
                    )
                # 3) 句尾不做约束（任何合法标签都可作为序列末尾）
                self.end_transitions.fill_(0.0)

        def _emissions(self, input_ids, mask):
            emb = self.dropout(self.embedding(input_ids))
            out, _ = self.lstm(emb)
            out = self.dropout(out)
            return self.hidden2tag(out), mask

        def _score(self, emissions, tags, mask):
            """给定标签序列的对数似然分子（含转移与发射分数）。"""
            torch = _require_torch()
            batch, seq_len, num_labels = emissions.shape
            score = self.start_transitions[tags[:, 0]]
            score = score + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
            for i in range(1, seq_len):
                prev, cur = tags[:, i - 1], tags[:, i]
                trans = self.transitions[prev, cur]
                emit = emissions[:, i].gather(1, cur.unsqueeze(1)).squeeze(1)
                score = score + (trans + emit) * mask[:, i]
            lengths = mask.sum(dim=1).long() - 1
            end_idx = lengths.clamp(min=0)
            last_tags = tags.gather(1, end_idx.unsqueeze(1)).squeeze(1)
            score = score + self.end_transitions[last_tags]
            return score

        def _log_normalizer(self, emissions, mask):
            """前向算法计算的配分函数 log Z。

            实现要点（三处都是 CRF 最容易写错的地方，均已用暴力枚举校验）：

            1. **递推维度的方向**。转移矩阵按 ``[prev][cur]`` 布局，所以
               ``alpha`` 要在 prev 维展开、``emissions[i]`` 要在 cur 维展开，
               再对 **prev 维** 求 ``logsumexp``；写反了会变成「对后继求和」，
               结果与真实 log Z 无关，训练时表现为 loss 持续为负。
            2. **填充位置必须保持 alpha 不变，而不是置零**。置零会把
               ``logsumexp(全零向量) = log(num_labels)`` 的虚假质量注入后续
               递推，使 log Z 系统性偏大、NLL 偏大，模型学不动。
            3. **句尾要取「真实最后一位」的整条 alpha 向量**，再叠加
               ``end_transitions`` 后对标签维求和。若先用 ``gather`` 把每条
               样本压成单个标量，那么随后的 ``end_transitions`` 广播会退化成
               「给每个标签都加上同一分数」，句尾转移失去区分度、log Z 偏大。
            """
            torch = _require_torch()
            batch, seq_len, num_labels = emissions.shape
            alpha = self.start_transitions + emissions[:, 0]
            for i in range(1, seq_len):
                # 布局：scores[b][prev][cur] = alpha[prev] + T[prev][cur] + emit[cur]
                # alpha 需在第 1 维（prev）展开，emit 需在第 2 维（cur）展开；
                # 对 dim=1 求 logsumexp 即「对所有前驱求和」，得到新的 alpha[cur]。
                prev_alpha = alpha.unsqueeze(2)                      # (B,L,1)
                cur_emit = emissions[:, i].unsqueeze(1)              # (B,1,L)
                trans = self.transitions.unsqueeze(0)                # (1,L,L)
                scores = prev_alpha + trans + cur_emit               # (B,L,L) = [prev][cur]
                new_alpha = torch.logsumexp(scores, dim=1)           # (B,L) 按 cur 索引
                keep = mask[:, i].unsqueeze(1).bool()
                alpha = torch.where(keep, new_alpha, alpha)
            # 句尾取每条样本的「整条」alpha（形状 (B,L)）再叠加句尾转移。
            # 这里不需要按 length 再取一次行：递推过程中 ``torch.where`` 已经把
            # 填充位置原地保持为前一时刻的 alpha，所以循环结束后 ``alpha[b]``
            # 本身就是第 ``lengths[b]`` 个真实位置上的向量。
            #
            # 两个看起来对、实际都错的写法必须避开：
            #   - ``gather(1, lengths.view(-1, 1))``：只取到 1 列，标签维被压掉，
            #     之后 ``+ end_transitions`` 会退化成「所有标签加同一分数」；
            #   - ``gather(1, index.expand(-1, L))``：``expand`` 只改 strides
            #     不改取值，取到的仍是同一个标量，同样丢标签维。
            final_alpha = alpha + self.end_transitions                  # (B,L) 逐标签相加
            return torch.logsumexp(final_alpha, dim=1)                  # (B,)

        def neg_log_likelihood(self, input_ids, tags, mask):
            emissions, mask = self._emissions(input_ids, mask)
            numerator = self._score(emissions, tags, mask)
            denominator = self._log_normalizer(emissions, mask)
            return (denominator - numerator).mean()

        def decode(self, input_ids, mask):
            """维特比解码，返回每个样本的标签编号列表。

            与 :meth:`_log_normalizer` 同源的维度陷阱：转移矩阵应按
            ``[prev][cur]`` 布局，因此对 **dim=0（prev）** 取 max 并回传
            前驱指针；写成对 dim=1 取 max 会得到「对后继取最优」的错误
            路径（且 history 无法回溯）。已用暴力枚举校验一致。
            """
            torch = _require_torch()
            emissions, mask = self._emissions(input_ids, mask)
            batch, seq_len, num_labels = emissions.shape
            paths: list[list[int]] = []
            for b in range(batch):
                length = int(mask[b].sum().item())
                length = max(length, 1)
                score = self.start_transitions + emissions[b, 0]
                history: list = []
                for i in range(1, length):
                    # scores[prev][cur] = score[prev] + T[prev][cur]
                    scores = score.unsqueeze(1) + self.transitions
                    best_score, best_prev = scores.max(dim=0)   # 对 prev 取最优 → 索引为 cur
                    score = best_score + emissions[b, i]
                    history.append(best_prev)
                score = score + self.end_transitions
                best_last = int(score.argmax().item())
                best_path_list = [best_last]
                for hist in reversed(history):
                    best_last = int(hist[best_last].item())
                    best_path_list.append(best_last)
                best_path_list.reverse()
                paths.append(best_path_list)
            return paths

    return BiLstmCrf(config)


def _BIO_TAG_UTIL(tag: str) -> tuple[str | None, bool]:
    """把 ``B-TASK`` 解析为 ``("TASK", True)``；``O`` 返回 ``(None, False)``。

    注意：模型内部的 ``BiLstmCrf`` 有一个同名方法，方法体内直接写
    ``_split_tag(...)`` 会解析成**方法自身**（类作用域优先于模块作用域），
    导致非法转移约束静默失效。故此处刻意用一个不易重名的私有名，
    并在 :meth:`BiLstmCrf._init_transitions` 中显式引用它。
    """
    if tag == "O":
        return None, False
    prefix, _, entity = tag.partition("-")
    return (entity or None), prefix == "B"


# ---------------------------------------------------------------------------
# 推理封装
# ---------------------------------------------------------------------------

@dataclass
class ExtractedElements:
    """一条文本的抽取结果。"""

    text: str
    span_pairs: list[Span] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    @property
    def elements(self) -> dict[str, str]:
        return spans_to_elements(self.text, self.span_pairs)


class BioTagger:
    """已训练模型的推理封装：加载权重 → 编码 → 维特比解码 → 三要素。"""

    def __init__(self, network, vocab: Vocab, config: ModelConfig, device: str = "cpu"):
        self.network = network
        self.vocab = vocab
        self.config = config
        self.device = device

    @classmethod
    def load(cls, directory: str | Path) -> "BioTagger":
        """从目录加载模型（``model.pt`` + ``vocab.json`` + 结构配置）。"""
        torch = _require_torch()
        d = Path(directory)
        model_path = d / MODEL_FILE
        vocab_path = d / VOCAB_FILE
        if not model_path.exists() or not vocab_path.exists():
            raise ModelUnavailable(f"模型文件缺失：{model_path} 或 {vocab_path}")

        payload = torch.load(model_path, map_location="cpu", weights_only=False)
        config = ModelConfig.from_json(payload["config"])
        vocab = Vocab.from_json(json.loads(vocab_path.read_text(encoding="utf-8")))
        network = _build_network(config)
        network.load_state_dict(payload["state_dict"])
        network.eval()
        return cls(network, vocab, config)

    def predict(self, texts: list[str] | str) -> list[ExtractedElements]:
        """对一批文本执行抽取。"""
        torch = _require_torch()
        single = isinstance(texts, str)
        batch_texts = [texts] if single else list(texts)
        if not batch_texts:
            return []

        max_len = self.config.max_len
        encoded = [self.vocab.encode(t)[:max_len] for t in batch_texts]
        width = max(len(e) for e in encoded)
        input_ids = torch.zeros((len(encoded), width), dtype=torch.long)
        mask = torch.zeros((len(encoded), width), dtype=torch.float)
        for i, ids in enumerate(encoded):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, :len(ids)] = 1.0

        with torch.no_grad():
            paths = self.network.decode(input_ids, mask)

        results: list[ExtractedElements] = []
        for text, path in zip(batch_texts, paths):
            tags = [ID2LABEL.get(i, "O") for i in path]
            results.append(ExtractedElements(
                text=text,
                span_pairs=decode_bio(tags),
                tags=tags,
            ))
        return results

    def save(self, directory: str | Path) -> Path:
        """保存模型到目录。"""
        torch = _require_torch()
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": self.network.state_dict(), "config": self.config.to_json()},
            d / MODEL_FILE,
        )
        (d / VOCAB_FILE).write_text(
            json.dumps(self.vocab.to_json(), ensure_ascii=False), encoding="utf-8",
        )
        return d


def default_model_dir() -> Path:
    """默认模型目录（``data/bio_extractor``）。"""
    from ..config import DATA_DIR

    return DATA_DIR / MODEL_DIR_NAME


def model_available(directory: str | Path | None = None) -> tuple[bool, str]:
    """检查模型可用性，返回 ``(是否可用, 说明)``。供界面与配置摘要展示。"""
    if not torch_available():
        return False, "未安装 torch（pip install torch --index-url https://download.pytorch.org/whl/cpu）"
    d = Path(directory) if directory else default_model_dir()
    if not (d / MODEL_FILE).exists():
        return False, f"未找到模型文件 {d / MODEL_FILE}，请先运行训练脚本"
    try:
        BioTagger.load(d)
        return True, f"模型就绪（{d}）"
    except Exception as error:  # pragma: no cover
        return False, f"模型加载失败：{error}"


def load_tagger(directory: str | Path | None = None) -> BioTagger | None:
    """尽力加载模型；不可用时返回 None（不抛错，供可降级调用）。"""
    ok, _ = model_available(directory)
    if not ok:
        return None
    return BioTagger.load(directory or default_model_dir())


__all__ = [
    "MODEL_DIR_NAME",
    "MODEL_FILE",
    "VOCAB_FILE",
    "PAD",
    "UNK",
    "UNK_HAN",
    "UNK_DIGIT",
    "UNK_ALPHA",
    "UNK_SPACE",
    "UNK_PUNCT",
    "SPECIAL_TOKENS",
    "DEFAULT_EMBED_DIM",
    "DEFAULT_HIDDEN_DIM",
    "DEFAULT_DROPOUT",
    "ModelUnavailable",
    "ModelConfig",
    "Vocab",
    "BioTagger",
    "ExtractedElements",
    "torch_available",
    "model_available",
    "load_tagger",
    "default_model_dir",
    "build_tag_sequence",
    "ELEMENT_ENTITY_TYPES",
]
