"""决策要素抽取模型 — 训练、评测与模型卡。

对应开题报告「研究方法（3）… 以精确率、召回率与 F1 值评价效果」与
「可行性分析 … 拟先以公开语料完成模型预训练与流程验证，再以小规模人工
标注数据做领域适配，控制标注成本」。

两条使用路径
------------
1. **流程验证 / 冷启动**（默认）::

       python -m meeting_butler.annotation.train --seed

   用标注规范合成的种子语料训练，验证「标注 → 训练 → 评测 → 推理」全链路
   可跑通，产出可用的模型文件。

2. **领域适配**（真实语料就绪后）::

       python -m meeting_butler.annotation.train --corpus data/decision_corpus.jsonl

   加载真实人工标注语料训练，覆盖种子模型。

评测口径
--------
严格按**实体级**（exact span match）计算精确率 / 召回率 / F1：只有当模型
预测的 ``(start, end, entity)`` 与金标完全一致才计为命中。不做「部分匹配
算半分」的宽松口径——松口径会让指标虚高，无法反映报告里承诺的抽取质量。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .corpus import (
    build_seed_corpus,
    default_corpus_path,
    load_corpus,
    save_corpus,
    split_corpus,
)
from .design import (
    ELEMENT_ENTITY_TYPES,
    ID2LABEL,
    LABEL2ID,
    TaggedSample,
    decode_bio,
    entity_counts,
)
from .model import (
    DEFAULT_DROPOUT,
    DEFAULT_EMBED_DIM,
    DEFAULT_HIDDEN_DIM,
    BioTagger,
    ModelConfig,
    ModelUnavailable,
    Vocab,
    _build_network,
    _require_torch,
    default_model_dir,
    torch_available,
)


# ---------------------------------------------------------------------------
# 评测
# ---------------------------------------------------------------------------

@dataclass
class EntityScore:
    """单次评测的实体级混淆统计与派生指标。"""

    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    gold_total: int = 0
    pred_total: int = 0
    per_type: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def precision(self) -> float:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "tp": self.true_positive,
            "fp": self.false_positive,
            "fn": self.false_negative,
            "gold_total": self.gold_total,
            "pred_total": self.pred_total,
            "per_type": self.per_type,
        }


def evaluate_spans(
    gold_samples: list[TaggedSample],
    pred_tags: list[list[str]],
) -> EntityScore:
    """按实体级精确匹配计算 P/R/F1（含分类型明细）。"""
    score = EntityScore()
    for etype in ELEMENT_ENTITY_TYPES:
        score.per_type[etype] = {"tp": 0, "fp": 0, "fn": 0}

    for sample, pred in zip(gold_samples, pred_tags):
        gold_set = {(s.start, s.end, s.entity) for s in sample.spans}
        pred_set = {(s.start, s.end, s.entity) for s in decode_bio(pred)}

        tp = gold_set & pred_set
        fp = pred_set - gold_set
        fn = gold_set - pred_set

        score.true_positive += len(tp)
        score.false_positive += len(fp)
        score.false_negative += len(fn)
        score.gold_total += len(gold_set)
        score.pred_total += len(pred_set)

        for _, _, etype in tp:
            score.per_type[etype]["tp"] += 1
        for _, _, etype in fp:
            score.per_type[etype]["fp"] += 1
        for _, _, etype in fn:
            score.per_type[etype]["fn"] += 1
    return score


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """训练超参。"""

    epochs: int = 30
    batch_size: int = 16
    lr: float = 3e-3
    embed_dim: int = DEFAULT_EMBED_DIM
    hidden_dim: int = DEFAULT_HIDDEN_DIM
    dropout: float = DEFAULT_DROPOUT
    max_len: int = 128
    seed: int = 42
    device: str = "cpu"
    #: 训练期把已知字符替换为「同类未登录标记」的概率。
    #:
    #: 词表由训练语料自身字符构成，不做这一步的话训练集里一个未登录字都没有，
    #: 未登录标记的向量拿不到梯度，模型对生僻人名（三字全不在词表内）的输出
    #: 完全随机。0.12 是在「足以让模型见过未登录字」与「不破坏字面信息」之间
    #: 取的折中：约每 8 个字替换 1 个，实体关键词仍能辨认。
    unk_prob: float = 0.12


def _pad_batch(
    samples: list[TaggedSample],
    vocab: Vocab,
    max_len: int,
    *,
    unk_prob: float = 0.0,
    rng=None,
):
    """把一批样本填充为等长张量，返回 ``(input_ids, tags, mask)``。

    ``unk_prob``/``rng`` 只在训练时传入；评测必须保持 ``unk_prob=0``，
    否则测的是「加了噪声的模型」，指标不可比。
    """
    torch = _require_torch()
    encoded = [vocab.encode(s.text, unk_prob=unk_prob, rng=rng)[:max_len] for s in samples]
    labels = [[LABEL2ID[t] for t in s.tags][:max_len] for s in samples]
    width = max(len(e) for e in encoded)

    input_ids = torch.zeros((len(samples), width), dtype=torch.long)
    tag_ids = torch.zeros((len(samples), width), dtype=torch.long)
    mask = torch.zeros((len(samples), width), dtype=torch.float)
    for i, (ids, labs) in enumerate(zip(encoded, labels)):
        input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        tag_ids[i, :len(labs)] = torch.tensor(labs, dtype=torch.long)
        mask[i, :len(ids)] = 1.0
    return input_ids, tag_ids, mask


def train_model(
    train_samples: list[TaggedSample],
    dev_samples: list[TaggedSample],
    *,
    config: TrainConfig | None = None,
    verbose: bool = True,
) -> tuple[BioTagger, dict]:
    """训练 BiLSTM-CRF 并返回 ``(tagger, 指标历史)``。

    每个 epoch 后在 dev 上评测，保留 dev F1 最高的那一次权重——
    这在中小规模语料上是防止过拟合最经济的手段，也避免把最后一轮
    （可能已经过拟合）当作最终模型。
    """
    if not torch_available():
        raise ModelUnavailable(
            "未安装 torch，无法训练。安装：pip install torch "
            "--index-url https://download.pytorch.org/whl/cpu"
        )
    if not train_samples:
        raise ValueError("训练语料为空，无法训练")

    torch = _require_torch()
    cfg = config or TrainConfig()
    torch.manual_seed(cfg.seed)

    vocab = Vocab.build(train_samples)
    model_cfg = ModelConfig(
        vocab_size=vocab.size,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        max_len=cfg.max_len,
    )
    network = _build_network(model_cfg)
    network.to(cfg.device)
    optimizer = torch.optim.Adam(network.parameters(), lr=cfg.lr)

    history: list[dict] = []
    best_f1 = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, cfg.epochs + 1):
        network.train()
        order = list(range(len(train_samples)))
        torch.manual_seed(cfg.seed + epoch)
        perm = torch.randperm(len(order)).tolist()
        # 每个 epoch 用独立且可复现的随机源做未登录替换增强
        augment_rng = random.Random(cfg.seed * 1000 + epoch)
        total_loss = 0.0
        batches = 0

        for start in range(0, len(order), cfg.batch_size):
            idx = [order[i] for i in perm[start:start + cfg.batch_size]]
            batch = [train_samples[i] for i in idx]
            input_ids, tag_ids, mask = _pad_batch(
                batch, vocab, cfg.max_len, unk_prob=cfg.unk_prob, rng=augment_rng,
            )
            input_ids, tag_ids, mask = input_ids.to(cfg.device), tag_ids.to(cfg.device), mask.to(cfg.device)

            network.zero_grad()
            loss = network.neg_log_likelihood(input_ids, tag_ids, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1

        avg_loss = total_loss / batches if batches else 0.0

        # dev 评测：早停依据
        dev_f1 = 0.0
        if dev_samples:
            network.eval()
            with torch.no_grad():
                preds = []
                for start in range(0, len(dev_samples), cfg.batch_size):
                    batch = dev_samples[start:start + cfg.batch_size]
                    input_ids, _, mask = _pad_batch(batch, vocab, cfg.max_len)
                    input_ids, mask = input_ids.to(cfg.device), mask.to(cfg.device)
                    paths = network.decode(input_ids, mask)
                    preds.extend([[ID2LABEL.get(i, "O") for i in p] for p in paths])
            dev_score = evaluate_spans(dev_samples, preds)
            dev_f1 = dev_score.f1
            if dev_f1 > best_f1:
                best_f1 = dev_f1
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}

        history.append({
            "epoch": epoch,
            "loss": round(avg_loss, 4),
            "dev_f1": round(dev_f1, 4),
        })
        if verbose:
            print(f"  epoch {epoch:>3}/{cfg.epochs}  loss={avg_loss:.4f}  dev_f1={dev_f1:.4f}")

    if best_state is not None:
        network.load_state_dict(best_state)
    network.eval()

    tagger = BioTagger(network, vocab, model_cfg, device=cfg.device)
    summary = {
        "epochs": cfg.epochs,
        "best_epoch": best_epoch,
        "best_dev_f1": round(best_f1, 4) if best_f1 >= 0 else 0.0,
        "train_size": len(train_samples),
        "dev_size": len(dev_samples),
        "vocab_size": vocab.size,
        "unk_prob": cfg.unk_prob,
        "history": history,
    }
    return tagger, summary


# ---------------------------------------------------------------------------
# 模型卡
# ---------------------------------------------------------------------------

def write_model_card(
    directory: Path,
    *,
    summary: dict,
    test_score: EntityScore | None,
    corpus_stats: dict,
    source: str,
) -> Path:
    """生成模型卡（训练配置、语料规模、评测结果的完整记录）。"""
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "char-level BiLSTM-CRF",
        "labels": list(LABEL2ID.keys()),
        "corpus_source": source,
        "corpus_statistics": corpus_stats,
        "training": {k: v for k, v in summary.items() if k != "history"},
        "training_history": summary.get("history", []),
        "test_metrics": test_score.to_dict() if test_score else None,
        "note": (
            "entity 级严格匹配（exact span match）口径；"
            "种子语料由标注规范合成，用于流程验证，领域适配需替换为人工标注语料。"
            "训练期按 unk_prob 把已知字符替换为同类未登录标记，使模型见过生僻字与"
            "未登录人名；评测不启用该增强，指标与线上推理一致。"
        ),
    }
    path = directory / "model_card.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="决策要素抽取模型 — BIO 标注语料训练与评测",
    )
    parser.add_argument("--corpus", type=str, default=None, help="语料 JSONL 路径")
    parser.add_argument("--seed", action="store_true", help="使用合成种子语料（默认行为）")
    parser.add_argument(
        "--rebuild-corpus", action="store_true",
        help="忽略已存在的语料文件，按当前生成器重新合成（改过模板后必用）",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--out", type=str, default=None, help="模型输出目录")
    parser.add_argument("--seed-count", type=int, default=400, help="合成语料条数")
    parser.add_argument(
        "--unk-prob", type=float, default=0.12,
        help="训练期未登录替换增强概率（0 表示关闭；评测恒不启用）",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if not torch_available():
        print("[错误] 未安装 torch。安装命令：")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cpu")
        return 2

    # 1) 取语料
    if args.corpus:
        corpus_path = Path(args.corpus)
        samples = load_corpus(corpus_path)
        if not samples:
            print(f"[错误] 语料为空或不存在：{corpus_path}")
            return 2
        source = f"人工标注语料 {corpus_path}"
    else:
        corpus_path = default_corpus_path()
        samples = [] if args.rebuild_corpus else load_corpus(corpus_path)
        if not samples:
            if not args.quiet:
                reason = "按要求重建" if args.rebuild_corpus else f"未找到语料 {corpus_path}"
                print(f"[信息] {reason}，合成种子语料 {args.seed_count} 条…")
            samples = build_seed_corpus(args.seed_count)
            save_corpus(samples, corpus_path)
        source = f"合成种子语料 {corpus_path}"

    from .corpus import corpus_statistics

    stats = corpus_statistics(samples)
    train, dev, test = split_corpus(samples)
    if not args.quiet:
        print(f"[语料] {source}")
        print(f"  样本 {stats['samples']} 条 / {stats['chars']} 字 / 实体 {stats['entity_total']} 个")
        print(f"  实体分布 {stats['entities']}")
        print(f"  划分 train={len(train)} dev={len(dev)} test={len(test)}")

    # 2) 训练
    if not args.quiet:
        print(f"\n[训练] 字符级 BiLSTM-CRF，{args.epochs} epochs…")
    started = time.time()
    tagger, summary = train_model(
        train, dev,
        config=TrainConfig(
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            unk_prob=args.unk_prob,
        ),
        verbose=not args.quiet,
    )
    elapsed = time.time() - started

    # 3) 测试集评测
    torch = _require_torch()
    test_score: EntityScore | None = None
    if test:
        with torch.no_grad():
            preds = []
            for start in range(0, len(test), args.batch_size):
                batch = test[start:start + args.batch_size]
                input_ids, _, mask = _pad_batch(batch, tagger.vocab, tagger.config.max_len)
                paths = tagger.network.decode(input_ids, mask)
                preds.extend([[ID2LABEL.get(i, "O") for i in p] for p in paths])
        test_score = evaluate_spans(test, preds)

    # 4) 落盘
    out_dir = Path(args.out) if args.out else default_model_dir()
    tagger.save(out_dir)
    card = write_model_card(
        out_dir, summary=summary, test_score=test_score,
        corpus_stats=stats, source=source,
    )

    if not args.quiet:
        print(f"\n[完成] 用时 {elapsed:.1f}s，最优 dev F1 = {summary['best_dev_f1']:.4f}（epoch {summary['best_epoch']}）")
        if test_score:
            print(f"[测试集] P={test_score.precision:.4f}  R={test_score.recall:.4f}  F1={test_score.f1:.4f}")
            for etype, conf in test_score.per_type.items():
                tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
                p = tp / (tp + fp) if (tp + fp) else 0.0
                r = tp / (tp + fn) if (tp + fn) else 0.0
                f1 = 2 * p * r / (p + r) if (p + r) else 0.0
                print(f"    {etype:<7} P={p:.3f} R={r:.3f} F1={f1:.3f}  (tp={tp} fp={fp} fn={fn})")
        print(f"[产物] {out_dir}")
        print(f"       模型卡 {card.name}")
    else:
        result = {"dev_f1": summary["best_dev_f1"], "model_dir": str(out_dir)}
        if test_score:
            result.update({
                "test_precision": round(test_score.precision, 4),
                "test_recall": round(test_score.recall, 4),
                "test_f1": round(test_score.f1, 4),
            })
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
