"""Token-level analysis on the SkillSpan TEST split: accuracy, confusion matrices, ROC/AUC, and pruning.

For every word the models give a probability for O, B and I in each head (Skill, Knowledge).
- Accuracy: share of words whose predicted tag equals the gold tag (per head and overall);
  also the accuracy on words that are inside a gold span (O dominates the plain accuracy).
- Confusion matrix (gold x predicted, O/B/I) per head and model, row-normalised.
- ROC curve and AUC, one-vs-rest per label, from the predicted probabilities (+ micro-average).
- Magnitude pruning: the fine-tuned DistilBERT with 0..90% of its encoder linear weights set to zero
  (global L1 unstructured pruning, no retraining); entity F1 on validation and test.

Usage: python scripts/analyze_tokens.py [--device cuda|cpu] [--skip-pruning]
Writes results/token_analysis.json, results/adaptation.json, results/pruning.json and docs/report/figures/{confusion,roc,pruning}.*
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402

from core import bilstm, distilbert  # noqa: E402
from core.data import bert_collate, bert_encode, bilstm_collate, load_splits  # noqa: E402
from core.labels import HEADS, ID2LABEL, LABEL2ID, LABELS  # noqa: E402
from core.metrics import entity_scores  # noqa: E402
from core.utils import pick_device, write_json  # noqa: E402

FIG = ROOT / "docs" / "report" / "figures"
COLORS = {"BiLSTM": "#2a78d6", "DistilBERT": "#eb6834", "DistilBERT-LoRA": "#1baf7a"}
LABEL_COLORS = {"O": "#52514e", "B": "#2a78d6", "I": "#eb6834"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


@torch.no_grad()
def bilstm_probs(model, vocab, sentences, device, bs=64):
    """{head: [array (n_words, 3)]} softmax over O/B/I per word."""
    model.eval()
    out = {h: [] for h in HEADS}
    for i in range(0, len(sentences), bs):
        chunk = sentences[i:i + bs]
        batch = bilstm_collate([{"input_ids": vocab.encode(s) or [0]} for s in chunk])
        char_ids = None
        if model.config.char_dim > 0:
            from core.bilstm import add_char_ids
            char_ids = add_char_ids(batch, [model.encode_chars(s or ["?"]) for s in chunk])["char_ids"].to(device)
        logits = model(batch["input_ids"].to(device), batch["mask"].to(device), char_ids)["logits"]
        for h in HEADS:
            p = torch.softmax(logits[h].float(), -1).cpu().numpy()
            out[h].extend(p[j, :len(s)] for j, s in enumerate(chunk))
    return out


@torch.no_grad()
def bert_probs(model, tokenizer, sentences, device, max_length=512, bs=32):
    """Same as distilbert.predict_tags, but returns the first-subword softmax per word."""
    model.eval()
    feats = []
    for sid, tokens in enumerate(sentences):
        if tokens:
            feats.extend(bert_encode({"tokens": tokens}, tokenizer, max_length=max_length, sentence_id=sid))
    per_feat = {h: [] for h in HEADS}
    for i in range(0, len(feats), bs):
        chunk = feats[i:i + bs]
        batch = bert_collate(chunk, tokenizer.pad_token_id)
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))["logits"]
        for h in HEADS:
            p = torch.softmax(logits[h].float(), -1).cpu().numpy()
            for f, row in zip(chunk, p):
                words = np.tile(np.array([1.0, 0.0, 0.0]), (f["num_words"], 1))  # words without subwords: O
                seen = set()
                for pos, wid in enumerate(f["word_ids"]):
                    if wid is not None and wid not in seen:
                        words[wid] = row[pos]
                        seen.add(wid)
                per_feat[h].append(words)
    out = {h: [] for h in HEADS}
    by_sent = {}
    for idx, f in enumerate(feats):
        by_sent.setdefault(f["sentence_id"], []).append(idx)
    for sid, tokens in enumerate(sentences):
        for h in HEADS:
            merged = np.tile(np.array([1.0, 0.0, 0.0]), (len(tokens), 1))
            for j in by_sent.get(sid, []):
                f = feats[j]
                merged[f["word_offset"]: f["word_offset"] + f["num_words"]] = per_feat[h][j]
            out[h].append(merged)
    return out


def tags_from(probs):
    return {h: [[ID2LABEL[int(k)] for k in p.argmax(-1)] for p in probs[h]] for h in HEADS}


def token_metrics(gold, probs):
    res = {}
    for h in HEADS:
        y = np.concatenate([[LABEL2ID[t] for t in s] for s in gold[h]])
        p = np.concatenate(probs[h])
        pred = p.argmax(-1)
        cm = np.zeros((3, 3), dtype=int)
        for g, q in zip(y, pred):
            cm[g, q] += 1
        inside = y != LABEL2ID["O"]
        rocs = {}
        for k, lab in enumerate(LABELS):
            fpr, tpr, _ = roc_curve(y == k, p[:, k])
            rocs[lab] = {"auc": float(auc(fpr, tpr)), "fpr": fpr, "tpr": tpr}
        fpr, tpr, _ = roc_curve(np.eye(3)[y].ravel(), p.ravel())
        rocs["micro"] = {"auc": float(auc(fpr, tpr)), "fpr": fpr, "tpr": tpr}
        res[h] = {"accuracy": float((pred == y).mean()), "accuracy_in_spans": float((pred[inside] == y[inside]).mean()),
                  "n_words": int(len(y)), "confusion": cm.tolist(), "roc": rocs}
    all_y = np.concatenate([np.concatenate([[LABEL2ID[t] for t in s] for s in gold[h]]) for h in HEADS])
    all_p = np.concatenate([np.concatenate(probs[h]).argmax(-1) for h in HEADS])
    res["overall_accuracy"] = float((all_y == all_p).mean())
    return res


def plot_confusion(results):
    names = list(results)
    fig, axes = plt.subplots(len(HEADS), len(names), figsize=(3.1 * len(names), 5.6))
    for c, name in enumerate(names):
        for r, h in enumerate(HEADS):
            ax = axes[r][c]
            cm = np.array(results[name][h]["confusion"], dtype=float)
            norm = cm / cm.sum(1, keepdims=True)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.6 else "#0b0b0b")
            ax.set_xticks(range(3), LABELS)
            ax.set_yticks(range(3), LABELS)
            ax.set_title(f"{name} - {h}", fontsize=9)
            if c == 0:
                ax.set_ylabel("gold")
            if r == len(HEADS) - 1:
                ax.set_xlabel("predicted")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"confusion.{ext}", dpi=200)
    plt.close(fig)


def plot_roc(results):
    names = list(results)
    fig, axes = plt.subplots(1, len(HEADS), figsize=(9, 3.6))
    for ax, h in zip(axes, HEADS):
        for name in names:
            for lab, style in (("B", "-"), ("I", "--")):
                r = results[name][h]["roc"][lab]
                ax.plot(r["fpr"], r["tpr"], style, color=COLORS.get(name, "#444"), lw=1.4,
                        label=f"{name} {lab} (AUC {r['auc']:.3f})")
        ax.plot([0, 1], [0, 1], ":", color="#9a9893", lw=1)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlim(0, 1)
        ax.set_title(f"{h}: ROC, one-vs-rest", fontsize=9)
        ax.set_xlabel("false positive rate (linear up to 0.01, log above)")
        ax.set_ylabel("true positive rate")
        ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"roc.{ext}", dpi=200)
    plt.close(fig)


def prune_curve(device, ds, levels=(0.0, 0.3, 0.5, 0.7, 0.9)):
    rows = []
    for level in levels:
        model, tok, meta = distilbert.load_checkpoint(ROOT / "checkpoints" / "distilbert", device)
        linears = [(m, "weight") for m in model.encoder.modules() if isinstance(m, torch.nn.Linear)]
        total = sum(m.weight.numel() for m, _ in linears)
        if level > 0:
            # Global L1 (magnitude) pruning: one threshold over all encoder linear weights. The threshold
            # is computed on the CPU so the GPU does not need a copy of every weight at once.
            mags = torch.cat([m.weight.detach().abs().flatten().float().cpu() for m, _ in linears])
            thr = mags.kthvalue(max(1, int(level * mags.numel()))).values.item()
            del mags
            with torch.no_grad():
                for m, _ in linears:
                    m.weight[m.weight.abs() <= thr] = 0
        zeros = sum(int((m.weight == 0).sum()) for m, _ in linears)
        row = {"amount": level, "sparsity": zeros / total}
        for split in ("validation", "test"):
            gold = {h: ds[split][f"tags_{h}"] for h in HEADS}
            pred = distilbert.predict_tags(model, tok, ds[split]["tokens"], device=device)
            s = entity_scores(gold, pred)
            row[split] = {k: s[k]["f1"] for k in ("overall", "skill", "knowledge")}
        rows.append(row)
        print(f"pruned {level:.0%}: val F1 {row['validation']['overall']:.4f}  test F1 {row['test']['overall']:.4f}", flush=True)
        del model
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = [100 * r["amount"] for r in rows]
    for key, style in (("overall", "-o"), ("skill", "--s"), ("knowledge", ":^")):
        ax.plot(x, [r["test"][key] for r in rows], style, color="#eb6834", lw=1.6, ms=4, label=f"test F1 {key}")
    ax.set_xlabel("encoder linear weights set to zero (%)")
    ax.set_ylabel("entity-level F1")
    ax.set_title("Magnitude pruning of the fine-tuned DistilBERT (no retraining)", fontsize=9)
    ax.legend(fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"pruning.{ext}", dpi=200)
    plt.close(fig)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--skip-pruning", action="store_true")
    p.add_argument("--only-pruning", action="store_true")
    args = p.parse_args()
    device = pick_device(args.device)
    ds = load_splits()
    if args.only_pruning:
        write_json(ROOT / "results" / "pruning.json", prune_curve(device, ds))
        return
    test = ds["test"]
    gold = {h: test[f"tags_{h}"] for h in HEADS}
    sents = test["tokens"]

    probs = {}
    m, v, _ = bilstm.load_checkpoint(ROOT / "checkpoints" / "bilstm", device)
    probs["BiLSTM"] = bilstm_probs(m, v, sents, device)
    for name, folder in (("DistilBERT", "distilbert"), ("DistilBERT-LoRA", "distilbert_lora")):
        if (ROOT / "checkpoints" / folder / "weights.pt").exists():
            m, tok, meta = distilbert.load_checkpoint(ROOT / "checkpoints" / folder, device)
            probs[name] = bert_probs(m, tok, sents, device, meta["max_length"])
    results, summary, entity = {}, {}, {}
    for name, pr in probs.items():
        results[name] = token_metrics(gold, pr)
        ent = entity_scores(gold, tags_from(pr))  # sanity check: argmax of the probabilities = the tags
        entity[name] = ent
        summary[name] = {"entity_f1_overall": ent["overall"]["f1"], "token_accuracy": results[name]["overall_accuracy"],
                         **{h: {k: results[name][h][k] for k in ("accuracy", "accuracy_in_spans", "n_words", "confusion")}
                            | {"auc": {lab: results[name][h]["roc"][lab]["auc"] for lab in (*LABELS, "micro")}}
                            for h in HEADS}}
        print(f"{name:16s} entity F1 {ent['overall']['f1']:.4f}  token acc {results[name]['overall_accuracy']:.4f}  "
              f"AUC skill-B {results[name]['skill']['roc']['B']['auc']:.4f}  knowledge-B "
              f"{results[name]['knowledge']['roc']['B']['auc']:.4f}", flush=True)
    write_json(ROOT / "results" / "token_analysis.json", summary)
    write_json(ROOT / "results" / "adaptation.json", entity)  # entity-level P/R/F1 per model on the test split
    plot_confusion(results)
    plot_roc(results)
    if not args.skip_pruning:
        write_json(ROOT / "results" / "pruning.json", prune_curve(device, ds))
    print("written results/token_analysis.json, results/pruning.json, figures confusion/roc/pruning")


if __name__ == "__main__":
    main()
