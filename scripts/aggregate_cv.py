"""Mean and standard deviation of the 5-fold cross-validation scores (held-out folds of train+validation).

Reads checkpoints/cv/<model>_f<k>/best_val_scores.json (written by scripts/run_cv.py).
Writes results/cv_summary.json, docs/report/tables/cv_scores.tex and docs/report/figures/cv_folds.{pdf,png}.

Usage: python scripts/aggregate_cv.py
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"bilstm": "BiLSTM", "distilbert": "DistilBERT", "lora": "DistilBERT-LoRA"}
COLORS = {"BiLSTM": "#2a78d6", "DistilBERT": "#eb6834", "DistilBERT-LoRA": "#1baf7a"}

summary = {}
for key, name in NAMES.items():
    folds = sorted((ROOT / "checkpoints" / "cv").glob(f"{key}_f*/best_val_scores.json"))
    if not folds:
        continue
    rows = [json.loads(f.read_text()) for f in folds]
    s = {"folds": len(rows), "epochs": rows[0]["epoch"]}
    for scope in ("overall", "skill", "knowledge"):
        for m in ("precision", "recall", "f1"):
            vals = [r[scope][m] for r in rows]
            s[f"{scope}_{m}"] = {"mean": statistics.fmean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                                 "values": vals}
    summary[name] = s
(ROOT / "results" / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

cell = lambda s, k: f"{s[k]['mean']:.3f} $\\pm$ {s[k]['std']:.3f}"  # noqa: E731
rows = [f"{n} & {s['folds']} & {s['epochs']} & {cell(s, 'overall_precision')} & {cell(s, 'overall_recall')} & "
        f"{cell(s, 'overall_f1')} & {cell(s, 'skill_f1')} & {cell(s, 'knowledge_f1')} \\\\" for n, s in summary.items()]
(ROOT / "docs" / "report" / "tables" / "cv_scores.tex").write_text(
    "\\begin{tabular}{l cc ccc cc}\n\\hline\nModel & Folds & Epochs & P & R & F1 & F1 skill & F1 knowledge \\\\\n\\hline\n"
    + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n", encoding="utf-8")

fig, ax = plt.subplots(figsize=(5.6, 3.2))
for i, (n, s) in enumerate(summary.items()):
    vals = s["overall_f1"]["values"]
    ax.scatter([i + (k - 2) * 0.06 for k in range(len(vals))], vals, color=COLORS[n], s=18, zorder=3)
    ax.errorbar(i + 0.32, s["overall_f1"]["mean"], yerr=s["overall_f1"]["std"], fmt="D", color=COLORS[n],
                ms=5, capsize=3, zorder=3)
ax.set_xticks(range(len(summary)), list(summary))
ax.set_ylabel("entity-level F1 (held-out fold)")
ax.set_title("5-fold cross-validation: each dot is one fold; diamond = mean ± std", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e4e3df")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "docs" / "report" / "figures" / f"cv_folds.{ext}", dpi=200)
for n, s in summary.items():
    print(f"{n:16s} F1 {s['overall_f1']['mean']:.4f} ± {s['overall_f1']['std']:.4f}  "
          f"(skill {s['skill_f1']['mean']:.4f}, knowledge {s['knowledge_f1']['mean']:.4f})  folds {s['folds']}")
