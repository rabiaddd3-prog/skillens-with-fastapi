"""Runs the adaptation and cross-validation experiments one after another (single GPU).

1. DistilBERT with LoRA (PEFT), seed 42, selected on validation  -> checkpoints/distilbert_lora
2. 5-fold cross-validation over train + validation (the test split is not used) for
   BiLSTM, DistilBERT (full fine-tuning) and DistilBERT + LoRA, with a fixed number of epochs
   (each model's selected epoch in its main run) and the last epoch kept.
   Held-out scores go to checkpoints/cv/<model>_f<k>/best_val_scores.json; weights are deleted
   after each fold to save disk space.
Then: python scripts/aggregate_cv.py

Usage: python scripts/run_cv.py [--folds 5] [--skip-lora-main]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--folds", type=int, default=5)
p.add_argument("--models", default="bilstm,distilbert,lora")
args = p.parse_args()


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, check=True)
    print(f"<< done in {time.time() - t0:.0f}s", flush=True)


lora_main = ROOT / "checkpoints" / "distilbert_lora"
if not (lora_main / "weights.pt").exists():
    run(["scripts/train_distilbert.py", "--lora", "8", "--lr", "5e-4", "--epochs", "15", "--patience", "3",
         "--out", str(lora_main.relative_to(ROOT))])


def best_epoch(folder: str) -> int:
    return json.loads((ROOT / "checkpoints" / folder / "best_val_scores.json").read_text())["epoch"]


plans = {
    "bilstm": (["scripts/train_bilstm.py"], best_epoch("bilstm")),
    "distilbert": (["scripts/train_distilbert.py"], best_epoch("distilbert")),
    "lora": (["scripts/train_distilbert.py", "--lora", "8", "--lr", "5e-4"], best_epoch("distilbert_lora")),
}
for name in args.models.split(","):
    base, epochs = plans[name]
    for k in range(args.folds):
        out = ROOT / "checkpoints" / "cv" / f"{name}_f{k}"
        if (out / "best_val_scores.json").exists() and json.loads((out / "best_val_scores.json").read_text())["epoch"] == epochs:
            continue
        run([*base, "--cv-fold", str(k), "--cv-folds", str(args.folds), "--epochs", str(epochs),
             "--out", str(out.relative_to(ROOT))])
        for f in ("weights.pt", "model.pt"):
            (out / f).unlink(missing_ok=True)
print("all cross-validation runs finished", flush=True)
