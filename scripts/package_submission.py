"""Collect the NLP course deliverables into one folder.

  01_Report/        report PDF + LaTeX sources (Overleaf-ready, with llncs.cls / splncs04.bst)
  02_Simulation/    Colab notebook + all .py source code (git archive of HEAD) + run guide
  03_Demo/          how to run the demo on Google Colab (link + steps)
  04_Presentation/  slides PDF + LaTeX source
  05_Results/       measured result files and figures
  Dataset.txt       dataset name and link

Usage: python scripts/package_submission.py "C:/Users/.../Desktop/nlp teslim edilecek belgeler"
Build the report and slides first (pdflatex/bibtex). Commit before running: the code archive is HEAD.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = Path(sys.argv[1])
REPO = "rabiaddd3-prog/skillens-with-fastapi"
BRANCH = "nlp"
LNCS = [Path.home() / "AppData/Local/Programs/MiKTeX/tex/latex/llncs/llncs.cls",
        Path.home() / "AppData/Local/Programs/MiKTeX/bibtex/bst/llncs/splncs04.bst"]


def zip_dir(zip_path: Path, base: Path, files):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f, arc in files:
            z.write(f, arc)


DEST.mkdir(parents=True, exist_ok=True)
for sub in ("01_Report", "02_Simulation", "03_Demo", "04_Presentation", "05_Results"):
    (DEST / sub).mkdir(exist_ok=True)

# 01 report
rep = ROOT / "docs" / "report"
shutil.copy2(rep / "main.pdf", DEST / "01_Report" / "SkillLens_Report.pdf")
files = [(rep / n, n) for n in ("main.tex", "numbers.tex", "pipeline.tex", "architecture.tex", "pseudocode.tex",
                                "references.bib")]
files += [(f, f"figures/{f.name}") for f in sorted((rep / "figures").iterdir()) if f.suffix in (".pdf", ".png")]
files += [(f, f"tables/{f.name}") for f in sorted((rep / "tables").glob("*.tex"))]
files += [(p, p.name) for p in LNCS if p.exists()]
zip_dir(DEST / "01_Report" / "SkillLens_Report_LaTeX.zip", rep, files)

# 02 simulation files: notebook + source code of HEAD
shutil.copy2(ROOT / "notebooks" / "SkillLens_Colab.ipynb", DEST / "02_Simulation" / "SkillLens_Colab.ipynb")
shutil.copy2(ROOT / "notebooks" / "SkillLens_Colab_with_outputs.ipynb",
             DEST / "02_Simulation" / "SkillLens_Colab_with_outputs.ipynb")
subprocess.run(["git", "archive", "--format=zip", "--prefix=SkillLens/", "-o",
                str(DEST / "02_Simulation" / "SkillLens_source_code.zip"), "HEAD"], cwd=ROOT, check=True)
(DEST / "02_Simulation" / "HOW_TO_RUN.md").write_text(f"""# Simulation files

* `SkillLens_Colab.ipynb`: the whole pipeline on Google Colab (setup, SkillSpan, training of BiLSTM,
  DistilBERT full fine-tuning and DistilBERT + LoRA, test evaluation, confusion matrix / ROC / pruning,
  5-fold cross-validation, demo on a new job ad).
* `SkillLens_Colab_with_outputs.ipynb`: the same notebook after a full "Run all" on a Colab T4 GPU
  (QUICK=True, about 10 minutes), saved with every output and plot. Open it to see the results
  without running anything. QUICK uses fewer epochs, so its scores are slightly below the report's.
* `SkillLens_source_code.zip`: all Python code (`core/`, `scripts/`, `api/`, `tests/`) and data files.

Main scripts (run from the project folder):

| Step | Command |
|---|---|
| Train BiLSTM | `python scripts/train_bilstm.py --out checkpoints/bilstm` |
| Train BiLSTM + char + CRF | `python scripts/train_bilstm.py --char-dim 25 --crf --out checkpoints/bilstm_crf` |
| Fine-tune DistilBERT (full) | `python scripts/train_distilbert.py --out checkpoints/distilbert` |
| DistilBERT + LoRA (PEFT) | `python scripts/train_distilbert.py --lora 8 --lr 5e-4 --epochs 15 --out checkpoints/distilbert_lora` |
| Test evaluation (P/R/F1, latency, errors) | `python scripts/evaluate.py --out results` |
| Confusion matrix, ROC, token accuracy | `python scripts/analyze_tokens.py --skip-pruning` |
| Magnitude pruning | `python scripts/analyze_tokens.py --only-pruning` |
| 5-fold cross-validation | `python scripts/run_cv.py` then `python scripts/aggregate_cv.py` |
| Three seeds | `python scripts/run_seeds.py` then `python scripts/aggregate_seeds.py` |

Repository: https://github.com/{REPO}/tree/{BRANCH}
""", encoding="utf-8")

# 03 demo
colab = f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/notebooks/SkillLens_Colab.ipynb"
(DEST / "03_Demo" / "DEMO_on_Google_Colab.md").write_text(f"""# Demo: running the code on Google Colab

**Open in Colab:** {colab}

1. Runtime -> Change runtime type -> **T4 GPU**.
2. Runtime -> **Run all**. With `QUICK = True` the short run takes about 20-30 minutes; set
   `QUICK = False` for the settings used in the report.
3. The notebook shows, in order: dataset statistics, training logs and trained-parameter counts
   (full fine-tuning vs LoRA), the test table (precision / recall / F1 / latency), confusion matrices,
   ROC curves, the pruning curve, the 5-fold cross-validation plot, and the model reading a new job ad.
4. For the results presentation use the figures in `05_Results/figures` and the slides.
""", encoding="utf-8")

# 04 presentation
sl = ROOT / "docs" / "slides"
rp = ROOT / "docs" / "report"
shutil.copy2(sl / "slides.pdf", DEST / "04_Presentation" / "SkillLens_Presentation.pdf")
zip_dir(DEST / "04_Presentation" / "SkillLens_Presentation_LaTeX.zip", sl,
        [(sl / "slides.tex", "slides/slides.tex")]
        + [(f, f"slides/figures/{f.name}") for f in sorted((sl / "figures").glob("*.png"))]
        # the slides read numbers, tables, the pipeline diagram and the plots from ../report
        + [(rp / "numbers.tex", "report/numbers.tex"), (rp / "pipeline.tex", "report/pipeline.tex")]
        + [(f, f"report/tables/{f.name}") for f in sorted((rp / "tables").glob("*.tex"))]
        + [(f, f"report/figures/{f.name}") for f in sorted((rp / "figures").glob("*.pdf"))])

# 05 results
res = DEST / "05_Results"
(res / "figures").mkdir(exist_ok=True)
for n in ("test_metrics.json", "comparison.csv", "seed_summary.json", "crf_seed_summary.json", "cv_summary.json",
          "token_analysis.json", "adaptation.json", "pruning.json", "by_source.csv", "published_results.json"):
    if (ROOT / "results" / n).exists():
        shutil.copy2(ROOT / "results" / n, res / n)
for f in (rep / "figures").glob("*.png"):
    shutil.copy2(f, res / "figures" / f.name)

(DEST / "Dataset.txt").write_text(
    "Dataset: SkillSpan (Zhang, Jensen, Sonniks, Plank, NAACL 2022) - English job postings with Skill and Knowledge "
    "span annotations; public HOUSE and TECH splits.\n"
    "Link: https://huggingface.co/datasets/jjzha/skillspan\n"
    "Original repository: https://github.com/kris927b/SkillSpan\n"
    "Paper: https://aclanthology.org/2022.naacl-main.366/\n", encoding="utf-8")
print("written", DEST)
for p in sorted(DEST.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(DEST)}  ({p.stat().st_size / 1024:.0f} KB)")
