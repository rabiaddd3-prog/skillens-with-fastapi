"""Numbers and tables for the report, read only from measured files.

Writes docs/report/numbers.tex (\\newcommand macros used in the text) and LaTeX tables
docs/report/tables/{adaptation,token_metrics,comparison_published}.tex. A missing input gives "??",
so an unfinished experiment is visible in the PDF instead of a made-up number.

Usage: python scripts/report_numbers.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R, C, TAB = ROOT / "results", ROOT / "checkpoints", ROOT / "docs" / "report" / "tables"


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


macros = {}


def m(name, value):
    macros[name] = value


f3 = lambda x: f"{x:.3f}"  # noqa: E731
pm = lambda d: f"{d['mean']:.3f} $\\pm$ {d['std']:.3f}"  # noqa: E731

# ---------------------------------------------------------------- main test run (seed 42)
tm = load(R / "test_metrics.json")
for key, name in (("BL", "BiLSTM"), ("DB", "DistilBERT")):
    s = tm["models"][name]["scores"]
    m(f"{key}f", f3(s["overall"]["f1"]))
    m(f"{key}p", f3(s["overall"]["precision"]))
    m(f"{key}r", f3(s["overall"]["recall"]))
    m(f"{key}skill", f3(s["skill"]["f1"]))
    m(f"{key}know", f3(s["knowledge"]["f1"]))
    m(f"{key}ms", f"{tm['models'][name]['latency']['median_ms']:.1f}")
    m(f"{key}params", f"{tm['models'][name]['parameters'] / 1e6:.1f}M")
m("testsents", f"{tm['test_sentences']:,}")

ss = load(R / "seed_summary.json")["models"]
m("BLseed", pm(ss["BiLSTM"]["overall_f1"]))
m("DBseed", pm(ss["DistilBERT"]["overall_f1"]))
crf = load(R / "crf_seed_summary.json")
m("CRFseed", pm(crf["models"]["BiLSTM-CRF"]["overall_f1"]) if crf else "??")
m("CRFf", f3(crf["models"]["BiLSTM-CRF"]["overall_f1"]["mean"]) if crf else "??")

# ---------------------------------------------------------------- adaptation: full fine-tuning vs LoRA
def run_stats(folder):
    info, hist = load(C / folder / "run_info.json"), load(C / folder / "history.json")
    best = load(C / folder / "best_val_scores.json")
    if not (info and hist and best):
        return None
    return {"trainable": info.get("trainable_parameters", info["parameters"]), "total": info["parameters"],
            "train_min": sum(h["seconds"] for h in hist) / 60, "epochs": len(hist), "best_epoch": best["epoch"],
            "val_f1": best["overall"]["f1"], "peak": info.get("peak_gpu_mib")}


ft, lora = run_stats("distilbert"), run_stats("distilbert_lora")
peak_ft = None
log = ROOT / "runs" / "distilbert_train.log"
if log.exists():
    hit = re.search(r"peak GPU memory (\d+) MiB", log.read_text(encoding="utf-8", errors="ignore"))
    peak_ft = float(hit.group(1)) if hit else None
if ft:
    ft["peak"] = ft["peak"] or peak_ft
ta = load(R / "token_analysis.json")
adapt = load(R / "adaptation.json")
if lora:
    m("LORAtrainable", f"{lora['trainable']:,}")
    m("LORApct", f"{100 * lora['trainable'] / lora['total']:.2f}")
    m("LORAepoch", str(lora["best_epoch"]))
    m("LORAval", f3(lora["val_f1"]))
    m("LORAmin", f"{lora['train_min']:.1f}")
    m("LORApeak", f"{lora['peak']:.0f}" if lora["peak"] else "??")
if ft:
    m("DBmin", f"{ft['train_min']:.1f}")
    m("DBpeak", f"{ft['peak']:.0f}" if ft["peak"] else "??")
    m("DBepoch", str(ft["best_epoch"]))
    m("DBval", f3(ft["val_f1"]))
if adapt:
    s = adapt["DistilBERT-LoRA"]
    for k, v in (("LORAf", s["overall"]["f1"]), ("LORAp", s["overall"]["precision"]), ("LORAr", s["overall"]["recall"]),
                 ("LORAskill", s["skill"]["f1"]), ("LORAknow", s["knowledge"]["f1"])):
        m(k, f3(v))
    rows = []
    for name, st, sc in (("Full fine-tuning", ft, adapt["DistilBERT"]), ("LoRA ($r{=}8$)", lora, s)):
        rows.append(f"{name} & {st['trainable']:,} & {100 * st['trainable'] / st['total']:.2f}\\% & {st['best_epoch']} & "
                    f"{st['train_min']:.1f} & {st['peak']:.0f} & {sc['overall']['precision']:.3f} & "
                    f"{sc['overall']['recall']:.3f} & {sc['overall']['f1']:.3f} & {sc['skill']['f1']:.3f} & "
                    f"{sc['knowledge']['f1']:.3f} \\\\")
    (TAB / "adaptation.tex").write_text(
        "\\begin{tabular}{l rr r rr ccc cc}\n\\hline\n"
        "DistilBERT & Trainable & Share & Ep. & Min & MiB & P & R & F1 & F1 skill & F1 know. \\\\\n\\hline\n"
        + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n", encoding="utf-8")

# ---------------------------------------------------------------- token accuracy and AUC
if ta:
    rows = []
    for name, s in ta.items():
        rows.append(f"{name} & {s['token_accuracy']:.3f} & {s['skill']['accuracy_in_spans']:.3f} & "
                    f"{s['knowledge']['accuracy_in_spans']:.3f} & {s['skill']['auc']['B']:.3f} & "
                    f"{s['skill']['auc']['I']:.3f} & {s['knowledge']['auc']['B']:.3f} & {s['knowledge']['auc']['I']:.3f} & "
                    f"{s['skill']['auc']['micro']:.3f} & {s['knowledge']['auc']['micro']:.3f} \\\\")
        key = {"BiLSTM": "BL", "DistilBERT": "DB", "DistilBERT-LoRA": "LORA"}[name]
        m(f"{key}acc", f3(s["token_accuracy"]))
        m(f"{key}accspan", f3((s["skill"]["accuracy_in_spans"] + s["knowledge"]["accuracy_in_spans"]) / 2))
        m(f"{key}aucskillB", f3(s["skill"]["auc"]["B"]))
        m(f"{key}aucknowB", f3(s["knowledge"]["auc"]["B"]))
    (TAB / "token_metrics.tex").write_text(
        "\\begin{tabular}{l c cc cccc cc}\n\\hline\n"
        " & Token & \\multicolumn{2}{c}{Acc.\\ in gold spans} & \\multicolumn{4}{c}{AUC (one-vs-rest)} & \\multicolumn{2}{c}{Micro AUC} \\\\\n"
        "Model & acc. & skill & know. & skill B & skill I & know.\\ B & know.\\ I & skill & know. \\\\\n\\hline\n"
        + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n", encoding="utf-8")

pr = load(R / "pruning.json")
if pr:
    by = {round(r["amount"], 2): r for r in pr}
    for amt, key in ((0.0, "Zero"), (0.3, "Thirty"), (0.5, "Fifty"), (0.7, "Seventy"), (0.9, "Ninety")):
        if amt in by:
            m(f"PR{key}", f3(by[amt]["test"]["overall"]))

cv = load(R / "cv_summary.json")
if cv:
    for name, key in (("BiLSTM", "BL"), ("DistilBERT", "DB"), ("DistilBERT-LoRA", "LORA")):
        if name in cv:
            m(f"CV{key}", pm(cv[name]["overall_f1"]))

# ---------------------------------------------------------------- published results
pub = load(R / "published_results.json")
rows = []
for model, r in pub["skillspan_paper"]["rows"].items():
    rows.append(f"{model} (MTL) \\cite{{zhang2022skillspan}} & {r['skill_mtl'][0]:.1f} & {r['knowledge_mtl'][0]:.1f} & "
                f"{r['combined_mtl'][0]:.1f} $\\pm$ {r['combined_mtl'][1]:.1f} & 5 seeds; test incl.\\ BIG \\\\")
for model, (v, sd) in pub["escoxlmr_paper"]["rows"].items():
    if model.startswith("Previous"):
        continue
    rows.append(f"{model} \\cite{{zhang2023escoxlmr}} & -- & -- & {v:.1f} $\\pm$ {sd:.1f} & as reported \\\\")
rows.append("\\hline")
for name, key in (("BiLSTM (ours)", "BiLSTM"), ("DistilBERT, full FT (ours)", "DistilBERT")):
    sd = ss[key]
    rows.append(f"{name} & {100 * sd['skill_f1']['mean']:.1f} & {100 * sd['knowledge_f1']['mean']:.1f} & "
                f"{100 * sd['overall_f1']['mean']:.1f} $\\pm$ {100 * sd['overall_f1']['std']:.1f} & 3 seeds; public test \\\\")
if crf:
    sd = crf["models"]["BiLSTM-CRF"]
    rows.append(f"BiLSTM + char + CRF (ours) & {100 * sd['skill_f1']['mean']:.1f} & {100 * sd['knowledge_f1']['mean']:.1f} & "
                f"{100 * sd['overall_f1']['mean']:.1f} $\\pm$ {100 * sd['overall_f1']['std']:.1f} & 3 seeds; public test \\\\")
if adapt:
    s = adapt["DistilBERT-LoRA"]
    rows.append(f"DistilBERT + LoRA (ours) & {100 * s['skill']['f1']:.1f} & {100 * s['knowledge']['f1']:.1f} & "
                f"{100 * s['overall']['f1']:.1f} & 1 seed; public test \\\\")
(TAB / "comparison_published.tex").write_text(
    "\\begin{tabular}{l ccc l}\n\\hline\nModel & Skill & Knowledge & Combined & Setting \\\\\n\\hline\n"
    + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n", encoding="utf-8")

# ---------------------------------------------------------------- write macros
needed = ["LORAf", "LORAp", "LORAr", "LORAskill", "LORAknow", "LORAtrainable", "LORApct", "LORAepoch", "LORAval",
          "LORAmin", "LORApeak", "DBmin", "DBpeak", "DBepoch", "DBval", "BLacc", "DBacc", "LORAacc", "BLaccspan",
          "DBaccspan", "LORAaccspan", "BLaucskillB", "DBaucskillB", "LORAaucskillB", "BLaucknowB", "DBaucknowB",
          "LORAaucknowB", "PRZero", "PRThirty", "PRFifty", "PRSeventy", "PRNinety", "CVBL", "CVDB", "CVLORA"]
for k in needed:
    macros.setdefault(k, "??")
out = ROOT / "docs" / "report" / "numbers.tex"
out.write_text("% Generated by scripts/report_numbers.py from results/ and checkpoints/. Do not edit by hand.\n"
               + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())) + "\n", encoding="utf-8")
missing = [k for k, v in macros.items() if v == "??"]
print(f"written {out} ({len(macros)} macros); missing: {', '.join(missing) or 'none'}")
