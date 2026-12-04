"""E1 tables and figures for the report (item 1.5).

Models (all nested CV on the 23 released UI-PRMD folds, threshold 0.5 unless noted):
rules, random forest, TCN v1, TCN v2, distilled TCN, small trees (shipped), v3 trees.
Writes:
  results/e1/final/e1_table.csv and e1_table.tex   per-exercise accuracy, mean, sensitivity, size
  results/figs/e1/accuracy_by_exercise.png         Fig. 2-style bars with the published LITEMV line
  results/figs/e1/size_vs_accuracy.png             model size vs mean accuracy, 80k budget line

    python scripts/13_e1_figures.py
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from rehab.config import EXERCISES, FIG_DIR, RESULTS_DIR
from rehab.evaluate import metrics

PUBLISHED = {"model": "LITEMV (published)", "inline_lunge": 0.713, "mean": 0.788, "size": 78_266}
# name, tag, model column, size (parameters or tree nodes), size note
MODELS = [
    ("Rules", "main", "rules", 0, "thresholds"),
    ("Random forest", "main", "random_forest", None, "unbounded trees"),
    ("TCN v1", "main", "tcn", 70_000, "params, approx."),
    ("TCN v2", "v2_tcn", "tcn", 43_313, "params"),
    ("Distilled TCN", "v4_distill", "tcn_distill", 43_313, "params"),
    ("Small trees (shipped)", "v5_small_trees", "small_trees", 51_100, "nodes, cap"),
    ("v3 trees", "v3_accuracy", "feature_trees", None, "unbounded trees"),
]


def load(tag: str, model: str) -> pd.DataFrame | None:
    p = RESULTS_DIR / "e1" / tag / f"{model}_predictions.csv"
    if p.exists():
        d = pd.read_csv(p)
    else:
        parts = glob.glob(str(RESULTS_DIR / "e1" / tag / "partial" / f"{model}_*.csv"))
        if not parts:
            return None
        d = pd.concat([pd.read_csv(f) for f in parts])
    return d[d.model == model] if "model" in d else d


def main() -> None:
    rows = []
    for name, tag, model, size, note in MODELS:
        d = load(tag, model)
        if d is None:
            continue
        r = {"model": name, "size": size, "size_note": note, "folds": d.groupby(["exercise", "fold"]).ngroups}
        sens = []
        for ex in EXERCISES:
            g = d[d.exercise == ex]
            per_fold = [metrics(h.y.values, h.p.values, 0.5) for _, h in g.groupby("fold")]
            r[ex] = np.mean([m["accuracy"] for m in per_fold]) if per_fold else np.nan
            sens += [m["sensitivity"] for m in per_fold if not np.isnan(m["sensitivity"])]
        r["mean"] = np.nanmean([r[e] for e in EXERCISES])
        r["sensitivity"] = float(np.mean(sens)) if sens else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    out = RESULTS_DIR / "e1" / "final"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "e1_table.csv", index=False)
    pct = t.copy()
    for c in [*EXERCISES, "mean", "sensitivity"]:
        pct[c] = (100 * pct[c]).round(1)
    cols = ["model", *EXERCISES, "mean", "sensitivity", "folds"]
    lines = ["\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", "\\hline",
             " & ".join(c.replace("_", " ") for c in cols) + " \\\\", "\\hline"]
    for _, r in pct[cols].iterrows():
        lines.append(" & ".join("--" if pd.isna(r[c]) else str(r[c]) for c in cols) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (out / "e1_table.tex").write_text("\n".join(lines) + "\n")
    pd.set_option("display.width", 200)
    print(pct[["model", *EXERCISES, "mean", "sensitivity", "size", "folds"]].to_string(index=False))

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    (FIG_DIR / "e1").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.8 / len(t)
    xs = np.arange(len(EXERCISES) + 1)
    for i, r in t.iterrows():
        ax.bar(xs + i * w - 0.4 + w / 2, [r[e] for e in EXERCISES] + [r["mean"]], w, label=r["model"])
    ax.scatter([1, 4], [PUBLISHED["inline_lunge"], PUBLISHED["mean"]], marker="_", s=900, color="k", zorder=5,
               label="LITEMV published")
    ax.set_xticks(xs, [e.replace("_", " ") for e in EXERCISES] + ["mean"])
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("accuracy (mean over folds)")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.set_title("E1: UI-PRMD, 23 cross-subject folds, nested CV")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "e1" / "accuracy_by_exercise.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    sized = t.dropna(subset=["size"])
    sized = sized[sized["size"] > 0]
    ax.scatter(sized["size"], sized["mean"])
    for _, r in sized.iterrows():
        ax.annotate(r["model"], (r["size"], r["mean"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.scatter([PUBLISHED["size"]], [PUBLISHED["mean"]], color="k", marker="x")
    ax.annotate("LITEMV (published)", (PUBLISHED["size"], PUBLISHED["mean"]), fontsize=8, xytext=(4, -10),
                textcoords="offset points")
    ax.axvline(80_000, color="red", ls="--", lw=1)
    ax.set_xlabel("parameters (TCN) / maximum tree nodes")
    ax.set_ylabel("mean accuracy")
    ax.set_title("Size vs accuracy (80k budget)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "e1" / "size_vs_accuracy.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
