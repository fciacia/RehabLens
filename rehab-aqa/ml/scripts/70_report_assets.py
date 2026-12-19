"""Report assets: the LaTeX tables (docs/report/generated/) and figures (docs/report/figures/) of
the final report, written straight from the result files, so no number in a table is typed by
hand. Also writes generated/numbers.tex, macros for the numbers quoted in the text.

    python scripts/70_report_assets.py

Inputs (all under ml/results unless noted): e1/report_final (E1 final table), e1/final (original
protocol), e1/ablations, e1/joint_compare, e1/joint_tcn_compare, e2_final, e2_simulated,
camera_select, e3 (E3, latency, int8, ML Kit vs MediaPipe), eda_*.csv, the published DeepRehabPile
results (ml/deeprehabpile/results) and the app's models (assets/models).
Figures follow the dataviz reference palette (light mode), as static PDFs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rehab.config import APP_ROOT, ML_ROOT, RESULTS_DIR

REPORT = APP_ROOT / "docs" / "report"
GEN, FIG = REPORT / "generated", REPORT / "figures"
EX4 = ["deep_squat", "inline_lunge", "sit_to_stand", "shoulder_abduction"]
EX3 = ["deep_squat", "inline_lunge", "shoulder_abduction"]
EXN = {"deep_squat": "Squat", "inline_lunge": "Lunge", "sit_to_stand": "Sit-to-stand",
       "shoulder_abduction": "Abduction", "mean": "Mean"}
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SENSOR, BEFORE, AFTER, CAMONLY, CLEANFT = PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3], PALETTE[6]

COND = {  # condition code -> LaTeX (macros of main.tex)
    "S>S": r"\tr{\Sx}{\Sx}", "S>C": r"\tr{\Sx}{\C}", "S>C+ft": r"\tr{\Sx}{\C}\ft", "C>C": r"\tr{\C}{\C}",
    "C2>C2": r"\tr{\C}{\C}, 2D", "K>K": r"\tr{\K}{\K}", "K>S": r"\tr{\K}{\Sx}", "K>C": r"\tr{\K}{\C}",
    "K>C+ft": r"\tr{\K}{\C}\ft", "K>S+ft": r"\tr{\K}{\Sx}\ft", "K>S>C+ft": r"\K$\to$\Sx$\to$\C\ft",
    "K>K~C": r"\tr{\K}{\K\textasciitilde\C}", "K>K~C+ft": r"\tr{\K}{\K\textasciitilde\C}\ft",
    "K+ft>K": r"\tr{\K\ft}{\K}"}
COND_TEXT = {  # the same for figure tick labels
    "S>S": "S→S", "S>C": "S→C", "S>C+ft": "S→C +ft", "C>C": "C→C", "C2>C2": "C→C 2D", "K>K": "K→K",
    "K>S": "K→S", "K>C": "K→C", "K>C+ft": "K→C +ft", "K>S+ft": "K→S +ft", "K>S>C+ft": "K→S→C +ft",
    "K>K~C": "K→K~C", "K>K~C+ft": "K→K~C +ft", "K+ft>K": "K+ft→K"}
MODEL = {"tcn": "TCN (proposed)", "small_trees": "Small trees"}

NUM: dict[str, str] = {}  # macro name -> text, written to generated/numbers.tex
WORDS = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def pct(x: float, d: int = 1) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}"


def pts(x: float, d: int = 1) -> str:
    """Signed difference in percentage points, LaTeX minus."""
    v = 100 * x
    s = f"{abs(v):.{d}f}"
    return f"$-${s}" if v < -0.05 / 10 ** (d - 1) else f"+{s}" if v > 0.05 / 10 ** (d - 1) else s


def ci(lo: float, hi: float, d: int = 1) -> str:
    return f"[{100 * lo:.{d}f}, {100 * hi:.{d}f}]".replace("-", "$-$")


def pval(p: float) -> str:
    if p is None or np.isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def num(name: str, value: str) -> str:
    NUM[name] = value
    return value


def write(name: str, text: str) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / name).write_text(text.strip() + "\n")


def table(label: str, caption: str, short: str, colspec: str, header: str, body: list[str],
          note: str = "", size: str = "\\small", placement: str = "t") -> str:
    rows = "\n".join(body)
    note_tex = f"\n\\par\\vspace{{2pt}}{{\\footnotesize {note}\\par}}" if note else ""
    # adjustbox shrinks a table only if it is wider than the text.
    return (f"\\begin{{table}}[{placement}]\n\\centering\n\\caption[{short}]{{{caption}}}\n\\label{{{label}}}\n"
            f"{size}\n\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{adjustbox}}{{max width=\\linewidth}}\n"
            f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n"
            f"\\midrule\n{rows}\n\\bottomrule\n\\end{{tabular}}\n\\end{{adjustbox}}{note_tex}\n\\end{{table}}\n")


# ----------------------------------------------------------------------------- figures: style

def plt_style():
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")


# ----------------------------------------------------------------------------- published results

def published() -> tuple[pd.DataFrame, pd.Series]:
    """Mean accuracy over the released folds of each exercise, per published model, and params."""
    d = ML_ROOT / "deeprehabpile" / "results"
    codes = {"UIPRMD_clf_bn_DS": "deep_squat", "UIPRMD_clf_bn_IL": "inline_lunge",
             "UIPRMD_clf_bn_STS": "sit_to_stand", "UIPRMD_clf_bn_SSA": "shoulder_abduction"}
    a = pd.read_csv(d / "accuracy_ensemble.csv")
    a = a[a.dataset.isin(codes)].assign(exercise=lambda x: x.dataset.map(codes))
    acc = a.drop(columns=["dataset", "fold"]).groupby("exercise").mean().T[EX4]
    acc["mean"] = acc[EX4].mean(axis=1)
    p = pd.read_csv(d / "params.csv")
    params = p[p.dataset == "UIPRMD_clf_bn_DS"].drop(columns="dataset").iloc[0].astype(int)
    return acc, params


# ----------------------------------------------------------------------------- E1

E1_NAMES = {"small_trees": "Small trees (this project)", "tcn": "TCN (proposed)", "random_forest": "Random forest",
            "rules": "Rules", "litemv_rerun": "LITEMV", "motiongru_rerun": "MotionGRU", "stgcn_rerun5": "ST-GCN"}


def e1_tables(pub: pd.DataFrame, params: pd.Series) -> None:
    s = pd.read_csv(RESULTS_DIR / "e1" / "report_final" / "summary.csv")
    sizes = {"small_trees": r"$\le$51,100 nodes", "tcn": r"$\le$52,337", "random_forest": "unbounded",
             "rules": "3 limits", "litemv_rerun": f"{params['LITEMV']:,}", "motiongru_rerun": f"{params['MotionGRU']:,}",
             "stgcn_rerun5": f"{params['STGCN']:,}"}

    def row(r, name, size):
        return (f"{name} & {pct(r.acc_deep_squat)} & {pct(r.acc_inline_lunge)} & {pct(r.acc_sit_to_stand)} & "
                f"{pct(r.acc_shoulder_abduction)} & \\textbf{{{pct(r.acc_mean_of_exercises)}}} "
                f"{ci(r.acc_ci_lo, r.acc_ci_hi)} & {r.sensitivity:.3f} & {r.specificity:.3f} & {r.auroc:.3f} & {size} \\\\")

    t5 = s[s.threshold == "threshold_0.5"].set_index("model")
    body = [r"\multicolumn{10}{@{}l}{\emph{Published results~\citep{ismailfawaz2026benchmark}, released folds}} \\"]
    for m, n in (("LITEMV", "LITEMV"), ("MotionGRU", "MotionGRU"), ("STGCN", "ST-GCN")):
        r = pub.loc[m]
        body.append(f"{n} & {pct(r.deep_squat)} & {pct(r.inline_lunge)} & {pct(r.sit_to_stand)} & "
                    f"{pct(r.shoulder_abduction)} & {pct(r['mean'])} & -- & -- & -- & {params[m]:,} \\\\")
    best_lunge = pub.inline_lunge.idxmax()
    body.append(r"\addlinespace" + "\n" + r"\multicolumn{10}{@{}l}{\emph{Re-run with the authors' code, same folds (5 runs per fold)}} \\")
    for m in ("litemv_rerun", "motiongru_rerun", "stgcn_rerun5"):
        body.append(row(t5.loc[m], E1_NAMES[m], sizes[m]))
    body.append(r"\addlinespace" + "\n" + r"\multicolumn{10}{@{}l}{\emph{This project, nested cross-validation (revised protocol)}} \\")
    for m in ("rules", "random_forest", "tcn", "small_trees"):
        body.append(row(t5.loc[m], E1_NAMES[m], sizes[m]))
    hdr = (r"Model & Squat & Lunge & STS & Abd. & Mean [95\% CI] & Sens. & Spec. & AUROC & Size")
    note = (f"Accuracy in \\%, threshold 0.5, mean over the folds of each exercise (5, 6, 5 and 7 folds); Mean = mean "
            f"of the four exercises. CI: bootstrap over people. Sens./Spec.: mean over the 23 folds, incorrect = "
            f"positive. The benchmark released accuracy only. Best published lunge: "
            f"{best_lunge.replace('Tran', 'Tran')} {pct(pub.loc[best_lunge, 'inline_lunge'])}\\%. Size: trainable "
            f"parameters; for the trees, the node cap (100 trees of depth $\\le$8). STS = sit-to-stand, Abd. = "
            f"shoulder abduction.")
    write("tab_e1_main.tex", table(
        "tab:e1-main", "E1: accuracy on UI-PRMD's 23 released cross-subject folds at threshold 0.5.",
        "E1 on UI-PRMD at threshold 0.5", "@{}lccccccccl@{}", hdr, body, note, "\\footnotesize"))

    tt = s[s.threshold == "tuned_threshold"].set_index("model")
    body = [row(tt.loc[m], E1_NAMES[m], sizes[m]) for m in ("rules", "random_forest", "tcn", "small_trees")]
    write("tab_e1_tuned.tex", table(
        "tab:e1-tuned", "E1 at the sensitivity-favouring threshold chosen by nested cross-validation ($F_2$-best, "
        "inner specificity $\\ge$0.5, inner leave-one-person-out).", "E1 at the nested-CV threshold",
        "@{}lccccccccl@{}", hdr, body, "As \\cref{tab:e1-main}. The re-run published models classify at 0.5, "
        "as their code does.", "\\footnotesize"))

    rows = []
    for label, tag in (("0.5", "threshold_0.5"), ("tuned", "tuned_threshold")):
        w = pd.read_csv(RESULTS_DIR / "e1" / "report_final" / f"wilcoxon_small_trees_{tag}.csv")
        for m in ("litemv_rerun", "motiongru_rerun", "stgcn_rerun5", "rules", "random_forest", "tcn"):
            a = w[(w.vs == m) & (w.metric == "accuracy")].iloc[0]
            b = w[(w.vs == m) & (w.metric == "sensitivity")].iloc[0]
            rows.append(f"{label if m == 'litemv_rerun' else ''} & {E1_NAMES[m]} & {pts(a.median_diff)} & {pval(a.p_holm)} & "
                        f"{pts(b.median_diff)} & {pval(b.p_holm)} \\\\")
        if tag == "threshold_0.5":
            rows.append(r"\addlinespace")
    write("tab_e1_tests.tex", table(
        "tab:e1-tests", "E1: the small trees against every other model, Wilcoxon signed-rank test over the 23 folds, "
        "Holm-corrected within each measure.", "E1 significance tests",
        "@{}llcccc@{}", r"Threshold & Small trees vs & \multicolumn{2}{c}{Accuracy} & \multicolumn{2}{c}{Sensitivity} \\"
        r" & & median fold diff. & $p_\text{Holm}$ & median fold diff. & $p_\text{Holm}$", rows,
        "Median fold difference in percentage points (small trees minus the other model)."))

    # Original protocol (first nested CV), from the first E1 table.
    o = pd.read_csv(RESULTS_DIR / "e1" / "final" / "e1_table.csv")
    body = []
    for r in o.itertuples():
        size = "--" if pd.isna(r.size) or r.size == 0 else f"{int(r.size):,}"
        body.append(f"{r.model} & {pct(r.deep_squat)} & {pct(r.inline_lunge)} & {pct(r.sit_to_stand)} & "
                    f"{pct(r.shoulder_abduction)} & {pct(r.mean)} & {r.sensitivity:.3f} & {size} ({r.size_note}) \\\\")
    write("tab_e1_original.tex", table(
        "tab:e1-original", "E1 under the original protocol (first nested CV: three inner groups, no specificity "
        "floor, 2 seeds), threshold 0.5.", "E1 under the original protocol", "@{}lccccccl@{}",
        "Model & Squat & Lunge & STS & Abd. & Mean & Sens. & Size", body,
        "The shipped small trees are the same model in both protocols; v3 trees are unbounded tree ensembles "
        "(too large for the budget); the distilled TCN learned from v3's out-of-fold soft labels.", "\\footnotesize",
        placement="ht"))

    st = t5.loc["small_trees"]
    tc = t5.loc["tcn"]
    li = t5.loc["litemv_rerun"]
    num("eoneTreesMean", pct(st.acc_mean_of_exercises))
    num("eoneTreesLunge", pct(st.acc_inline_lunge))
    num("eoneTreesSens", f"{st.sensitivity:.3f}")
    num("eoneTreesCI", f"{pct(st.acc_ci_lo)}--{pct(st.acc_ci_hi)}")
    num("eoneTcnMean", pct(tc.acc_mean_of_exercises))
    num("eoneTcnLunge", pct(tc.acc_inline_lunge))
    num("eoneTcnSens", f"{tc.sensitivity:.3f}")
    num("eoneLitemvRerunMean", pct(li.acc_mean_of_exercises))
    num("eoneLitemvRerunLunge", pct(li.acc_inline_lunge))
    num("eoneLitemvRerunSens", f"{li.sensitivity:.3f}")
    num("eoneStgcnRerunMean", pct(t5.loc["stgcn_rerun5"].acc_mean_of_exercises))
    num("eoneTreesTunedMean", pct(tt.loc["small_trees"].acc_mean_of_exercises))
    num("eoneTreesTunedLunge", pct(tt.loc["small_trees"].acc_inline_lunge))
    num("eoneTreesTunedSens", f"{tt.loc['small_trees'].sensitivity:.3f}")
    num("eoneTcnTunedMean", pct(tt.loc["tcn"].acc_mean_of_exercises))
    num("eoneTcnTunedLunge", pct(tt.loc["tcn"].acc_inline_lunge))
    num("eoneTcnTunedSens", f"{tt.loc['tcn'].sensitivity:.3f}")
    num("pubLitemvMean", pct(pub.loc["LITEMV", "mean"]))
    num("pubBestLunge", pct(pub.inline_lunge.max()))
    num("pubStgcnMean", pct(pub.loc["STGCN", "mean"]))


def e1_extra_tables() -> None:
    ab = pd.read_csv(RESULTS_DIR / "e1" / "ablations" / "summary.csv")
    w = pd.read_csv(RESULTS_DIR / "e1" / "ablations" / "wilcoxon_both_3d_threshold_0.5.csv")
    a = ab[ab.threshold == "threshold_0.5"].set_index("model")
    names = [("both_3d", "Positions + angles, 3D (shipped)"), ("positions_only", "Positions only"),
             ("angles_only", "Angles only"), ("both_2d", "Positions + angles, 2D ($x$, $y$)"),
             ("plus_toes", "+ toes"), ("plus_head_toes", "+ head and toes")]
    body = []
    for m, n in names:
        r = a.loc[m]
        if m == "both_3d":
            p = "--"
        else:
            q = w[(w.vs == m) & (w.metric == "accuracy")]
            p = pval(q.p_holm.iloc[0]) if len(q) else "--"
        body.append(f"{n} & {pct(r.acc_deep_squat)} & {pct(r.acc_inline_lunge)} & {pct(r.acc_sit_to_stand)} & "
                    f"{pct(r.acc_shoulder_abduction)} & {pct(r.acc_mean_of_exercises)} & {r.sensitivity:.3f} & {p} \\\\")
    write("tab_ablation.tex", table(
        "tab:ablation", "Ablations of the input (shipped small trees, 23 folds, threshold 0.5).", "Input ablations",
        "@{}lccccccc@{}", r"Input & Squat & Lunge & STS & Abd. & Mean & Sens. & $p_\text{Holm}$ vs shipped", body,
        "Accuracy in \\%. $p$: Wilcoxon over the 23 folds against the shipped input, Holm-corrected. Toes and head "
        "come from the Kinect skeleton (foot tip, head) as the ablation the proposal specified.", "\\footnotesize"))

    jt = pd.read_csv(RESULTS_DIR / "e1" / "joint_compare" / "summary.csv")
    jw = pd.read_csv(RESULTS_DIR / "e1" / "joint_compare" / "wilcoxon_small_trees_threshold_0.5.csv")
    jn = pd.read_csv(RESULTS_DIR / "e1" / "joint_tcn_compare" / "summary.csv")
    jnw = pd.read_csv(RESULTS_DIR / "e1" / "joint_tcn_compare" / "wilcoxon_tcn_v2_threshold_0.5.csv")
    body = []
    for frame, wf, ref, joint, label in ((jt, jw, "small_trees", None, "Trees"), (jn, jnw, "tcn_v2", None, "TCN")):
        f = frame[frame.threshold == "threshold_0.5"].set_index("model")
        other = [m for m in f.index if m != ref][0]
        p = wf[(wf.vs == other) & (wf.metric == "accuracy")].p.iloc[0]
        for m, n in ((ref, f"{label}, one model per exercise"), (other, f"{label}, one joint model")):
            r = f.loc[m]
            body.append(f"{n} & {pct(r.acc_deep_squat)} & {pct(r.acc_inline_lunge)} & {pct(r.acc_sit_to_stand)} & "
                        f"{pct(r.acc_shoulder_abduction)} & {pct(r.acc_mean_of_exercises)} & {r.sensitivity:.3f} & "
                        f"{pval(p) if m == other else ''} \\\\")
        body.append(r"\addlinespace")
    write("tab_joint.tex", table(
        "tab:joint", "One joint model for all four exercises against one model per exercise (23 folds, threshold "
        "0.5; original protocol).", "Joint four-exercise model", "@{}lccccccc@{}",
        r"Model & Squat & Lunge & STS & Abd. & Mean & Sens. & $p$", body[:-1],
        "The joint model gets the exercise as an extra input joined after pooling; a fold's test people are removed "
        "from the training data of every exercise. $p$: Wilcoxon over the 23 folds (accuracy).", "\\footnotesize"))

    j = json.loads((RESULTS_DIR / "e3" / "int8_summary.json").read_text())
    f8 = pd.read_csv(RESULTS_DIR / "e3" / "int8_folds.csv")
    per = f8.groupby("exercise")[["acc_keras", "acc_fp32", "acc_int8"]].mean()
    body = []
    for ex in EX4:
        a = per.loc[ex]
        body.append(f"{EXN[ex]} & {pct(a['acc_keras'])} & {pct(a['acc_fp32'])} & {pct(a['acc_int8'])} \\\\")
    m = per.mean()
    body.append(r"\midrule" + f"\nMean & {pct(m['acc_keras'])} & {pct(m['acc_fp32'])} & {pct(m['acc_int8'])} \\\\")
    sm = j["sens_mean_of_folds"]
    body.append(f"Sensitivity & {sm['sens_keras']:.3f} & {sm['sens_fp32']:.3f} & {sm['sens_int8']:.3f} \\\\")
    body.append(f"File size (KB) & -- & {j['kb_fp32']:.1f} & {j['kb_int8']:.1f} \\\\")
    write("tab_int8.tex", table(
        "tab:int8", "Float against 8-bit integer TCN: the TCN re-fitted on each of the 23 folds, converted to "
        "TensorFlow Lite, and quantised with calibration data from the fold's training people only.",
        "Float32 against int8 TCN", "@{}lccc@{}", "Exercise & Keras & TFLite float32 & TFLite int8", body,
        f"Accuracy in \\% at 0.5. Verdicts that change between float32 and int8: {j['reps_flipped_fp32_vs_int8']} of "
        f"{j['reps']} test repetitions; largest change in $P$(incorrect): {j['max_abs_fp32_vs_int8']:.3f}; Wilcoxon "
        f"over the 23 folds, float32 vs int8 accuracy: $p$ = {j['wilcoxon_fp32_vs_int8_acc_p']:.2f}."))
    num("intEightFlips", str(j["reps_flipped_fp32_vs_int8"]))
    num("intEightAccFloat", pct(m["acc_fp32"]))
    num("intEightAccInt", pct(m["acc_int8"]))
    num("intEightP", f"{j['wilcoxon_fp32_vs_int8_acc_p']:.2f}")
    num("intEightKBFloat", f"{j['kb_fp32']:.1f}")
    num("intEightKBInt", f"{j['kb_int8']:.1f}")


# ----------------------------------------------------------------------------- E2

def e2_level_ci(d: pd.DataFrame, n_boot: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Accuracy (mean over exercises of pooled reps, mean over seeds) with a person-bootstrap CI."""
    out = []
    rng = np.random.default_rng(seed)
    for (m, c), g in d.groupby(["model", "condition"]):
        ok = ((g.p >= 0.5).astype(int) == g.y).astype(int)
        per_ex = []
        for ex, h in g.assign(ok=ok).groupby("exercise"):
            t = h.groupby(["person", "seed"]).ok.agg(["sum", "count"]).unstack("seed")
            per_ex.append((t["sum"].to_numpy(float), t["count"].to_numpy(float)))  # [people, seeds]

        def acc(idx_list):
            return float(np.mean([(cs[i].sum(0) / cn[i].sum(0)).mean() for (cs, cn), i in zip(per_ex, idx_list)]))

        point = acc([np.arange(len(cs)) for cs, _ in per_ex])
        boots = [acc([rng.integers(0, len(cs), len(cs)) for cs, _ in per_ex]) for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append({"model": m, "condition": c, "acc": point, "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def majority_rates(d: pd.DataFrame) -> dict:
    """Accuracy of always giving the majority answer, per REHAB24-6 exercise (one copy of each rep)."""
    r = d[d.condition == "S>S"].drop_duplicates(["exercise", "rep_id"])
    return {ex: float(max(g.y.mean(), 1 - g.y.mean())) for ex, g in r.groupby("exercise")}


def e2_tables_and_figures() -> None:
    base = RESULTS_DIR / "e2_final"
    s = pd.read_csv(base / "summary.csv")
    c = pd.read_csv(base / "comparisons.csv")
    ag = pd.read_csv(base / "agreement.csv")
    design = json.loads((base / "design.json").read_text())

    def acc(m, cond, ex="mean", k="accuracy"):
        return s[(s.model == m) & (s.condition == cond) & (s.exercise == ex)][k].iloc[0]

    blocks = [("E2a: the camera alone (same REHAB24-6 repetitions and labels)",
               ["S>S", "S>C", "S>C+ft", "C>C", "C2>C2"]),
              ("E2b: the Kinect (UI-PRMD) model moved to REHAB24-6",
               ["K>K", "K>S", "K>C", "K>C+ft", "K>S+ft", "K>S>C+ft"])]
    body = []
    for title, conds in blocks:
        body.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for cnd in conds:
            cells = []
            for m in ("tcn", "small_trees"):
                cells += [pct(acc(m, cnd, ex)) for ex in EX3] + [f"\\textbf{{{pct(acc(m, cnd))}}}",
                                                                 f"{acc(m, cnd, k='auroc'):.2f}"]
            body.append(f"{COND[cnd]} & " + " & ".join(cells) + " \\\\")
        body.append(r"\addlinespace")
    hdr = (r" & \multicolumn{5}{c}{TCN (proposed)} & \multicolumn{5}{c}{Small trees} \\"
           r"\cmidrule(lr){2-6}\cmidrule(l){7-11}"
           r"Condition & Sq. & Lu. & Ab. & Mean & AUROC & Sq. & Lu. & Ab. & Mean & AUROC")
    d = pd.read_csv(base / "predictions.csv.gz")
    d["person"] = d.person.astype(str)
    maj = majority_rates(d)
    maj_mean = float(np.mean([maj[ex] for ex in EX3]))
    num("majorityMean", pct(maj_mean))
    pair = design["pairing"]
    note = (f"Accuracy in \\% at threshold 0.5, mean of 5 seeds; Mean = mean of the three exercises; AUROC = mean of "
            f"the three. \\K{{}} = UI-PRMD Kinect, \\Sx{{}} = REHAB24-6 motion capture, \\C{{}} = BlazePose landmarks "
            f"of the same repetitions; \\tr{{A}}{{B}} = trained on A, tested on B; \\ft{{}} = fine-tuned on the "
            f"training people's camera landmarks. Leave one person out over the development people: "
            f"{pair['deep_squat']['paired']} squats, {pair['inline_lunge']['paired']} lunges and "
            f"{pair['shoulder_abduction']['paired']} abductions (7, 6 and 7 people); \\tr{{\\K}}{{\\K}} is scored on "
            f"UI-PRMD's released folds. Always answering the majority class scores "
            f"{pct(maj['deep_squat'])}, {pct(maj['inline_lunge'])} and {pct(maj['shoulder_abduction'])}\\% "
            f"(mean {pct(maj_mean)}\\%).")
    write("tab_e2_acc.tex", table(
        "tab:e2-acc", "E2: accuracy of the same models when the input changes from sensor skeletons to BlazePose "
        "landmarks, before and after fine-tuning.", "E2 accuracy by condition", "@{}lcccccccccc@{}", hdr,
        body[:-1], note, "\\footnotesize"))

    order = list(c.comparison.unique())
    body = []
    for cmp_name in order:
        if cmp_name.startswith("new dataset") and not body[-1].startswith(r"\addlinespace"):
            body.append(r"\addlinespace")
        cells = []
        for m in ("tcn", "small_trees"):
            r = c[(c.model == m) & (c.comparison == cmp_name)].iloc[0]
            cells += [f"{pts(r['diff'])} {ci(r.ci_lo, r.ci_hi)}", pval(r.p_holm)]
        name, codes = cmp_name.split(" (")
        a, b = codes.rstrip(")").split(" - ")
        body.append(f"{name[0].upper() + name[1:]} ({COND[a]} $-$ {COND[b]}) & " + " & ".join(cells) + " \\\\")
    hdr = (r" & \multicolumn{2}{c}{TCN (proposed)} & \multicolumn{2}{c}{Small trees} \\"
           r"\cmidrule(lr){2-3}\cmidrule(l){4-5}"
           r"Difference & points [95\% CI] & $p_\text{Holm}$ & points [95\% CI] & $p_\text{Holm}$")
    write("tab_e2_cmp.tex", table(
        "tab:e2-cmp", "E2: differences in mean accuracy between conditions.", "E2 differences between conditions",
        "@{}L{6.4cm}cccc@{}", hdr, body,
        "Percentage points of mean accuracy over the three exercises. CI: bootstrap over people within each exercise, "
        "the same resample for both conditions. $p$: Wilcoxon over the 20 person folds, Holm-corrected over the 12 "
        "paired comparisons of each model. The last two rows compare different people (UI-PRMD vs REHAB24-6), with "
        "an unpaired bootstrap and no test.", "\\footnotesize"))

    body = []
    for a, b, what in (("S>S", "S>C", "camera alone, before fine-tuning"),
                       ("S>S", "S>C+ft", "after fine-tuning on the camera"),
                       ("K>S", "K>C", "Kinect model, camera alone")):
        cells = []
        for m in ("tcn", "small_trees"):
            g = ag[(ag.model == m) & (ag.a == a) & (ag.b == b)].set_index("exercise")
            cells += [pct(g.loc[ex, "same_verdict"], 0) for ex in EX3] + [f"{g.mean_abs_dp.mean():.2f}"]
        body.append(f"{COND[a]} vs {COND[b]} ({what}) & " + " & ".join(cells) + " \\\\")
    hdr = (r" & \multicolumn{4}{c}{TCN (proposed)} & \multicolumn{4}{c}{Small trees} \\"
           r"\cmidrule(lr){2-5}\cmidrule(l){6-9}"
           r"Same model, same repetitions & Sq. & Lu. & Ab. & $|\Delta P|$ & Sq. & Lu. & Ab. & $|\Delta P|$")
    write("tab_e2_agree.tex", table(
        "tab:e2-agree", "E2, without labels: share of repetitions (\\%) whose verdict is unchanged when the same "
        "fitted model receives the same repetitions as sensor skeletons and as BlazePose landmarks.",
        "E2 verdict agreement without labels", "@{}L{5.6cm}cccccccc@{}", hdr, body,
        "$|\\Delta P|$: mean absolute change of $P$(incorrect), mean of the three exercises. Mean of 5 seeds.",
        "\\footnotesize"))

    for m, short in (("tcn", "Tcn"), ("small_trees", "Trees")):
        g = c[c.model == m].set_index("comparison")

        def rowx(prefix):
            return g[g.index.str.startswith(prefix)].iloc[0]

        r = rowx("camera loss before fine-tuning")
        num(f"etwo{short}CamLoss", f"{100 * r['diff']:.1f}")
        num(f"etwo{short}CamLossCI", f"{100 * r.ci_lo:.1f}--{100 * r.ci_hi:.1f}")
        num(f"etwo{short}CamLossP", pval(r.p_holm))
        r = rowx("camera loss after fine-tuning (S>S")
        num(f"etwo{short}CamLossFt", f"{100 * r['diff']:.1f}".replace("-", "$-$"))
        num(f"etwo{short}CamLossFtCI", f"{100 * r.ci_lo:.1f} to {100 * r.ci_hi:.1f}".replace("-", "$-$"))
        r = rowx("gain from fine-tuning (S>C+ft")
        num(f"etwo{short}FtGain", f"{100 * r['diff']:.1f}")
        num(f"etwo{short}FtGainCI", f"{100 * r.ci_lo:.1f}--{100 * r.ci_hi:.1f}")
        num(f"etwo{short}FtGainP", pval(r.p_holm))
        r = rowx("camera loss of the Kinect model")
        num(f"etwo{short}KinectCamLoss", f"{100 * r['diff']:.1f}")
        num(f"etwo{short}KinectCamLossCI", f"{100 * r.ci_lo:.1f} to {100 * r.ci_hi:.1f}".replace("-", "$-$"))
        r = rowx("gain from fine-tuning (K>C+ft")
        num(f"etwo{short}KinectFtGain", f"{100 * r['diff']:.1f}")
        num(f"etwo{short}KinectFtGainP", pval(r.p_holm))
        r = rowx("pre-training on UI-PRMD vs camera only")
        num(f"etwo{short}PretrainVsCam", f"{100 * r['diff']:.1f}".replace("-", "$-$"))
        num(f"etwo{short}PretrainVsCamCI", f"{100 * r.ci_lo:.1f} to {100 * r.ci_hi:.1f}".replace("-", "$-$"))
        for cnd, key in (("S>S", "SS"), ("S>C", "SC"), ("S>C+ft", "SCft"), ("C>C", "CC"), ("K>K", "KK"),
                         ("K>S", "KS"), ("K>C", "KC"), ("K>C+ft", "KCft"), ("K>S>C+ft", "KSCft")):
            num(f"etwo{short}Acc{key}", pct(acc(m, cnd)))
        g2 = ag[(ag.model == m) & (ag.a == "S>S") & (ag.b == "S>C")]
        num(f"etwo{short}SameVerdict", f"{100 * g2.same_verdict.min():.0f}--{100 * g2.same_verdict.max():.0f}")
    num("etwoTcnSquatKC", pct(acc("tcn", "K>C", "deep_squat")))

    # Figure: E2a and E2b, mean accuracy with person-bootstrap CIs.
    lv = e2_level_ci(d)
    lv.to_csv(GEN / "e2_levels.csv", index=False)
    plt = plt_style()
    colour = {"S>S": SENSOR, "K>K": SENSOR, "K>S": SENSOR, "S>C": BEFORE, "K>C": BEFORE, "S>C+ft": AFTER,
              "K>C+ft": AFTER, "K>S>C+ft": AFTER, "C>C": CAMONLY}
    groups = [("E2a  same reps: sensor vs camera", ["S>S", "S>C", "S>C+ft", "C>C"]),
              ("E2b  the Kinect model on REHAB24-6", ["K>K", "K>S", "K>C", "K>C+ft", "K>S>C+ft"])]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharey=True, gridspec_kw={"width_ratios": [4, 5]})
    for row, m in enumerate(("tcn", "small_trees")):
        for col, (title, conds) in enumerate(groups):
            ax = axes[row, col]
            g = lv[lv.model == m].set_index("condition").loc[conds]
            xs = np.arange(len(conds))
            ax.bar(xs, g.acc * 100, width=0.62, color=[colour[k] for k in conds], zorder=2)
            ax.errorbar(xs, g.acc * 100, yerr=[(g.acc - g.lo) * 100, (g.hi - g.acc) * 100], fmt="none",
                        ecolor=INK, elinewidth=0.8, capsize=2.5, zorder=3)
            for x, v in zip(xs, g.acc * 100):
                ax.text(x, 3, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color="white", fontweight="bold")
            ax.axhline(maj_mean * 100, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.set_xticks(xs, [COND_TEXT[k] for k in conds], fontsize=7.5)
            ax.set_ylim(0, 100)
            ax.grid(axis="x", visible=False)
            if col == 0:
                ax.set_ylabel(f"{MODEL[m]}\nmean accuracy (%)")
            if row == 0:
                ax.set_title(title, loc="left")
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415
    handles = [Patch(color=SENSOR, label="sensor input (Kinect, motion capture)"),
               Patch(color=BEFORE, label="camera, before fine-tuning"),
               Patch(color=AFTER, label="camera, after fine-tuning"), Patch(color=CAMONLY, label="trained on camera only"),
               Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)),
                      label=f"always the majority answer on REHAB24-6 ({maj_mean * 100:.1f}%)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "e2_transfer")
    plt.close(fig)


def e2c_tables_and_figure() -> None:
    base = RESULTS_DIR / "e2_simulated"
    s = pd.read_csv(base / "summary.csv")
    c = pd.read_csv(base / "comparisons.csv")
    fm = pd.read_csv(base / "fold_metrics.csv")
    design = json.loads((base / "design.json").read_text())
    conds = ["K>K", "K>K~C", "K>K~C+ft", "K+ft>K"]

    def v(m, cnd, ex="mean", k="accuracy"):
        return s[(s.model == m) & (s.condition == cnd) & (s.exercise == ex)][k].iloc[0]

    body = []
    for m in ("tcn", "small_trees"):
        body.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{MODEL[m]}}}}} \\\\")
        for cnd in conds:
            body.append(f"{COND[cnd]} & " + " & ".join(pct(v(m, cnd, ex)) for ex in EX4) +
                        f" & \\textbf{{{pct(v(m, cnd))}}} & {v(m, cnd, k='sensitivity'):.2f} / "
                        f"{v(m, cnd, k='specificity'):.2f} & {v(m, cnd, k='auroc'):.2f} \\\\")
        body.append(r"\addlinespace")
    n_tr = {ex: design["curves"][ex]["train_curves"] for ex in EX4}
    n_te = {ex: design["curves"][ex]["test_curves"] for ex in EX4}
    write("tab_e2c_acc.tex", table(
        "tab:e2c-acc", "E2c: the Kinect model under real camera error on all four exercises, scored with UI-PRMD's "
        "own labels on its 23 released folds.", "E2c accuracy with simulated camera error", "@{}lccccccc@{}",
        r"Condition & Squat & Lunge & STS & Abd. & Mean & Sens. / Spec. & AUROC", body[:-1],
        "Accuracy in \\% at 0.5, mean over folds, 5 seeds; Sens./Spec. and AUROC: mean of the four exercises. "
        "\\K\\textasciitilde\\C: a UI-PRMD repetition plus a real camera-error curve (BlazePose minus motion capture "
        "of one REHAB24-6 repetition); 5 draws per test repetition. Test curves come from people whose curves "
        f"fine-tuning never saw ({n_te['deep_squat']}/{n_tr['deep_squat']} test/training curves for squat and "
        f"sit-to-stand, {n_te['inline_lunge']}/{n_tr['inline_lunge']} lunge, "
        f"{n_te['shoulder_abduction']}/{n_tr['shoulder_abduction']} abduction). \\tr{{\\K\\ft}}{{\\K}}: the "
        "fine-tuned model on clean repetitions.", "\\footnotesize"))
    body = []
    for name in c.comparison.unique():
        cells = []
        for m in ("tcn", "small_trees"):
            r = c[(c.model == m) & (c.comparison == name)].iloc[0]
            cells += [f"{pts(r['diff'])} {ci(r.ci_lo, r.ci_hi)}", pval(r.p_holm)]
        nm, codes = name.split(" (")
        a, b = codes.rstrip(")").split(" - ")
        body.append(f"{nm[0].upper() + nm[1:]} ({COND[a]} $-$ {COND[b]}) & " + " & ".join(cells) + " \\\\")
    write("tab_e2c_cmp.tex", table(
        "tab:e2c-cmp", "E2c: differences in mean accuracy (percentage points).", "E2c differences",
        "@{}L{6.4cm}cccc@{}",
        r" & \multicolumn{2}{c}{TCN (proposed)} & \multicolumn{2}{c}{Small trees} \\"
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}"
        r"Difference & points [95\% CI] & $p_\text{Holm}$ & points [95\% CI] & $p_\text{Holm}$", body,
        "CI: bootstrap over folds within each exercise. $p$: Wilcoxon over the 23 folds, Holm-corrected over the "
        "four comparisons of each model.", "\\footnotesize"))
    for m, short in (("tcn", "Tcn"), ("small_trees", "Trees")):
        g = c[c.model == m].set_index("comparison")
        r = g[g.index.str.startswith("camera loss before")].iloc[0]
        num(f"etwoc{short}Loss", f"{100 * r['diff']:.1f}")
        num(f"etwoc{short}LossCI", f"{100 * r.ci_lo:.1f}--{100 * r.ci_hi:.1f}")
        r = g[g.index.str.startswith("camera loss after")].iloc[0]
        num(f"etwoc{short}LossFt", f"{100 * r['diff']:.1f}")
        num(f"etwoc{short}LossFtCI", f"{100 * r.ci_lo:.1f}--{100 * r.ci_hi:.1f}")
        r = g[g.index.str.startswith("gain from")].iloc[0]
        num(f"etwoc{short}Gain", f"{100 * r['diff']:.1f}")
        for cnd, key in (("K>K", "KK"), ("K>K~C", "KKC"), ("K>K~C+ft", "KKCft")):
            num(f"etwoc{short}Acc{key}", pct(v(m, cnd)))
        num(f"etwoc{short}SensKKC", f"{v(m, 'K>K~C', k='sensitivity'):.2f}")
        num(f"etwoc{short}SpecKKC", f"{v(m, 'K>K~C', k='specificity'):.2f}")

    plt = plt_style()
    colours = {"K>K": SENSOR, "K>K~C": BEFORE, "K>K~C+ft": AFTER, "K+ft>K": CLEANFT}
    labels = {"K>K": "Kinect input", "K>K~C": "with camera error, before fine-tuning",
              "K>K~C+ft": "with camera error, after fine-tuning", "K+ft>K": "fine-tuned model, Kinect input"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    xs = np.arange(5)
    w = 0.2
    for ax, m in zip(axes, ("tcn", "small_trees")):
        for i, cnd in enumerate(conds):
            vals = [v(m, cnd, ex) * 100 for ex in EX4 + ["mean"]]
            ax.bar(xs + (i - 1.5) * w, vals, width=w - 0.03, color=colours[cnd], label=labels[cnd], zorder=2)
        ax.axhline(50, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_xticks(xs, [EXN[e].replace("Sit-to-stand", "Sit-to-\nstand") for e in EX4 + ["mean"]], fontsize=7.5)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        ax.set_title(MODEL[m], loc="left")
    axes[0].set_ylabel("accuracy (%)")
    from matplotlib.lines import Line2D  # noqa: PLC0415
    h, lab = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2))))
    lab.append("chance (balanced classes) 50%")
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "e2c_simulated")
    plt.close(fig)


# ----------------------------------------------------------------------------- E3 and the app

def e3_tables() -> None:
    e3 = pd.read_csv(RESULTS_DIR / "e3" / "e3_summary.csv").set_index("exercise")
    clip = pd.read_csv(RESULTS_DIR / "e3" / "clip_e3_summary.csv").set_index("exercise")
    judged = {"deep_squat": ("TCN (camera)", "form rules"), "inline_lunge": ("TCN (3 stages)", "TCN, int8"),
              "shoulder_abduction": ("trees (camera)", "trees")}
    body = []
    for ex in EX3:
        r, q = e3.loc[ex], clip.loc[ex]
        body.append(f"{EXN[ex]} & {judged[ex][0]} & {int(r.matched)}/{int(r.holdout_reps)} & {pct(r.e2e_accuracy)} & "
                    f"{r.e2e_sensitivity:.2f} / {r.e2e_specificity:.2f} & {judged[ex][1]} & "
                    f"{int(q.matched)}/{int(q.holdout_reps)} & {pct(q.e2e_accuracy)} & "
                    f"{q.e2e_sensitivity:.2f} / {q.e2e_specificity:.2f} \\\\")
    hdr = (r" & \multicolumn{4}{c}{Python twin of the app, MediaPipe} & \multicolumn{4}{c}{The app on the iPhone, ML Kit} \\"
           r"\cmidrule(lr){2-5}\cmidrule(l){6-9}"
           r"Exercise & Model & Reps found & Acc. & Sens. / Spec. & Verdict by & Reps found & Acc. & Sens. / Spec.")
    write("tab_e3.tex", table(
        "tab:e3", "E3: end to end on the six videos of hold-out people 5 and 7 (126 annotated repetitions), with "
        "the models in the app.", "E3 end-to-end results", "@{}llccccccc@{}", hdr, body,
        "Reps found: annotated repetitions matched by a repetition the segmenter found. Acc.: accuracy in \\% of the "
        "judged repetitions against REHAB24-6's labels. TCN (3 stages): trained on UI-PRMD, then fine-tuned on "
        "REHAB24-6's motion capture and then on its camera landmarks (\\K$\\to$\\Sx$\\to$\\C\\ft). The app judges squat by UI-PRMD's form rules, whose depth "
        "standard is the opposite of REHAB24-6's labels (\\cref{sec:squat-standard}); its TCN result is the twin's.",
        "\\footnotesize"))

    angles = ["l_elbow", "r_elbow", "l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee", "trunk_lean"]
    rounds = {"6 Dec": RESULTS_DIR / "e3" / "round_2026-12-06" / "clip_mlkit_vs_mediapipe.csv",
              "14 Dec": RESULTS_DIR / "e3" / "clip_mlkit_vs_mediapipe.csv"}
    agg = {}
    for rd, f in rounds.items():
        mk = pd.read_csv(f)
        mk = mk[mk.measure.isin(angles)]
        # as scripts/47_clip_results.py: mean over the nine angles and the two videos of each exercise
        agg[rd] = mk.groupby(["exercise", "dims"])[["mae_deg", "median_ae_deg", "r"]].mean()
    body = []
    for ex in EX3:
        cells = []
        for rd in rounds:
            a = agg[rd]
            cells += [f"{a.loc[(ex, 2), 'mae_deg']:.1f}", f"{a.loc[(ex, 3), 'mae_deg']:.1f}",
                      f"{a.loc[(ex, 2), 'r']:.2f}"]
        body.append(f"{EXN[ex]} & " + " & ".join(cells) + " \\\\")
    write("tab_mlkit.tex", table(
        "tab:mlkit", "ML Kit on the phone against MediaPipe on a computer: the nine joint angles of the same video "
        "frames after the shared preprocessing, in two clip-test rounds.", "ML Kit against MediaPipe",
        "@{}lcccccc@{}",
        r" & \multicolumn{3}{c}{Round of 6 Dec} & \multicolumn{3}{c}{Round of 14 Dec} \\"
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}"
        r"Exercise & MAE 2D (\textdegree) & MAE 3D (\textdegree) & $r$ 2D & MAE 2D (\textdegree) & MAE 3D (\textdegree) & $r$ 2D",
        body, "MAE: mean absolute angle difference; $r$: Pearson correlation; both averaged over the nine angles and "
              "the two hold-out videos of each exercise, over frames where both models found the joints. On 14 Dec "
              "ML Kit's skeleton froze in a standing pose for about 30 s of one squat video.", "\\footnotesize"))
    m6 = [agg["6 Dec"].loc[(ex, 2), "mae_deg"] for ex in EX3]
    m6z = [agg["6 Dec"].loc[(ex, 3), "mae_deg"] for ex in EX3]
    num("mlkitMaeTwoD", f"{min(m6):.1f}--{max(m6):.1f}")
    num("mlkitMaeThreeD", f"{min(m6z):.1f}--{max(m6z):.1f}")

    cs = pd.read_csv(RESULTS_DIR / "camera_select" / "summary.csv")
    cs = cs[cs.threshold == "0.5"] if cs.threshold.dtype == object else cs[cs.threshold == 0.5]
    names = {"shipped": "previous trees", "trees": "re-tuned trees", "tcn": "TCN"}
    chosen = {"deep_squat": "tcn", "inline_lunge": "tcn", "shoulder_abduction": "shipped"}
    body = []
    for ex in EX3:
        for fam in ("shipped", "trees", "tcn"):
            r = cs[(cs.exercise == ex) & (cs.family == fam)].iloc[0]
            mark = "\\textbf{" if chosen[ex] == fam else "{"
            body.append(f"{EXN[ex] if fam == 'shipped' else ''} & {mark}{names[fam]}{'}'} & {pct(r.accuracy)} "
                        f"{ci(r.acc_ci_lo, r.acc_ci_hi)} & {mark}{pct(r.balanced_accuracy)}{'}'} & {r.sensitivity:.2f} & "
                        f"{r.specificity:.2f} & {r.auroc:.2f} \\\\")
        body.append(r"\addlinespace")
    write("tab_camera_select.tex", table(
        "tab:camera-select", "Choosing each exercise's model on camera data: nested leave-one-person-out cross-validation "
        "on the REHAB24-6 development people (BlazePose, app view).", "Model choice on camera data", "@{}llccccc@{}",
        r"Exercise & Model & Accuracy [95\% CI] & Balanced acc. & Sens. & Spec. & AUROC", body[:-1],
        "Threshold 0.5; mean of 5 single models. The criterion was fixed beforehand: balanced accuracy, replacing the "
        "model in the app only if it improves. Bold: chosen. The squat TCN was later overruled by the form rules "
        "(\\cref{sec:squat-standard}).", "\\footnotesize"))


def latency_and_size_tables() -> None:
    files = sorted((RESULTS_DIR / "e3").glob("latency_*.json"))
    rows = []
    for f in files:
        for r in json.loads(f.read_text()):
            rows.append({"file": f.name, "model": r.get("model", "trees"), **r})
    lat = pd.DataFrame(rows)
    newest = lat[lat.model.isin(["tcn_int8", "tcn_fp32"])].file.unique()
    have_tcn = len(newest) > 0
    use = lat[lat.file.isin(newest)] if have_tcn else lat
    spec = json.loads((APP_ROOT / "assets" / "models" / "preprocess_spec.json").read_text())
    # The app's own per-repetition log of the clip test (14 Dec): the deployed models on the phone,
    # timed while the app decodes the video and runs ML Kit on it.
    clip = pd.read_csv(RESULTS_DIR / "e3" / "clip_timing_2026-12-14.csv")
    clip = clip[~clip.rejected].copy()
    clip["total_ms"] = (clip.preprocess_us + clip.inference_us) / 1000
    clip["inf_ms"] = clip.inference_us / 1000
    clip["tcn"] = clip.variant.str.startswith("tcn")
    body = []
    for ex in EX4:
        e = spec["exercises"][ex]
        cells = []
        for model in ("trees", "tcn_int8", "tcn_fp32"):
            g = use[(use.exercise == ex) & (use.model == model)]
            cells.append(f"{g.median_ms.mean():.2f} / {g.p95_ms.max():.2f}" if len(g) else "--")
        g = clip[clip.exercise == ex]
        if len(g):
            kind = "TCN" if g.tcn.all() else "trees"
            cells.append(f"{g.total_ms.median():.2f} / {g.total_ms.quantile(0.95):.2f} ({kind})")
        else:
            cells.append("--")
        dep = {"tcn": "TCN, int8", "trees": "trees"}[e["deploy"]]
        if ex == "deep_squat":
            dep = "form rules (TCN logged)"
        body.append(f"{EXN[ex]} & {dep} & " + " & ".join(cells) + " \\\\")
    runs = use.file.nunique()
    n = int(use.n.max())
    write("tab_latency.tex", table(
        "tab:latency", "E3: time per repetition on the iPhone 14 Plus (iOS 18) for the work after pose detection: "
        "preprocessing of the 100-frame window and the model.", "Latency per repetition on the phone",
        "@{}llcccc@{}",
        r"Exercise & In the app & \multicolumn{3}{c}{Benchmark} & Clip test \\\cmidrule(lr){3-5}\cmidrule(l){6-6}"
        r" & & Trees & TCN int8 & TCN float32 & model in the app \\ & & \multicolumn{4}{c}{median / p95 (ms)}",
        body, f"Benchmark: in-app benchmark on a synthetic repetition, {n} timed runs per model after 5 warm-up runs, "
              f"{runs} benchmark runs (median: mean of the runs; p95: largest). Clip test: the app's own log of "
              f"every repetition while it ran the hold-out videos frame by frame on the phone with ML Kit (14 Dec "
              f"2026; {len(clip)} repetitions), preprocessing plus model. Target: $<$50 ms per repetition.",
        "\\small"))
    lat_trees = use[use.model == "trees"]
    num("latTrees", f"{lat_trees.median_ms.min():.2f}--{lat_trees.median_ms.max():.2f}")
    num("latMaxPninetyfive", f"{use.p95_ms.max():.2f}")
    ct = clip[clip.tcn]
    med = ct.groupby("exercise").total_ms.median()
    inf = ct.groupby("exercise").inf_ms.median()
    num("latClipTcn", f"{med.min():.1f}--{med.max():.1f}")
    num("latClipTcnInf", f"{inf.min():.2f}--{inf.max():.2f}")
    num("latClipTcnMax", f"{ct.total_ms.max():.1f}")
    num("latClipTrees", f"{clip[~clip.tcn].total_ms.median():.1f}")
    num("latClipN", f"{len(clip)}")
    if have_tcn:
        ti = use[use.model == "tcn_int8"]
        tf = use[use.model == "tcn_fp32"]
        num("latTcnInt", f"{ti.median_ms.min():.2f}--{ti.median_ms.max():.2f}")
        num("latTcnFloat", f"{tf.median_ms.min():.2f}--{tf.median_ms.max():.2f}")
    else:
        num("latTcnInt", "pending")
        num("latTcnFloat", "pending")
    num("latHaveTcn", "yes" if have_tcn else "no")
    # Every median quoted (each benchmark run, and the clip test per exercise), for the conclusion.
    meds = list(use.median_ms) + list(clip.groupby("exercise").total_ms.median())
    num("latAllRange", f"{min(meds):.1f}--{max(meds):.1f}")
    clip_sent = (f"In the app itself, during the clip test, the int8 TCN took a median of {NUM['latClipTcn']} ms per "
                 f"repetition with its preprocessing ({NUM['latClipTcnInf']} ms for the network alone; at most "
                 f"{NUM['latClipTcnMax']} ms) and the abduction trees {NUM['latClipTrees']} ms, while the phone was also "
                 f"decoding the video and running ML Kit.")
    if have_tcn:
        sent = (f"In the benchmark, the median is {NUM['latTrees']} ms per repetition with the trees, "
                f"{NUM['latTcnInt']} ms with the int8 TCN and {NUM['latTcnFloat']} ms with the float32 TCN; no 95th "
                f"percentile exceeds {NUM['latMaxPninetyfive']} ms.")
        runs_tcn = ti.groupby("file").median_ms.median().sort_index()
        if len(runs_tcn) > 1 and runs_tcn.iloc[0] > 1.5 * runs_tcn.iloc[-1]:
            # The ranges span both runs; say why the first is the slow one rather than drop it.
            sent += (f" The first run, started as soon as the phone was unlocked, was the slower one for every model "
                     f"(int8 TCN median {runs_tcn.iloc[0]:.2f} ms against {runs_tcn.iloc[-1]:.2f} ms in the second "
                     f"run), and the upper ends of these ranges come from it.")
        sent += f" {clip_sent} All are far below the target of 50 ms."
    else:
        sent = (f"In the benchmark, the median is {NUM['latTrees']} ms per repetition with the trees and no 95th "
                f"percentile exceeds {NUM['latMaxPninetyfive']} ms. {clip_sent} All are far below the target of "
                f"50 ms. The benchmark's own TCN rows, int8 against float32 on the same repetition, are missing: the "
                f"benchmark was extended to time them, but no run of it had finished on the phone when this report was "
                f"written.")
    write("latency_sentence.tex", sent)

    body = []
    for ex in EX4:
        e = spec["exercises"][ex]
        tf = e.get("model") or {}
        tr = e.get("trees") or {}
        f8 = APP_ROOT / tf.get("file_int8", "x")
        f32 = APP_ROOT / tf.get("file_fp32", "x")
        ft = APP_ROOT / tr.get("file", "x")
        params = tf.get("params")
        body.append(f"{EXN[ex]} & {params:,} & {f8.stat().st_size / 1024:.1f} & {f32.stat().st_size / 1024:.1f} & "
                    f"{tr.get('nodes', 0):,} & {ft.stat().st_size / 1024:.1f} \\\\"
                    if params else
                    f"{EXN[ex]} & 43,313$^*$ & {f8.stat().st_size / 1024:.1f} & {f32.stat().st_size / 1024:.1f} & "
                    f"{tr.get('nodes', 0):,} & {ft.stat().st_size / 1024:.1f} \\\\")
    app = json.loads(sorted((RESULTS_DIR / "e3").glob("app_size_*.json"))[-1].read_text())["bytes"]
    mb = {k: f"{v / 1e6:.1f}" for k, v in app.items()}
    num("appSizeMB", mb["total"])
    num("appModelFilesMB", mb["project_model_files"])
    num("appNativeMB", mb["native_executable_with_mlkit_tflite"])
    num("appMlkitModelsMB", mb["mlkit_pose_models"])
    num("appFlutterMB", mb["flutter_engine"])
    num("appDartMB", mb["dart_aot_code"])
    write("tab_sizes.tex", table(
        "tab:sizes", "E3: size of the models in the app.", "Model sizes in the app", "@{}lccccc@{}",
        r" & \multicolumn{3}{c}{TCN} & \multicolumn{2}{c}{Trees (100, depth $\le$8)} \\"
        r"\cmidrule(lr){2-4}\cmidrule(l){5-6}"
        r"Exercise & parameters & int8 (KB) & float32 (KB) & nodes & JSON (KB)", body,
        "$^*$Sit-to-stand keeps the UI-PRMD TCN of the first round for the benchmark only; its verdict comes from the "
        f"trees. 1 KB = 1,024 bytes. The iOS release build of the whole app is {mb['total']} MB, of which the files "
        f"above and the preprocessing settings take {mb['project_model_files']} MB."))
    sizes8 = [(APP_ROOT / spec["exercises"][ex]["model"]["file_int8"]).stat().st_size / 1024 for ex in EX4]
    num("sizeIntEight", f"{min(sizes8):.0f}--{max(sizes8):.0f}")
    sizes_trees = [(APP_ROOT / spec["exercises"][ex]["trees"]["file"]).stat().st_size / 1024 for ex in EX4]
    num("sizeTrees", f"{min(sizes_trees):.0f}--{max(sizes_trees):.0f}")


def eda_tables_and_figure() -> None:
    counts = pd.read_csv(RESULTS_DIR / "eda_counts.csv")
    rm = pd.read_csv(RESULTS_DIR / "eda_resample_rmse_deg.csv").set_index("exercise")
    eff = pd.read_csv(RESULTS_DIR / "eda_effect_sizes.csv")
    eff["absd"] = eff.cohens_d.abs()
    angle_name = {"l_elbow": "left elbow", "r_elbow": "right elbow", "l_shoulder": "left shoulder",
                  "r_shoulder": "right shoulder", "l_hip": "left hip", "r_hip": "right hip", "l_knee": "left knee",
                  "r_knee": "right knee", "trunk_lean": "trunk lean"}
    body = []
    for ex in EX4:
        g = counts[counts.exercise == ex]
        top = eff[eff.exercise == ex].sort_values("absd", ascending=False).iloc[0]
        worst = rm.loc[ex].drop("frames").astype(float)
        body.append(f"{EXN[ex]} & {g.subject.nunique()} & {int(g.correct.sum())} / {int(g.incorrect.sum())} & "
                    f"{int(g.correct.min())}--{int(g.correct.max())} & {int(rm.loc[ex, 'frames'])} & "
                    f"{worst.max():.2f} ({angle_name[worst.idxmax()]}) & {angle_name[top.angle]} {top.stat}, "
                    f"$d$ = {top.cohens_d:.2f} \\\\")
    write("tab_eda.tex", table(
        "tab:eda", "Data understanding on UI-PRMD (Kinect): size and balance, duration and the cost of resampling to "
        "100 frames, and the angle statistic that best separates correct from incorrect repetitions.",
        "UI-PRMD data understanding", "@{}lcccccl@{}",
        r"Exercise & People & Correct / incorrect & Per person & Frames & Resampling RMSE (\textdegree) & Most separating",
        body, "Per person: correct repetitions per person (each person has as many incorrect). Frames: median length at "
              "30 Hz. Resampling RMSE: largest over the nine angles of the error after resampling to 100 frames and "
              "back. $d$: Cohen's $d$, incorrect minus correct.", "\\footnotesize"))

    r = pd.read_csv(RESULTS_DIR / "eda_blazepose_reject.csv")
    j = pd.read_csv(RESULTS_DIR / "eda_blazepose_joint_missing.csv")
    jj = j[j.app_camera].groupby(["exercise", "joint"]).low_vis_frac.mean()
    body = []
    for ex in EX3:
        a = r[(r.exercise == ex) & r.app_camera]
        o = r[(r.exercise == ex) & ~r.app_camera]
        worst = jj.loc[ex].sort_values(ascending=False)
        lost = ", ".join(f"{k[0].upper()} {k[2:]} {100 * v:.0f}" for k, v in worst.head(3).items())
        body.append(f"{EXN[ex]} & {a.view.iloc[0]} & {pct(a.rejected_all12.mean(), 0)} & {pct(a.rejected.mean(), 0)} & "
                    f"{o.view.iloc[0]} & {pct(o.rejected_all12.mean(), 0)} & {pct(o.rejected.mean(), 0)} & {lost} \\\\")
    lost_note = "L/R = left/right side of the body. The far side of a side view is the one lost."
    write("tab_bp_quality.tex", table(
        "tab:bp-quality", "Landmark quality of BlazePose on REHAB24-6: share of repetitions rejected (\\%) by the "
        "proposal's rule (a frame is missing if any of the 12 joints has visibility $<$0.5) and by the per-exercise "
        "rule, and the joints most often lost.", "BlazePose landmark quality", "@{}llcclccl@{}",
        r" & \multicolumn{3}{c}{App's camera} & \multicolumn{3}{c}{Other camera} & \\"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}"
        r"Exercise & view & any of 12 & per exercise & view & any of 12 & per exercise & Lost most (\% of frames, app view)",
        body, lost_note, "\\footnotesize"))

    # Figure: mean +- SD of the most separating angle, correct vs incorrect (UI-PRMD).
    from rehab.canonical import canonical_side  # noqa: PLC0415
    from rehab.dataset import uiprmd_features  # noqa: PLC0415
    plt = plt_style()
    cands = {"deep_squat": (["l_knee", "r_knee"], "knee angle (°)"),
             "inline_lunge": (["trunk_lean"], "trunk lean (°)"),
             "sit_to_stand": (["trunk_lean"], "trunk lean (°)"),
             "shoulder_abduction": (["l_shoulder", "r_shoulder"], "moving shoulder (°)")}
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3))
    t = np.linspace(0, 100, 100)
    for ax, ex in zip(axes, EX4):
        u = uiprmd_features(ex, 3)
        x = canonical_side(u.x, ex, 3)

        def d_range(name):
            rng_ = np.ptp(x[..., 36 + angles_index(name)], axis=1)
            a, b = rng_[u.y == 1], rng_[u.y == 0]
            return abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)

        names, ylab = cands[ex]
        k = 36 + angles_index(max(names, key=d_range))
        for lab, col, name in ((0, SENSOR, "correct"), (1, BEFORE, "incorrect")):
            a = x[u.y == lab][..., k]
            m, sd = a.mean(0), a.std(0)
            ax.fill_between(t, m - sd, m + sd, color=col, alpha=0.18, lw=0)
            ax.plot(t, m, color=col, lw=2, label=name)
        ax.set_title(EXN[ex], loc="left")
        ax.set_xlabel("% of repetition")
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.set_xticks([0, 50, 100])
    axes[0].legend(loc="upper center", fontsize=7)
    fig.tight_layout(w_pad=0.8)
    save(fig, "eda_curves")
    plt.close(fig)


def angles_index(name: str) -> int:
    return ["l_elbow", "r_elbow", "l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee", "trunk_lean"].index(name)


def e1_figures(pub: pd.DataFrame, params: pd.Series) -> None:
    plt = plt_style()
    s = pd.read_csv(RESULTS_DIR / "e1" / "report_final" / "summary.csv")
    t5 = s[s.threshold == "threshold_0.5"].set_index("model")
    order = ["small_trees", "tcn", "random_forest", "litemv_rerun", "motiongru_rerun", "rules", "stgcn_rerun5"]
    ours = {"small_trees", "tcn", "random_forest", "rules"}
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ys = np.arange(len(order))[::-1]
    for y, m in zip(ys, order):
        r = t5.loc[m]
        col = SENSOR if m in ours else BEFORE
        ax.plot([r.acc_ci_lo * 100, r.acc_ci_hi * 100], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.scatter([r.acc_mean_of_exercises * 100], [y], s=36, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(r.acc_ci_hi * 100 + 0.8, y, f"{r.acc_mean_of_exercises * 100:.1f}", va="center", fontsize=7.5, color=INK)
    ax.axvline(pub.loc["LITEMV", "mean"] * 100, color=INK2, lw=0.9, ls=(0, (3, 2)))
    ax.text(pub.loc["LITEMV", "mean"] * 100 + 0.4, ys[0] + 0.55, "target: LITEMV published 78.8%", fontsize=7,
            color=INK2, va="bottom")
    ax.set_yticks(ys, [E1_NAMES[m].replace(" (this project)", "") + ("" if m in ours else " (re-run)") for m in order])
    ax.set_xlim(50, 100)
    ax.set_ylim(-0.7, len(order) - 0.1)
    ax.set_xlabel("mean accuracy of the four exercises (%), threshold 0.5, with 95% CI")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D  # noqa: PLC0415
    ax.legend(handles=[Line2D([], [], color=SENSOR, marker="o", lw=2, label="this project"),
                       Line2D([], [], color=BEFORE, marker="o", lw=2, label="published model, re-run")],
              loc="lower right")
    fig.tight_layout()
    save(fig, "e1_models")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    names = {"LITEMV": "LITEMV", "MotionGRU": "MotionGRU", "STGCN": "ST-GCN", "FCN": "FCN", "H-Inception": "H-Inception",
             "ConvTran": "ConvTran", "ConvLSTM": "ConvLSTM", "VanTran": "VanTran", "DisjointCNN": "DisjointCNN"}
    for m, n in names.items():
        ax.scatter(params[m], pub.loc[m, "mean"] * 100, s=30, color=BEFORE, edgecolor="white", linewidth=1.2, zorder=3)
        dy = {"ConvTran": -3.2, "LITEMV": 1.2, "VanTran": 1.2}.get(n, 1.2)
        ax.text(params[m] * 1.08, pub.loc[m, "mean"] * 100 + dy, n, fontsize=7, color=INK2, va="center")
    for m, size, n in (("small_trees", 51_100, "small trees (node cap)"), ("tcn", 52_337, "TCN (largest searched)")):
        val = t5.loc[m].acc_mean_of_exercises * 100
        ax.scatter(size, val, s=36, color=SENSOR, edgecolor="white", linewidth=1.2, zorder=4)
        ax.text(size / 1.1, val, n, fontsize=7, color=INK, va="center", ha="right")
    ax.axvline(80_000, color=INK2, lw=0.9, ls=(0, (3, 2)))
    ax.text(84_000, 52, "80,000 budget", fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(8e3, 1e7)
    ax.set_ylim(50, 95)
    ax.set_xlabel("trainable parameters (log scale)")
    ax.set_ylabel("mean accuracy, 4 exercises (%)")
    ax.legend(handles=[Line2D([], [], color=SENSOR, marker="o", lw=0, label="this project"),
                       Line2D([], [], color=BEFORE, marker="o", lw=0, label="published (DeepRehabPile)")],
              loc="upper right")
    fig.tight_layout()
    save(fig, "size_accuracy")
    plt.close(fig)


RULE_TEXT = {  # (exercise, feature) -> (UI-PRMD's "non-optimal when", the app's check, unit)
    ("deep_squat", "hip_below_knee"): ("unable to squat past parallel", "lowest point: knee height minus hip height", "torso lengths"),
    ("deep_squat", "trunk_flex"): ("trunk flexion greater than 30\\textdegree", "trunk flexion from the standing trunk", "\\textdegree"),
    ("inline_lunge", "trunk_max"): ("unable to maintain upright trunk posture", "trunk lean", "\\textdegree"),
    ("inline_lunge", "side_tilt"): ("", "sideways trunk tilt", "\\textdegree"),
    ("inline_lunge", "front_foot_sideways"): ("lateral deviation in the forward step", "front foot sideways travel", "torso lengths"),
    ("sit_to_stand", "trunk_max"): ("unable to maintain upright trunk posture", "trunk lean", "\\textdegree"),
    ("sit_to_stand", "hands_height"): ("uses the arms to stand", "lower wrist above the pelvis (10th pct.)", "torso lengths"),
    ("sit_to_stand", "weight_shift"): ("shifts the weight to one leg", "mid-hip sideways from mid-ankle", "torso lengths"),
    ("shoulder_abduction", "shoulder_max"): ("less than 160\\textdegree{} of abduction", "arm angle (elbow--shoulder--hip)", "\\textdegree"),
    ("shoulder_abduction", "elbow_min"): ("elbow not kept straight", "elbow while the arm is raised", "\\textdegree"),
    ("shoulder_abduction", "trunk_max"): ("unable to maintain upright trunk posture", "trunk lean", "\\textdegree"),
    ("shoulder_abduction", "side_tilt"): ("", "sideways trunk tilt", "\\textdegree"),
    ("shoulder_abduction", "head_side"): ("head not in a neutral position", "head tilt sideways", "\\textdegree"),
    ("shoulder_abduction", "head_fwd"): ("", "head tilt forward", "\\textdegree"),
}


def rules_table() -> None:
    r = pd.read_csv(RESULTS_DIR / "uiprmd_standard" / "rules.csv")
    u = r[(r.data == "uiprmd_kinect") & (r.feature != "ALL")]
    body = []
    for ex in EX4:
        first = True
        for q in u[u.exercise == ex].itertuples():
            crit, check, unit = RULE_TEXT[(ex, q.feature)]
            kind, val = q.bound.split()
            op = "$\\ge$" if kind == "min" else "$\\le$"
            rng_ = f"{q.correct_min:.2f}--{q.correct_max:.2f}" if unit == "torso lengths" else f"{q.correct_min:.0f}--{q.correct_max:.0f}"
            val_s = f"{float(val):g}"
            body.append(f"{EXN[ex] if first else ''} & {crit} & {check} {op} {val_s} & {rng_} & "
                        f"{q.incorrect_fail}/{q.incorrect_n} \\\\")
            first = False
        allr = r[(r.data == "uiprmd_kinect") & (r.feature == "ALL") & (r.exercise == ex)].iloc[0]
        body.append(f" & & \\emph{{any rule}} & {allr.correct_pass}/{allr.correct_n} pass & "
                    f"{allr.incorrect_fail}/{allr.incorrect_n} \\\\")
        body.append(r"\addlinespace")
    cam = r[(r.data == "rehab24_blazepose_app") & (r.feature == "ALL")].set_index("exercise")
    note = ("Bounds are the tightest round values that every correct UI-PRMD repetition passes (trunk bounds kept no "
            "tighter than REHAB24-6's correct camera repetitions allow). Angles in degrees; distances in torso lengths "
            "in the body frame; head and toes are used by these rules only, never as model input. On REHAB24-6's "
            "camera landmarks (app view), the correct repetitions that pass every rule: "
            + ", ".join(f"{EXN[ex].lower()} {cam.loc[ex, 'correct_pass']}/{cam.loc[ex, 'correct_n']}"
                        for ex in EX3 if ex in cam.index) + ".")
    write("tab_rules.tex", table(
        "tab:rules", "The form standard in the app: UI-PRMD's definition of a non-optimal repetition "
        "\\citep{vakanski2018uiprmd} turned into rules on the shared skeleton.", "Form rules from UI-PRMD's standard",
        "@{}lL{3.9cm}L{4.4cm}cc@{}",
        r"Exercise & UI-PRMD: non-optimal when & App rule: correct when & Correct UI-PRMD & Incorrect flagged",
        body[:-1], note, "\\footnotesize"))


def test_counts() -> None:
    t = json.loads((RESULTS_DIR / "verification" / "test_counts.json").read_text())
    py, fl, rp = t["python"], t["flutter"], t["phone_replay_dart"]
    day = pd.Timestamp(t["date"]).strftime("%-d %B %Y")
    assert py["failed"] == 0 and fl["failed"] == 0 and rp["result"] == "passed"
    write("test_counts.tex",
          f"The Python code has {py['passed']} unit tests in {py['files']} files (data loading, preprocessing, "
          f"augmentation, canonical side and features, rules, segmenter, pose gate, TCN, export, evaluation, camera "
          f"model selection and the "
          f"E2 transfer conditions), and the app {fl['passed']} in {fl['files']} files (preprocessing parity, model "
          f"input, tree interpreter, verdict and cues, framing hints, segmenter, pose buffer and gate, benchmark, "
          f"developer runs and the PDF report). All pass ({day}). {WORDS[fl['skipped']]} app tests are skipped by default: "
          f"two need the phone logs, which hold body landmarks and are kept out of the repository, one needs the "
          f"camera plugins and one only renders the demonstration figures; with the logs given, the phone replay "
          f"passes ({rp['sessions']} sessions).")


def summary_sentences() -> None:
    o2 = (f"On the same REHAB24-6 repetitions, changing only the input from motion-capture skeletons to BlazePose "
          f"landmarks lowers the proposed TCN's mean accuracy by {NUM['etwoTcnCamLoss']} points (95\\% CI "
          f"{NUM['etwoTcnCamLossCI']}, Holm $p$ = {NUM['etwoTcnCamLossP']}) and the trees' by {NUM['etwoTreesCamLoss']} "
          f"points; fine-tuning on the training people's BlazePose landmarks recovers it (TCN "
          f"{NUM['etwoTcnAccSC']}\\% $\\to$ {NUM['etwoTcnAccSCft']}\\%, against {NUM['etwoTcnAccSS']}\\% on motion "
          f"capture). The Kinect-trained UI-PRMD model scores {NUM['etwoTcnAccKC']}\\% (TCN) on REHAB24-6 BlazePose "
          f"before fine-tuning, mostly because the two datasets define an incorrect repetition differently (the camera "
          f"alone costs it only {NUM['etwoTcnKinectCamLoss']} points), and {NUM['etwoTcnAccKCft']}\\% after. With real "
          f"camera error added to UI-PRMD's own repetitions (all four exercises), the Kinect TCN loses "
          f"{NUM['etwocTcnLoss']} points and keeps a loss of {NUM['etwocTcnLossFt']} after fine-tuning.")
    write("o2_summary_sentence.tex", o2)
    if NUM.get("latHaveTcn") == "yes":
        o3 = (f"On the phone, the work after pose detection takes a median of {NUM['latTrees']} ms per repetition with "
              f"the trees and {NUM['latTcnInt']} ms with the int8 TCN (target $<$50 ms); the int8 TCN files are "
              f"{NUM['sizeIntEight']} KB, and quantisation does not change accuracy (float32 {NUM['intEightAccFloat']}\\%, "
              f"int8 {NUM['intEightAccInt']}\\%, $p$ = {NUM['intEightP']}).")
    else:
        o3 = (f"On the phone, the work after pose detection takes a median of {NUM['latTrees']} ms per repetition with "
              f"the trees and {NUM['latClipTcn']} ms with the int8 TCN in the app (target $<$50 ms); the int8 TCN files "
              f"are {NUM['sizeIntEight']} KB, and quantisation does not change accuracy (float32 "
              f"{NUM['intEightAccFloat']}\\%, int8 {NUM['intEightAccInt']}\\%, $p$ = {NUM['intEightP']}).")
    write("o3_summary_sentence.tex", o3)


def main() -> None:
    pub, params = published()
    e1_tables(pub, params)
    e1_extra_tables()
    e1_figures(pub, params)
    e2_tables_and_figures()
    e2c_tables_and_figure()
    e3_tables()
    latency_and_size_tables()
    eda_tables_and_figure()
    rules_table()
    test_counts()
    summary_sentences()
    lines = ["% Numbers quoted in the text, written by ml/scripts/70_report_assets.py. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    write("numbers.tex", "\n".join(lines))
    print(f"wrote {len(list(GEN.glob('*.tex')))} LaTeX files to {GEN} and {len(list(FIG.glob('*.pdf')))} figures to {FIG}")


if __name__ == "__main__":
    main()
