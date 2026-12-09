"""Paper 4 figures: acquisition-confound map, leakage (RQ1), feature-set comparison (RQ2/3), confusion matrices.
Outputs: figures/paper4/fig{1..4}_*.pdf/.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from figstyle import BLUE, INK, INK2, MUTED, ORANGE, SEQ, W1, W2, save  # noqa: E402

R = ROOT / "results" / "paper4"; OUT = ROOT / "figures" / "paper4"
GROUPS = ["NM", "KOA_EL", "KOA_MD", "KOA_SV", "PD_ML", "PD_MD", "PD_SV"]
GLAB = {"NM": "Healthy", "KOA_EL": "KOA early", "KOA_MD": "KOA moderate", "KOA_SV": "KOA severe", "PD_ML": "PD mild",
        "PD_MD": "PD moderate", "PD_SV": "PD severe"}


def fig1_confounds():
    n = pd.read_csv(R / "explore" / "nuisance_by_clip.csv"); n = n[n.bytes > 0]
    n["day"] = (pd.to_datetime(n.rec_date) - pd.Timestamp("2019-06-12")).dt.days
    d = pd.read_csv(R / "explore" / "demographics.csv")
    panels = [("Re-encoded\n30 fps clips (%)", n.groupby("group").reencoded_30fps.mean() * 100),
              ("Recording day\n(days after 12 Jun 2019)", n.groupby("group").day),
              ("Median clip\nduration (s)", n.groupby("group").duration_s.median()),
              ("Age\n(years)", d.groupby("group").age)]
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.3), sharey=True)
    for ax, (ttl, s) in zip(axs, panels):
        for i, g in enumerate(GROUPS):
            c = INK if g == "NM" else (BLUE if g.startswith("KOA") else ORANGE)
            if hasattr(s, "get_group"):
                v = s.get_group(g).dropna().values
                ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), s=6, color=c, alpha=0.5, lw=0)
                ax.plot(np.median(v), i, "|", color=c, ms=10, mew=1.8)
            else:
                ax.barh(i, s.get(g, np.nan), height=0.55, color=c)
        ax.set_title(ttl, fontsize=7.5); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(GROUPS))); axs[0].set_yticklabels([GLAB[g] for g in GROUPS]); axs[0].invert_yaxis()
    fig.subplots_adjust(wspace=0.12)
    save(fig, OUT, "fig1_acquisition_confounds")


def fig2_leakage():
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    for k, (tag, lab) in enumerate((("primary_lr", "Logistic regression"), ("primary_rf", "Random forest"))):
        r = pd.read_csv(R / tag / "rq1_leakage.csv").set_index("split")
        for j, (split, c, mk, sl) in enumerate((("random_pass", ORANGE, "s", "Random pass split (prior work)"),
                                                 ("grouped_person", BLUE, "o", "Person-grouped split"))):
            y = k + (j - 0.5) * 0.3; m, sd = r.loc[split, "ba_mean"], r.loc[split, "ba_sd"]
            ax.plot([m - sd, m + sd], [y, y], color=c, lw=1.2, solid_capstyle="round")
            ax.plot(m, y, mk, color=c, ms=5.5, mec="white", mew=1.0, label=sl if k == 0 else None)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Logistic\nregression", "Random\nforest"]); ax.invert_yaxis()
    ax.axvline(1 / 3, color=MUTED, lw=0.9, ls=(0, (2, 2)))
    ax.set_xlim(0.3, 1.0); ax.set_xlabel("Balanced accuracy, gait features (mean ± SD, 20 seeds)"); ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=1)
    save(fig, OUT, "fig2_leakage_random_vs_grouped")


def fig3_models():
    order = [("majority", "Majority class"), ("A_age_sex", "Age + sex"), ("N_nuisance", "Recording conditions only"),
             ("G_gait", "Gait features only"), ("AG_age_sex_gait", "Age + sex + gait")]
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for k, (tag, c, mk, lab) in enumerate((("primary_lr", BLUE, "o", "Logistic regression"), ("primary_rf", ORANGE, "s", "Random forest"))):
        r = pd.read_csv(R / tag / "rq23_models.csv").set_index("model")
        for i, (m, _) in enumerate(order):
            y = i + (k - 0.5) * 0.3
            ax.plot([r.loc[m, "ba_lo"], r.loc[m, "ba_hi"]], [y, y], color=c, lw=1.2, solid_capstyle="round")
            ax.plot(r.loc[m, "ba_vote"], y, mk, color=c, ms=5.5, mec="white", mew=1.0, label=lab if i == 0 else None)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([l for _, l in order]); ax.invert_yaxis()
    ax.axvline(1 / 3, color=MUTED, lw=0.9, ls=(0, (2, 2)))
    ax.set_xlim(0.25, 1.02); ax.set_xlabel("Person-level balanced accuracy (95% CI)"); ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.25), ncol=2)
    save(fig, OUT, "fig3_feature_sets")


def fig4_confusion():
    fig, axs = plt.subplots(1, 2, figsize=(W1 + 0.4, 1.9))
    for ax, (m, ttl) in zip(axs, (("N_nuisance", "Recording conditions"), ("G_gait", "Gait features"))):
        cm = pd.read_csv(R / "primary_lr" / f"confusion_{m}.csv", index_col=0)
        frac = cm.div(cm.sum(1), axis=0).values
        ax.imshow(frac, cmap=SEQ, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(cm.values[i, j]), ha="center", va="center", fontsize=7.5,
                        color="white" if frac[i, j] > 0.55 else INK)
        ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(["KOA", "PD", "Healthy"])
        ax.set_yticklabels(["KOA", "PD", "Healthy"]); ax.set_title(ttl); ax.grid(False)
        ax.set_xlabel("Predicted")
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_ylabel("True")
    fig.subplots_adjust(wspace=0.45)
    save(fig, OUT, "fig4_confusion_matrices")


if __name__ == "__main__":
    fig1_confounds(); fig2_leakage(); fig3_models(); fig4_confusion()
    print("paper 4 figures ->", OUT)
