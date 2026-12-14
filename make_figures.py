import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans"})
NAME = {"popularity": "Popularity", "recurrence+popularity": "Recurrence + popularity", "logreg": "Logistic regression",
        "xgboost": "XGBoost", "mlp_features": "MLP (features only)", "gcn": "Homogeneous GCN", "multiplex_rgcn": "Multiplex R-GCN",
        "hetsage": "Typed GraphSAGE", "hgt": "HGT", "han": "HAN", "tkg_lite": "RE-GCN-style (lite)",
        "hcg_dot": "HCG, dot-product decoder", "hcg_norec": "HCG w/o recurrence", "hcg": "HCG (reference)"}
METHODS = list(NAME)
GROUP = {"popularity": "h", "recurrence+popularity": "h", "logreg": "t", "xgboost": "t", "mlp_features": "t",
         "gcn": "g", "multiplex_rgcn": "g", "hetsage": "g", "hgt": "g", "han": "g", "tkg_lite": "g",
         "hcg_dot": "a", "hcg_norec": "a", "hcg": "r"}
GC = {"h": "#9e9e9e", "t": "#4c8fbd", "g": "#7aa874", "a": "#d9a441", "r": "#c0392b"}
GL = {"h": "Heuristic", "t": "Tabular / no graph", "g": "Graph baseline", "a": "HCG ablation", "r": "HCG (reference)"}

rr = pd.read_csv(f"{D}/v2_random.csv"); rt = pd.read_csv(f"{D}/v2_temporal.csv")

def ci(x):
    x = np.asarray(x); return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))

# ---------- Fig. 2: model comparison ----------
fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4))
for j, (df, title) in enumerate([(rr, "Random split (20 splits)"), (rt, "Temporal split (5 origins x 5 seeds)")]):
    for i, (met, lab) in enumerate([("hard_auc", "Hard-negative ROC-AUC"), ("mrr", "Filtered MRR")]):
        ax = axs[i, j]; g = df.groupby("model")[met].agg(["mean", "std"]).loc[METHODS[::-1]]
        y = np.arange(len(g)); cols = [GC[GROUP[m]] for m in g.index]
        ax.barh(y, g["mean"], xerr=g["std"], color=cols, edgecolor="none", height=0.7, error_kw=dict(lw=0.7, capsize=1.5))
        ax.set_yticks(y); ax.set_yticklabels([NAME[m] for m in g.index] if j == 0 else [])
        lo = 0.45 if met == "hard_auc" else 0.0
        ax.set_xlim(lo, (g["mean"] + g["std"]).max() * 1.04 if met == "mrr" else 0.80)
        if met == "hard_auc": ax.axvline(0.5, color="k", lw=0.6, ls=":")
        ax.set_xlabel(lab); ax.set_title(f"({'abcd'[i*2+j]}) {title}", loc="left")
        for k, v in enumerate(g["mean"]): ax.text(v + (g["std"].iloc[k]) + 0.004 * (1 if met == "hard_auc" else 0.1), k, f"{v:.3f}", va="center", fontsize=5.8)
hs = [plt.Rectangle((0, 0), 1, 1, color=GC[k]) for k in GL]
fig.legend(hs, GL.values(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005))
plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(f"{OUT}/fig_model_comparison.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig. 3: ablations ----------
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[0.75, 1.7, 0.75]))
def paired_bars(ax, models, title):
    x = np.arange(len(models)); w = 0.38
    for k, (df, lab, c) in enumerate([(rr, "Random", "#4c8fbd"), (rt, "Temporal", "#d9a441")]):
        g = df.groupby("model").hard_auc.agg(["mean", "std"]).loc[models]
        ax.bar(x + (k - 0.5) * w, g["mean"], w, yerr=g["std"], color=c, label=lab, error_kw=dict(lw=0.7, capsize=1.5))
    ax.set_xticks(x); ax.set_xticklabels([NAME[m].replace(" (reference)", "").replace("HCG, dot-product decoder", "Dot product\ndecoder").replace("HCG w/o recurrence", "w/o\nrecurrence").replace("Homogeneous GCN", "Homog.\nGCN").replace("Multiplex R-GCN", "Multiplex\nR-GCN").replace("Typed GraphSAGE", "Typed\nSAGE") for m in models], fontsize=6.5)
    ax.set_ylim(0.45, 0.78); ax.axhline(0.5, color="k", lw=0.6, ls=":"); ax.set_title(title, loc="left")
paired_bars(axs[0], ["hcg_dot", "hcg"], "(a) Decoder"); axs[0].set_ylabel("Hard-negative ROC-AUC")
axs[0].set_xticklabels(["Dot product", "MLP (HCG)"], fontsize=6.5)
paired_bars(axs[1], ["gcn", "multiplex_rgcn", "hetsage", "hgt", "han", "hcg"], "(b) Graph formulation")
axs[1].set_xticklabels(["GCN", "Multiplex\nR-GCN", "Typed\nSAGE", "HGT", "HAN", "HCG"], fontsize=5.8)
paired_bars(axs[2], ["hcg_norec", "hcg"], "(c) Recurrence edges")
axs[2].set_xticklabels(["Without", "With (HCG)"], fontsize=6.5)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
plt.tight_layout(); plt.savefig(f"{OUT}/fig_ablation.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig. 4: stability ----------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.9))
jit = np.random.RandomState(0); ORIG = sorted(rt.origin.unique()); OC = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
for k, (df, title) in enumerate([(rr, "(a) Random split, 20 splits"), (rt, "(b) Temporal split, 5 origins x 5 seeds")]):
    order = df.groupby("model").hard_auc.median().sort_values().index
    for i, m in enumerate(order):
        d = df[df.model == m]
        if k == 0: ax[k].scatter(d.hard_auc, i + jit.uniform(-.17, .17, len(d)), s=7, alpha=.65, color=GC[GROUP[m]], lw=0)
        else:
            for j, o in enumerate(ORIG):
                dd = d[d.origin == o]
                ax[k].scatter(dd.hard_auc, i + jit.uniform(-.17, .17, len(dd)), s=7, alpha=.8, color=OC[j], lw=0,
                              label=f"origin {o:.2f}" if i == 0 else None)
        ax[k].plot([d.hard_auc.median()] * 2, [i - .32, i + .32], "k-", lw=1.2)
    ax[k].set_yticks(range(len(order))); ax[k].set_yticklabels([NAME[m] for m in order])
    ax[k].set_xlabel("Hard-negative test ROC-AUC"); ax[k].set_title(title, loc="left"); ax[k].axvline(0.5, color="k", lw=0.5, ls=":")
ax[1].legend(loc="lower right", frameon=True, fontsize=6, markerscale=1.4)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_stability.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig. 5: robustness ----------
de = pd.read_csv(f"{D}/v2_data_efficiency.csv")
P = pd.concat([pd.read_csv(f"{D}/v2_random_pairs.csv").assign(split="random"), pd.read_csv(f"{D}/v2_temporal_pairs.csv").assign(split="temporal")])
P["win"] = (P.s_pos > P.s_hard) + 0.5 * (P.s_pos == P.s_hard)
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
DE = ["popularity", "xgboost", "mlp_features", "multiplex_rgcn", "hgt", "hcg"]
DEC = {"popularity": "#9e9e9e", "xgboost": "#4c8fbd", "mlp_features": "#2c5d84", "multiplex_rgcn": "#7aa874", "hgt": "#3d7a37", "hcg": "#c0392b"}
for m in DE:
    g = de[de.model == m].groupby("frac").hard_auc; mu = g.mean(); h = g.apply(ci)
    axs[0].plot(mu.index * 100, mu, marker="o", ms=2.5, lw=1, color=DEC[m], label=NAME[m].replace(" (reference)", ""))
    axs[0].fill_between(mu.index * 100, mu - h, mu + h, color=DEC[m], alpha=0.12, lw=0)
axs[0].set_xlabel("Training edges used (%)"); axs[0].set_ylabel("Hard-negative ROC-AUC"); axs[0].set_title("(a) Data efficiency (random)", loc="left")
axs[0].legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
EM = ["popularity", "xgboost", "multiplex_rgcn", "hgt", "hcg"]
x = np.arange(len(EM)); w = 0.2
for k, (sp, hs, lab, c) in enumerate([("random", True, "Random, history", "#4c8fbd"), ("random", False, "Random, cold start", "#a6c8e0"),
                                      ("temporal", True, "Temporal, history", "#d9a441"), ("temporal", False, "Temporal, cold start", "#f0d49b")]):
    v = [P[(P.split == sp) & (P.model == m) & (P.pos_has == hs)].win.mean() for m in EM]
    axs[1].bar(x + (k - 1.5) * w, v, w, color=c, label=lab)
axs[1].axhline(0.5, color="k", lw=0.6, ls=":"); axs[1].set_xticks(x)
axs[1].set_xticklabels(["Pop.", "XGB", "M-RGCN", "HGT", "HCG"], fontsize=6); axs[1].set_ylim(0.3, 0.92)
axs[1].set_ylabel("Pairwise accuracy"); axs[1].set_title("(b) Actor history", loc="left"); axs[1].legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
CM = ["logreg", "xgboost", "mlp_features", "gcn", "multiplex_rgcn", "hetsage", "hgt", "han", "tkg_lite", "hcg"]
drop = [rr[rr.model == m].hard_auc.mean() - rt[rt.model == m].hard_auc.mean() for m in CM]
axs[2].barh(np.arange(len(CM)), drop, color=[GC[GROUP[m]] for m in CM])
axs[2].set_yticks(np.arange(len(CM))); axs[2].set_yticklabels([NAME[m].replace(" (reference)", "") for m in CM], fontsize=6.3)
axs[2].set_xlabel("ROC-AUC loss, random to temporal"); axs[2].set_title("(c) Temporal shift", loc="left"); axs[2].invert_yaxis()
plt.tight_layout(w_pad=1.2); plt.savefig(f"{OUT}/fig_robustness.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig. 6: training curves ----------
hr = pd.read_csv(f"{D}/v2_random_hist.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
for m, c in [("hcg", "#c0392b"), ("multiplex_rgcn", "#7aa874"), ("hgt", "#3d7a37"), ("mlp_features", "#2c5d84")]:
    g = hr[hr.model == m].groupby("epoch")
    for k, col in enumerate(["val_loss", "val_auc"]):
        mu, sd, n = g[col].mean(), g[col].std(), g[col].count(); keep = n >= 5
        ax[k].plot(mu.index[keep], mu[keep], color=c, lw=1, label=NAME[m].replace(" (reference)", ""))
        ax[k].fill_between(mu.index[keep], (mu - sd)[keep], (mu + sd)[keep], color=c, alpha=0.13, lw=0)
g = hr[hr.model == "hcg"].groupby("epoch"); n = g.train_loss.count(); keep = n >= 5
ax[0].plot(g.train_loss.mean().index[keep], g.train_loss.mean()[keep], "k--", lw=0.9, label="HCG, training loss")
ax[0].set_ylabel("BCE loss"); ax[1].set_ylabel("Validation ROC-AUC")
ax[0].set_title("(a) Loss (validation: hard negatives)", loc="left"); ax[1].set_title("(b) Validation ROC-AUC", loc="left")
for a in ax: a.set_xlabel("Epoch")
ax[0].legend(frameon=False, fontsize=6)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_training_curves.pdf", bbox_inches="tight"); plt.close()
print("done", sorted(os.listdir(OUT)))
