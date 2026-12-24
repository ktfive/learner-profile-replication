import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.labelcolor": "#222222", "xtick.color": "#444444", "ytick.color": "#444444"})
BLUE, ORANGE, AQUA, GRAY, PURPLE = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#8e6bd6"
from config import out
C = pd.read_pickle(out("C_final.pkl"))
PN = {"A": "Activity mix", "E": "Engagement indicators", "T": "Weekly trajectory"}

# Figure 2
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=300, sharey=True)
for ax, phi in zip(axs, "AET"):
    d = C[C.phi == phi]
    for k2, col, mk, lab in [(True, BLUE, "o", "Two profiles"), (False, ORANGE, "^", "Three or more profiles")]:
        e = d[(d.ks == 2) == k2]
        ax.scatter(e.R_half, e.R, s=6, c=col, marker=mk, alpha=0.35, linewidths=0, label=lab)
    ax.plot([0, 1], [0, 1], color="#333333", lw=1, ls="--")
    ax.axhline(0.65, color=GRAY, lw=0.8, ls=":")
    ax.set_xlim(-0.1, 1.02); ax.set_ylim(-0.1, 1.02); ax.set_title(PN[phi], fontsize=10)
    ax.set_xlabel("Split-half replicability within source cohort (ARI)")
    ax.grid(color="#e6e6e6", lw=0.5)
axs[0].set_ylabel("Cross-cohort replicability (ARI)")
axs[0].text(0.03, 0.67, "0.65 benchmark", fontsize=7.5, color="#555555")
hs, ls = axs[0].get_legend_handles_labels()
h = fig.legend(hs, ls, loc="upper center", ncol=2, fontsize=8.5, frameon=False, markerscale=2.5, bbox_to_anchor=(0.5, 1.06))
for lh in h.legend_handles: lh.set_alpha(1)
plt.tight_layout(); plt.savefig(out("figures/figure2_stability_vs_replicability.png"), bbox_inches="tight", facecolor="white")

# Figure 3 specification curve
P = C.groupby("pipe").agg(med=("R", "median"), q1=("R", lambda x: x.quantile(.25)), q3=("R", lambda x: x.quantile(.75))).sort_values("med").reset_index()
parts = P["pipe"].str.split("|", expand=True); parts.columns = ["phi","tau","algo","kappa","W","zeta"]
P = pd.concat([P, parts], axis=1); x = np.arange(len(P))
fig = plt.figure(figsize=(9.6, 7.0), dpi=300)
gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.75], hspace=0.05)
ax = fig.add_subplot(gs[0])
ax.fill_between(x, P.q1, P.q3, color=BLUE, alpha=0.18, lw=0, label="Interquartile range across 15 pairs")
ax.plot(x, P.med, color=BLUE, lw=1.6, label="Median across 15 pairs")
ax.axhline(0.65, color="#333333", lw=0.9, ls="--"); ax.text(4, 0.67, "0.65 benchmark", fontsize=8)
below = int((P.med < 0.65).sum())
ax.axvline(below - 0.5, color="#999999", lw=0.6, ls=":")
ax.text(below - 6, 0.04, f"{below} pipelines below 0.65", fontsize=7.5, ha="right", color="#555555")
ax.text(below + 6, 0.04, f"{len(P) - below} pipelines at or above 0.65", fontsize=7.5, ha="left", color="#555555")
ax.set_ylabel("Cross-cohort replicability (ARI)"); ax.set_xlim(-2, len(P) + 1); ax.set_xticks([])
ax.legend(loc="upper left", frameon=False, fontsize=8); ax.grid(axis="y", color="#e6e6e6", lw=0.5)
ax2 = fig.add_subplot(gs[1], sharex=ax)
rows = [("Representation", "phi", [("A","Activity mix"),("E","Engagement indicators"),("T","Weekly trajectory")]),
        ("Scaling", "tau", [("z","Within-cohort z"),("anchored","Source-anchored z"),("rank","Percentile rank")]),
        ("Algorithm", "algo", [("kmeans","k-means"),("ward","Ward"),("gmm","Gaussian mixture"),("kmedoids","k-medoids")]),
        ("Number of profiles", "kappa", [("sil","Max silhouette"),("fixed4","Fixed k = 4"),("ps","Prediction strength")]),
        ("Window", "W", [("28","28-day window"),("56","56-day window")]),
        ("Inactive learners", "zeta", [("retain","Inactive retained"),("exclude","Inactive excluded")])]
ylab, yy = [], 0
for gi, (gname, f, levels) in enumerate(rows):
    top = -yy + 0.5; bottom = -(yy + len(levels) - 1) - 0.5
    if gi % 2 == 0: ax2.axhspan(bottom, top, color="#f2f2f2", lw=0, zorder=0)
    ax2.text(len(P) + 6, (top + bottom) / 2, gname, fontsize=7.5, va="center", ha="left", color="#444444")
    for lv, name in levels:
        m = (P[f] == lv).values
        ax2.vlines(x[m], -yy - 0.38, -yy + 0.38, color="#222222", lw=0.7, zorder=2)
        ylab.append((-yy, name)); yy += 1
    yy += 0.35
ax2.axvline(below - 0.5, color="#999999", lw=0.6, ls=":")
ax2.set_ylim(-yy + 0.3, 0.7)
ax2.set_yticks([v for v, _ in ylab]); ax2.set_yticklabels([n for _, n in ylab], fontsize=7.5)
ax2.set_xlabel("432 profiling pipelines, sorted by median replicability (each vertical line marks the choice made by one pipeline)"); ax2.set_xticks([])
for s_ in ("left", "bottom", "top", "right"): ax2.spines[s_].set_visible(False)
ax2.tick_params(axis="y", length=0)
plt.savefig(out("figures/figure3_specification_curve.png"), bbox_inches="tight", facecolor="white")

# Figure 4 decision value and equity
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=300, gridspec_kw={"width_ratios": [1.15, 1]})
data, pos, cols, labs = [], [], [], []
for i, phi in enumerate("AET"):
    d = C[C.phi == phi]
    for j, (col, c) in enumerate([("rec_P", ORANGE), ("rec_PC", PURPLE), ("rec_V", AQUA), ("rec_C", BLUE)]):
        data.append(100 * d[col].dropna().values); pos.append(i * 5 + j); cols.append(c)
bp = a1.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False, medianprops=dict(color="#222222", lw=1.2))
for b, c in zip(bp["boxes"], cols): b.set_facecolor(c); b.set_alpha(0.75); b.set_edgecolor("#333333")
a1.set_xticks([1.5, 6.5, 11.5]); a1.set_xticklabels([PN[p] for p in "AET"])
a1.set_ylabel("Non-completers reached with a 20% budget (%)")
from matplotlib.patches import Patch
a1.legend(handles=[Patch(fc=ORANGE, alpha=.75, ec="#333", label="Last cohort's profiles"), Patch(fc=PURPLE, alpha=.75, ec="#333", label="Profiles, then risk within profile"),
                   Patch(fc=AQUA, alpha=.75, ec="#333", label="Lowest early activity"),
                   Patch(fc=BLUE, alpha=.75, ec="#333", label="Continuous model")], frameon=False, fontsize=7.5, loc="upper left", ncol=1)
a1.set_ylim(5, 60); a1.grid(axis="y", color="#e6e6e6", lw=0.5); a1.set_title("(a) Targeting non-completers in the next cohort", fontsize=10)
G = [("age35plus", "Aged 35+"), ("female", "Female"), ("disability", "Declared disability"), ("deprived", "Most deprived areas")]
y = np.arange(len(G))
for off, key, col, lab in [(-0.17, "recP", ORANGE, "Profiles"), (0.17, "recC", BLUE, "Continuous model")]:
    med = [100 * (C[f"{key}_{g}"] - C[f"{key}_not_{g}"]).median() for g, _ in G]
    lo = [100 * (C[f"{key}_{g}"] - C[f"{key}_not_{g}"]).quantile(.25) for g, _ in G]
    hi = [100 * (C[f"{key}_{g}"] - C[f"{key}_not_{g}"]).quantile(.75) for g, _ in G]
    a2.barh(y + off, med, height=0.32, color=col, alpha=0.8, label=lab)
    a2.errorbar(med, y + off, xerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)], fmt="none", ecolor="#333333", lw=0.8, capsize=2)
a2.axvline(0, color="#333333", lw=0.9); a2.set_yticks(y); a2.set_yticklabels([n for _, n in G]); a2.invert_yaxis()
a2.set_xlabel("Gap in share reached vs. other non-completers (percentage points)")
a2.legend(frameon=False, fontsize=7.5, loc="lower left"); a2.grid(axis="x", color="#e6e6e6", lw=0.5)
a2.set_title("(b) Who is missed", fontsize=10)
plt.tight_layout(); plt.savefig(out("figures/figure4_decision_equity.png"), bbox_inches="tight", facecolor="white")
print("ok")
