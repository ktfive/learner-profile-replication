import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = "Liberation Serif"
plt.rcParams["mathtext.fontset"] = "stix"

fig, ax = plt.subplots(figsize=(10, 5.9), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 59); ax.axis("off")

def box(x, y, w, h, title, body, fc="#ffffff", lw=1.0, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                       fc=fc, ec="#222222", lw=lw, ls=ls)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 1.6, title, ha="center", va="top", fontsize=10.5, weight="bold")
    ax.text(x + w/2, y + h - 5.0, body, ha="center", va="top", fontsize=9.2, linespacing=1.35)

def arrow(x1, y1, x2, y2, text=None, tx=0, ty=0, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#222222", ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=11))
    if text:
        ax.text((x1+x2)/2 + tx, (y1+y2)/2 + ty, text, ha="center", va="center", fontsize=8.8, style="italic")

# Row 1: source
box(1, 44, 20, 13, "Source cohort", "presentation $p$ of\nmodule $m$; learners\nenrolled on day $W$", fc="#eeeeee")
box(27, 44, 25, 13, "Profiling pipeline $\\pi$",
    "representation · scaling ·\nalgorithm · rule for $k$ ·\nwindow · inactive learners")
box(58, 44, 19, 13, "Source profiles", "partition of $s$ and\nclassifier $g_s$")
arrow(21.6, 50.5, 26.4, 50.5)
arrow(52.6, 50.5, 57.4, 50.5)

# Row 2: target
box(1, 24, 20, 13, "Target cohort", "presentation $p+1$ of\nthe same module;\nenrolled on day $W$", fc="#eeeeee")
box(27, 24, 25, 13, "Same pipeline $\\pi$", "fitted independently\non the target cohort")
box(58, 24, 19, 13, "Target profiles", "independent\npartition $\\ell_t$")
arrow(21.6, 30.5, 26.4, 30.5)
arrow(52.6, 30.5, 57.4, 30.5)

# comparison box spans both rows
box(83, 24, 16, 33, "Replicability", "$R=\\mathrm{ARI}(g_s(X_t),\\ell_t)$\n\nprediction\nstrength $PS$\n\nin-group\nproportion $IGP$", fc="#f6f6f6", lw=1.4)
arrow(77.6, 50.5, 82.4, 50.5)
ax.text(80.0, 53.2, "$g_s(X_t)$", ha="center", va="center", fontsize=8.8)
arrow(77.6, 30.5, 82.4, 30.5)
ax.text(80.0, 33.2, "$\\ell_t$", ha="center", va="center", fontsize=8.8)
arrow(11, 43.4, 11, 37.6, "next cohort", tx=6.0, ty=0)

# separator and bottom row
ax.plot([1, 99], [21.0, 21.0], color="#999999", lw=0.8, ls=(0, (2, 2)))
ax.text(50, 21.0, "  analyses run for every pipeline and cohort pair  ", ha="center", va="center",
        fontsize=8.8, style="italic", bbox=dict(fc="white", ec="none", pad=0.5))
box(1, 2, 28, 16, "Stability (source only)",
    "seeds: $S_{\\mathrm{seed}}$ (ARI)\nbootstrap: Jaccard and ARI\nsplit halves: $R_{\\mathrm{half}}$ (ARI),\nthe same procedure as $R$", fc="#ffffff", ls="--")
box(34, 2, 33, 16, "Structureless references",
    "Gaussian ($Q=20$) and Gaussian-\ncopula ($Q=100$) cohorts, same\npipeline $\\to \\tilde{R}$, $\\Delta$, Monte Carlo $p$;\npositive control with true groups", fc="#ffffff", ls="--")
box(72, 2, 27, 16, "Decision value and equity",
    "20% support budget in target:\nprofile, hybrid, activity and\ncontinuous rules;\ngaps by learner subgroup", fc="#ffffff", ls="--")

from config import out
plt.savefig(out("figures/figure1_design.png"), bbox_inches="tight", facecolor="white")
print("ok")
