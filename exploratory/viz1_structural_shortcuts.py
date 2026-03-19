"""
DECAGON Structural Shortcut Analysis — Visualization 1
=======================================================
Produces: decagon_shortcut_real.png

Requires
--------
pip install pandas numpy scipy scikit-learn matplotlib

Input files (from DECAGON dataset)
-----------------------------------
- bio-decagon-targets.csv   : STITCH, Gene
- bio-decagon-ppi.csv       : Gene 1, Gene 2
- bio-decagon-combo*.csv    : STITCH 1, STITCH 2, Polypharmacy Side Effect, Side Effect Name
  (combo file split across multiple parts — all are concatenated automatically)

Usage
-----
python viz1_structural_shortcuts.py
"""

import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
TARGETS_FILE   = "bio-decagon-targets.csv"
PPI_FILE       = "bio-decagon-ppi.csv"
COMBO_GLOB     = "combo*.csv"           # matches combo1.csv … combo8.csv etc.
MIN_SE_COMBOS  = 500                    # keep side effects with >= this many combos
OUT_FILE       = "decagon_shortcut_real.png"
SEED           = 42

# ── Palette ───────────────────────────────────────────────────────────────────
BG, PBG, GC = "#0f1117", "#1a1d2e", "#2a2d3e"
TC, MU      = "#e0e0e0", "#8888aa"
ACCENT      = "#7DF9FF"
WARM        = "#FF6B6B"
GOLD        = "#FFD166"
GREEN       = "#06D6A0"
PURPLE      = "#C77DFF"
ORANGE      = "#FF9F43"

METHOD_COLORS = {
    "Random":            MU,
    "Degree Sum":        WARM,
    "Min Degree":        ORANGE,
    "Target Overlap":    PURPLE,
    "Jaccard Similarity": GREEN,
}


def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PBG)
    for sp in ax.spines.values():
        sp.set_edgecolor(GC)
    ax.tick_params(colors=TC, labelsize=8)
    ax.xaxis.label.set_color(TC)
    ax.yaxis.label.set_color(TC)
    ax.grid(True, color=GC, lw=0.5, alpha=0.7)
    if title:   ax.set_title(title,  color=TC, fontsize=9.5, fontweight="bold", pad=6)
    if xlabel:  ax.set_xlabel(xlabel, fontsize=8.5)
    if ylabel:  ax.set_ylabel(ylabel, fontsize=8.5)


# ══════════════════════════════════════════════════════════════════════════════
# 1. Load & preprocess data
# ══════════════════════════════════════════════════════════════════════════════
print("Loading targets...")
targets = pd.read_csv(TARGETS_FILE)
drug_proteins = targets.groupby("STITCH")["Gene"].apply(set).to_dict()
drug_list = sorted(drug_proteins.keys())
n = len(drug_list)
print(f"  Drugs with targets: {n}")

print("Loading combo files...")
combo_files = sorted(glob.glob(COMBO_GLOB))
if not combo_files:
    raise FileNotFoundError(f"No files matching '{COMBO_GLOB}' found.")
combo = pd.concat([pd.read_csv(f) for f in combo_files], ignore_index=True)
print(f"  Total combo rows: {len(combo):,}")

# Filter to side effects with >= MIN_SE_COMBOS drug combinations
se_counts = combo.groupby("Polypharmacy Side Effect")["STITCH 1"].count()
se_keep   = se_counts[se_counts >= MIN_SE_COMBOS].index
combo_f   = combo[combo["Polypharmacy Side Effect"].isin(se_keep)]
print(f"  Side effects kept (>={MIN_SE_COMBOS} combos): {len(se_keep)}")

positive_pairs = set(zip(combo_f["STITCH 1"], combo_f["STITCH 2"]))
print(f"  Unique positive pairs: {len(positive_pairs):,}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. Compute pairwise structural features
# ══════════════════════════════════════════════════════════════════════════════
print("Computing pairwise features...")
jaccard_scores   = []
overlap_scores   = []
sum_degree       = []
min_degree       = []
labels           = []

for i in range(n):
    for j in range(i + 1, n):
        d1, d2 = drug_list[i], drug_list[j]
        p1, p2 = drug_proteins[d1], drug_proteins[d2]
        inter  = len(p1 & p2)
        union  = len(p1 | p2)
        jac    = inter / union if union > 0 else 0.0
        is_pos = (d1, d2) in positive_pairs or (d2, d1) in positive_pairs
        jaccard_scores.append(jac)
        overlap_scores.append(inter)
        sum_degree.append(len(p1) + len(p2))
        min_degree.append(min(len(p1), len(p2)))
        labels.append(int(is_pos))

jaccard_scores = np.array(jaccard_scores)
overlap_scores = np.array(overlap_scores)
sum_degree     = np.array(sum_degree)
min_degree     = np.array(min_degree)
labels         = np.array(labels)
print(f"  Total pairs: {len(labels):,}  Positives: {labels.sum():,}  ({100*labels.mean():.1f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Baselines: AUROC / AP / ROC curves
# ══════════════════════════════════════════════════════════════════════════════
np.random.seed(SEED)
baseline_scores = {
    "Random":            np.random.rand(len(labels)),
    "Degree Sum":        sum_degree,
    "Min Degree":        min_degree,
    "Target Overlap":    overlap_scores,
    "Jaccard Similarity": jaccard_scores,
}
roc_data = {}
for name, scores in baseline_scores.items():
    fpr, tpr, _ = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)
    ap  = average_precision_score(labels, scores)
    roc_data[name] = {"fpr": fpr, "tpr": tpr, "auroc": auc, "ap": ap}
    print(f"  {name:22s}  AUROC={auc:.4f}  AP={ap:.4f}")

# Individual drug degrees
drug_deg = np.array([len(drug_proteins[d]) for d in drug_list])

# Per-drug positive rate (for panel ⑧)
pos_mask = labels == 1
neg_mask = labels == 0
drug_pos_count = {}
drug_neg_count = {}
for k, (i, j) in enumerate(
        ((i, j) for i in range(n) for j in range(i+1, n))):
    d1, d2 = drug_list[i], drug_list[j]
    for d in (d1, d2):
        if labels[k]:
            drug_pos_count[d] = drug_pos_count.get(d, 0) + 1
        else:
            drug_neg_count[d] = drug_neg_count.get(d, 0) + 1
drug_pos_rate = np.array([
    drug_pos_count.get(d, 0) / (drug_pos_count.get(d, 0) + drug_neg_count.get(d, 0) + 1e-9)
    for d in drug_list
])

# ══════════════════════════════════════════════════════════════════════════════
# 4. Build figure
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 15), facecolor=BG)
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.46, wspace=0.36,
                        left=0.06, right=0.97, top=0.90, bottom=0.06)

# ── Panel 1: ROC curves ──────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
for name, d in roc_data.items():
    ls = ":" if name == "Random" else "-"
    ax1.plot(d["fpr"], d["tpr"], color=METHOD_COLORS[name], lw=1.8, ls=ls,
             label=f"{name}  AUC={d['auroc']:.3f}")
ax1.plot([0, 1], [0, 1], color=MU, lw=1, ls="--", alpha=0.5)
ax1.legend(fontsize=7, facecolor=PBG, labelcolor=TC, framealpha=0.85, loc="lower right")
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.02)
style_ax(ax1, "① ROC Curves — Real Combo Labels\n(all structural baselines vs random)",
         "False Positive Rate", "True Positive Rate")

# ── Panel 2: AUROC bar + GNN gap annotation ──────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
method_order = ["Random", "Min Degree", "Target Overlap", "Jaccard\nSimilarity",
                "Degree\nSum", "GNN\n(reported)"]
auroc_vals   = [roc_data["Random"]["auroc"],
                roc_data["Min Degree"]["auroc"],
                roc_data["Target Overlap"]["auroc"],
                roc_data["Jaccard Similarity"]["auroc"],
                roc_data["Degree Sum"]["auroc"],
                0.872]  # DECAGON reported AUROC
bar_colors   = [MU, ORANGE, PURPLE, GREEN, WARM, ACCENT]
x2 = np.arange(len(method_order))
bars2 = ax2.bar(x2, auroc_vals, color=bar_colors, alpha=0.82, width=0.6, edgecolor=BG)
for bar, auc in zip(bars2, auroc_vals):
    ax2.text(bar.get_x() + bar.get_width() / 2, auc + 0.005, f"{auc:.3f}",
             ha="center", va="bottom", fontsize=7.5, color=TC, fontweight="bold")
ax2.set_xticks(x2); ax2.set_xticklabels(method_order, fontsize=7.5, color=TC)
ax2.set_ylim(0.45, 0.95)
ax2.axhline(0.5, color=MU, lw=1, ls=":", alpha=0.6)
best_bl = max(auroc_vals[:-1])
gnn_auc = auroc_vals[-1]
ax2.annotate("", xy=(4.3, gnn_auc), xytext=(4.3, best_bl),
             arrowprops=dict(arrowstyle="<->", color=GOLD, lw=1.8))
ax2.text(4.55, (gnn_auc + best_bl) / 2, f"Δ={gnn_auc - best_bl:.3f}",
         color=GOLD, fontsize=8, va="center", fontweight="bold")
style_ax(ax2, "② AUROC Comparison\n(real labels — how big is the gap?)",
         "Method", "AUROC")

# ── Panel 3: Degree sum violin pos vs neg ────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
vp = ax3.violinplot(
    [np.log10(sum_degree[neg_mask] + 1), np.log10(sum_degree[pos_mask] + 1)],
    positions=[0, 1], showmedians=True, showextrema=False)
for pc, c in zip(vp["bodies"], [MU, WARM]):
    pc.set_facecolor(c); pc.set_alpha(0.70)
vp["cmedians"].set_colors([GOLD, GOLD]); vp["cmedians"].set_linewidth(2)
ax3.set_xticks([0, 1])
ax3.set_xticklabels(["Non-interacting", "Interacting"], color=TC, fontsize=8.5)
mn = np.median(np.log10(sum_degree[neg_mask] + 1))
mp = np.median(np.log10(sum_degree[pos_mask] + 1))
delta = mp - mn
ax3.text(0.5, 0.88,
         f"Δmedian = +{delta:.2f} log₁₀ units\n({10**delta:.1f}× higher degree)",
         transform=ax3.transAxes, ha="center", color=WARM, fontsize=8,
         fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.35", facecolor="#2a1a1a", edgecolor=WARM, alpha=0.9))
style_ax(ax3, "③ Degree Sum: Real Pos vs Neg\n(high-degree drugs form more combos)",
         "Pair Class", "log₁₀(deg_u + deg_v)")

# ── Panel 4: Positive rate by degree quartile ────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
qs = np.percentile(sum_degree, [0, 25, 50, 75, 100])
pos_rates = []
for qi, (lo, hi) in enumerate(zip(qs[:-1], qs[1:])):
    m = (sum_degree >= lo) & (sum_degree <= hi)
    pos_rates.append(labels[m].mean())
bars4 = ax4.bar(["Q1\n(low)", "Q2", "Q3", "Q4\n(high)"], pos_rates,
                color=[MU, ORANGE, WARM, "#FF3366"], alpha=0.85, width=0.55, edgecolor=BG)
for bar, r in zip(bars4, pos_rates):
    ax4.text(bar.get_x() + bar.get_width() / 2, r + 0.005, f"{r:.3f}",
             ha="center", va="bottom", fontsize=8.5, color=TC, fontweight="bold")
ax4.axhline(labels.mean(), color=GOLD, lw=1.5, ls="--",
            label=f"Overall={labels.mean():.3f}")
ax4.legend(fontsize=8, facecolor=PBG, labelcolor=TC)
ax4.set_ylim(0, 0.55)
style_ax(ax4, "④ Positive Rate by Degree Quartile\n(structural shortcut: rich-get-richer)",
         "Degree Sum Quartile", "P(positive)")

# ── Panel 5: Target overlap zero vs non-zero stacked bar ─────────────────────
ax5 = fig.add_subplot(gs[1, 1])
zero_pct    = [100 * (overlap_scores[neg_mask] == 0).mean(),
               100 * (overlap_scores[pos_mask] == 0).mean()]
nonzero_pct = [100 - z for z in zero_pct]
x5 = [0, 1]
ax5.bar(x5, zero_pct,    color=MU,    alpha=0.8, width=0.5, edgecolor=BG,
        label="Zero shared targets")
ax5.bar(x5, nonzero_pct, color=GREEN, alpha=0.8, width=0.5, edgecolor=BG,
        label="Has shared targets", bottom=zero_pct)
ax5.set_xticks(x5)
ax5.set_xticklabels(["Non-interacting\n(neg)", "Interacting\n(pos)"], color=TC, fontsize=8.5)
ax5.set_ylim(0, 100)
for xv, z, nz in zip(x5, zero_pct, nonzero_pct):
    ax5.text(xv, z / 2,       f"{z:.1f}%",  ha="center", va="center", fontsize=8.5,
             color=TC, fontweight="bold")
    ax5.text(xv, z + nz / 2,  f"{nz:.1f}%", ha="center", va="center", fontsize=8.5,
             color=BG, fontweight="bold")
ax5.legend(fontsize=8, facecolor=PBG, labelcolor=TC)
style_ax(ax5, "⑤ Target Overlap: Zero vs Non-Zero\n(positive pairs share targets more often)",
         "Pair Class", "% of Pairs")

# ── Panel 6: Jaccard distribution pos vs neg ─────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
nz_pos = jaccard_scores[(pos_mask) & (jaccard_scores > 0)]
nz_neg = jaccard_scores[(neg_mask) & (jaccard_scores > 0)]
bins6  = np.linspace(0, jaccard_scores.max(), 45)
ax6.hist(nz_neg, bins=bins6, color=MU,   alpha=0.65, density=True,
         label=f"Neg (n={len(nz_neg):,})")
ax6.hist(nz_pos, bins=bins6, color=GREEN, alpha=0.75, density=True,
         label=f"Pos (n={len(nz_pos):,})")
ax6.axvline(np.median(nz_neg), color=MU,   lw=1.5, ls="--")
ax6.axvline(np.median(nz_pos), color=GREEN, lw=1.5, ls="--")
ax6.legend(fontsize=8, facecolor=PBG, labelcolor=TC)
style_ax(ax6, "⑥ Jaccard Similarity Distribution\n(non-zero pairs; pos vs neg)",
         "Jaccard Similarity", "Density")

# ── Panel 7: Correlation matrix ───────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 0])
s_idx = np.random.choice(len(labels), min(10000, len(labels)), replace=False)
corr_mat = np.corrcoef(np.column_stack([
    np.log10(sum_degree[s_idx]  + 1),
    np.log10(overlap_scores[s_idx] + 1),
    jaccard_scores[s_idx],
    np.log10(min_degree[s_idx] + 1),
    labels[s_idx]
]).T)
col_labels = ["Degree\nsum", "Target\noverlap", "Jaccard", "Min\ndegree", "Label\n(real)"]
im = ax7.imshow(corr_mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax7, pad=0.02).ax.tick_params(colors=TC, labelsize=7)
ax7.set_xticks(range(5)); ax7.set_yticks(range(5))
ax7.set_xticklabels(col_labels, fontsize=7.5, color=TC)
ax7.set_yticklabels(col_labels, fontsize=7.5, color=TC)
for i in range(5):
    for j in range(5):
        v = corr_mat[i, j]
        ax7.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                 color="white" if abs(v) > 0.4 else TC, fontweight="bold")
style_ax(ax7, "⑦ Feature Correlation Matrix\n(with real combo labels)")

# ── Panel 8: Drug degree vs positive rate scatter ────────────────────────────
ax8 = fig.add_subplot(gs[2, 1])
ax8.scatter(np.log10(drug_deg + 1), drug_pos_rate,
            s=18, color=WARM, alpha=0.55, edgecolors="none")
x_fit = np.log10(drug_deg + 1)
m, b  = np.polyfit(x_fit, drug_pos_rate, 1)
xr    = np.linspace(x_fit.min(), x_fit.max(), 100)
r     = np.corrcoef(x_fit, drug_pos_rate)[0, 1]
ax8.plot(xr, m * xr + b, color=GOLD, lw=2, label=f"Linear fit (r={r:.3f})")
ax8.axhline(np.mean(drug_pos_rate), color=MU, lw=1, ls="--",
            label=f"Mean={np.mean(drug_pos_rate):.3f}")
ax8.legend(fontsize=8, facecolor=PBG, labelcolor=TC)
style_ax(ax8, "⑧ Drug Degree vs Positive Rate per Drug\n(does popularity predict interaction?)",
         "log₁₀(# protein targets)", "Fraction of pairs that are positive")

# ── Panel 9: Summary scoreboard ───────────────────────────────────────────────
ax9 = fig.add_subplot(gs[2, 2])
ax9.set_facecolor(PBG); ax9.set_xlim(0, 1); ax9.set_ylim(0, 1); ax9.axis("off")
for sp in ax9.spines.values(): sp.set_edgecolor(GC)
ax9.set_title("⑨ Shortcut Hypothesis Scoreboard", color=TC,
              fontsize=9.5, fontweight="bold", pad=6)
header = ("Signal", "AUROC", "AP", "Verdict")
rows_9 = [
    ("Random",         f"{roc_data['Random']['auroc']:.3f}",
                        f"{roc_data['Random']['ap']:.3f}", "–",       MU),
    ("Degree Sum",     f"{roc_data['Degree Sum']['auroc']:.3f}",
                        f"{roc_data['Degree Sum']['ap']:.3f}", "⚠ weak", WARM),
    ("Min Degree",     f"{roc_data['Min Degree']['auroc']:.3f}",
                        f"{roc_data['Min Degree']['ap']:.3f}", "⚠ weak", ORANGE),
    ("Tgt Overlap",    f"{roc_data['Target Overlap']['auroc']:.3f}",
                        f"{roc_data['Target Overlap']['ap']:.3f}", "⚠ weak", PURPLE),
    ("Jaccard",        f"{roc_data['Jaccard Similarity']['auroc']:.3f}",
                        f"{roc_data['Jaccard Similarity']['ap']:.3f}", "⚠ weak", GREEN),
    ("GNN (reported)", "0.872", "—", "✓ best", ACCENT),
]
ys9 = np.linspace(0.86, 0.18, len(rows_9) + 1)
for ci, h in enumerate(header):
    ax9.text(0.02 + ci * 0.25, ys9[0], h, color=GOLD, fontsize=8.5,
             fontweight="bold", va="top")
ax9.axhline(0.88, xmin=0.02, xmax=0.98, color=GC, lw=1)
ax9.axhline(ys9[1] + 0.02, xmin=0.02, xmax=0.98, color=GC, lw=0.4)
row_colors9 = [MU, WARM, ORANGE, PURPLE, GREEN, ACCENT]
for ri, (rn, ru, rap, rv, rc) in enumerate(rows_9):
    y = ys9[ri + 1]
    for ci, v in enumerate([rn, ru, rap, rv]):
        ax9.text(0.02 + ci * 0.25, y, v,
                 color=rc if ci == 0 else TC, fontsize=8, va="top")
interp = (
    "Baselines reach AUROC ~0.55 vs GNN ~0.87\n"
    "→ Large gap: structural shortcuts alone\n"
    "   are insufficient. High-degree drug pairs\n"
    "   are 1.5× more likely to interact but\n"
    "   Jaccard & overlap give minimal signal.\n"
    "→ However, degree is a confound to control."
)
ax9.text(0.5, 0.10, interp, ha="center", va="bottom", color=MU,
         fontsize=7.5, style="italic", transform=ax9.transAxes,
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#12141f", edgecolor=GC))

# ── Titles ────────────────────────────────────────────────────────────────────
fig.suptitle(
    "DECAGON Structural Shortcuts — Baseline Hypothesis Visualisation",
    color=TC, fontsize=14, fontweight="bold", y=0.97)
fig.text(0.5, 0.935,
         f"n = {len(labels):,} drug pairs  |  {int(labels.sum()):,} positive  "
         f"|  {n} drugs with protein targets",
         ha="center", color=MU, fontsize=9, style="italic")

plt.savefig(OUT_FILE, dpi=155, bbox_inches="tight", facecolor=BG)
print(f"Saved → {OUT_FILE}")
