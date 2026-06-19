"""
================================================================================
Synthetic Ore Grade Dataset Generator for Quantum-Inspired Active Sampling
================================================================================

PURPOSE
-------
This script generates a fully reproducible 2D synthetic mineral ore grade map
suitable for benchmarking active learning and active sampling strategies,
including quantum-inspired approaches (e.g., quantum amplitude estimation,
quantum kernel methods, or superposition-based exploration heuristics).

WHY GAUSSIAN DEPOSITS?
-----------------------
Gaussian-shaped ore bodies are a well-established toy model in geostatistics
(Matheron, 1963; Journel & Huijbregts, 1978) for several reasons:

  1. Physical plausibility: Hydrothermal and magmatic deposits often exhibit
     roughly ellipsoidal concentration halos around a high-grade core, caused
     by diffusion-like transport of mineralising fluids. A Gaussian envelope
     captures this spatial decay without over-parameterising the geometry.

  2. Analytical tractability: Gaussian random fields (and sums of Gaussian
     bumps) are entirely characterised by their mean and covariance structure,
     making them easy to reason about theoretically and to connect to
     kriging-based interpolation benchmarks.

  3. Controlled complexity: By choosing different centres, amplitudes, and
     length scales we can dial the difficulty of the estimation task —
     overlapping deposits create a non-trivial multimodal surface without
     requiring geological simulation software.

COMPONENT BREAKDOWN
--------------------
The final ore grade map is assembled from four additive components:

  1. Primary deposit (high-grade core)
     A narrow, high-amplitude Gaussian centred at (15, 35). Represents the
     main economic mineralisation zone. Amplitude = 8.0, σ = 5.0 (units).

  2. Secondary deposit (moderate-grade satellite)
     A broader, lower-amplitude Gaussian centred at (35, 18). Represents a
     satellite or secondary mineralised lens. Amplitude = 5.0, σ = 7.0.

  3. Background trend
     A smooth, low-amplitude planar-quadratic surface. Represents regional
     geochemical enrichment (e.g., a basement lithology gradient). This
     ensures the map is not trivially zero away from deposits, adding
     realistic transition zones.

  4. Gaussian noise
     Small-amplitude i.i.d. noise (σ_noise = 0.3) models short-range
     heterogeneity (micro-scale lithological variation, assay error).
     Negative grades are clipped to zero (physically, grade ≥ 0).

SUITABILITY FOR ACTIVE LEARNING BENCHMARKING
---------------------------------------------
This dataset is particularly well-suited for active sampling research:

  • Spatial heterogeneity: The multi-modal grade distribution creates clear
    high-uncertainty and low-uncertainty regions, which is exactly the
    challenge active learning must navigate.

  • Known ground truth: Because the map is analytically generated, we can
    compute exact regret, RMSE, and information-theoretic metrics at every
    sampling step without held-out set approximations.

  • Tunable difficulty: Parameters (n_deposits, amplitudes, σ, noise level)
    can be varied systematically to produce benchmark suites of increasing
    difficulty — enabling ablation studies.

  • Bounded domain: The 50×50 grid provides a tractable state space (2500
    cells) small enough for exhaustive comparison baselines yet large enough
    that random sampling is inefficient, making active strategies advantageous.

  • Quantum relevance: The bimodal spatial structure (two high-grade zones)
    creates a natural analogy to superposition states, making it a useful
    sandbox for evaluating quantum-inspired amplitude-estimation samplers.

REPRODUCIBILITY
---------------
  Random seed: 42 (NumPy)
  Grid size:   50 × 50 = 2500 cells
  Output:      synthetic_ore_grade_dataset.csv

DEPENDENCIES
------------
  numpy, pandas, matplotlib (standard scientific Python stack)

REFERENCES
----------
  Matheron, G. (1963). Principles of geostatistics. Economic Geology, 58(8).
  Journel, A.G. & Huijbregts, C.J. (1978). Mining Geostatistics. Academic Press.
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ─────────────────────────────────────────────────────────────────────────────
# 0.  REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  GRID CONSTRUCTION
#     Build a regular 50×50 lattice over [0, 49] × [0, 49].
#     Each (x, y) pair is one spatial sample location.
# ─────────────────────────────────────────────────────────────────────────────
GRID_SIZE = 50

x_coords = np.arange(GRID_SIZE)          # 0 … 49
y_coords = np.arange(GRID_SIZE)          # 0 … 49
xx, yy = np.meshgrid(x_coords, y_coords) # shape (50, 50) each

def gaussian_deposit(xx, yy, cx, cy, amplitude, sigma):
    """
    Isotropic 2-D Gaussian mineral deposit.

    Parameters
    ----------
    xx, yy      : 2-D coordinate arrays (meshgrid)
    cx, cy      : deposit centre (grid units)
    amplitude   : peak ore grade contribution at the centre
    sigma       : spatial spread (standard deviation, grid units)

    Returns
    -------
    grade : 2-D array of ore grade contributions from this deposit
    """
    r_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    return amplitude * np.exp(-r_sq / (2.0 * sigma ** 2))


# ─────────────────────────────────────────────────────────────────────────────
# 2.  COMPONENT 1 — PRIMARY HIGH-GRADE DEPOSIT
#     Centre (15, 35): upper-left quadrant.
#     High amplitude (8.0), narrow spread (σ = 5) → sharp peak.
#     Models a high-tenor vein or porphyry core.
# ─────────────────────────────────────────────────────────────────────────────
deposit_primary = gaussian_deposit(
    xx, yy,
    cx=15, cy=35,
    amplitude=8.0,
    sigma=5.0
)

# ─────────────────────────────────────────────────────────────────────────────
# 3.  COMPONENT 2 — SECONDARY MODERATE-GRADE DEPOSIT
#     Centre (35, 18): lower-right quadrant.
#     Moderate amplitude (5.0), wider spread (σ = 7) → diffuse halo.
#     Models a disseminated or skarn-style mineralisation.
# ─────────────────────────────────────────────────────────────────────────────
deposit_secondary = gaussian_deposit(
    xx, yy,
    cx=35, cy=18,
    amplitude=5.0,
    sigma=7.0
)

# ─────────────────────────────────────────────────────────────────────────────
# 4.  COMPONENT 3 — SMOOTH BACKGROUND TREND
#     A gentle quadratic surface that lifts the grade slightly in one corner,
#     representing a regional lithochemical gradient or alteration halo.
#     Amplitude kept very low (max ≈ 0.6) so it does not dominate.
# ─────────────────────────────────────────────────────────────────────────────
x_norm = xx / (GRID_SIZE - 1)   # normalise to [0, 1]
y_norm = yy / (GRID_SIZE - 1)
background_trend = 0.6 * (x_norm ** 2 * (1 - y_norm) + 0.3 * y_norm)

# ─────────────────────────────────────────────────────────────────────────────
# 5.  COMPONENT 4 — GAUSSIAN RANDOM NOISE
#     Short-range heterogeneity: micro-scale lithological variability,
#     sampling/assay measurement error.
#     σ_noise = 0.3 (small relative to deposit amplitudes of 5–8).
# ─────────────────────────────────────────────────────────────────────────────
noise = np.random.normal(loc=0.0, scale=0.3, size=(GRID_SIZE, GRID_SIZE))

# ─────────────────────────────────────────────────────────────────────────────
# 6.  COMPOSITE ORE GRADE MAP
#     Sum all components; clip negatives (grade is a non-negative quantity).
# ─────────────────────────────────────────────────────────────────────────────
ore_grade_raw = deposit_primary + deposit_secondary + background_trend + noise
ore_grade = np.clip(ore_grade_raw, a_min=0.0, a_max=None)

# ─────────────────────────────────────────────────────────────────────────────
# 7.  ASSEMBLE DATAFRAME
#     Flatten 2-D arrays to 1-D; each row = one spatial sample.
#     Total rows: 50 × 50 = 2500.
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame({
    "x":         xx.ravel().astype(int),
    "y":         yy.ravel().astype(int),
    "ore_grade": ore_grade.ravel()
})

assert len(df) == 2500, "Dataset must contain exactly 2500 samples."

# ─────────────────────────────────────────────────────────────────────────────
# 8.  SAVE DATASET
# ─────────────────────────────────────────────────────────────────────────────
output_path = "synthetic_ore_grade_dataset.csv"
df.to_csv(output_path, index=False, float_format="%.6f")
print(f"[✓] Dataset saved  →  {output_path}  ({len(df):,} rows)")
print(df.describe().round(4))

# ─────────────────────────────────────────────────────────────────────────────
# 9.  VISUALISATION
#     Three publication-quality panels:
#       (A) Heatmap of the true ore grade distribution
#       (B) Scatter plot coloured by ore grade
#       (C) Histogram of ore grade values
# ─────────────────────────────────────────────────────────────────────────────

# -- Custom geological colormap: dark navy → teal → gold → white --
geo_colors = [
    "#0d1b2a",   # barren rock (deep navy)
    "#1b4f72",   # low grade (slate blue)
    "#148f77",   # sub-economic (teal)
    "#d4ac0d",   # economic (gold)
    "#f9f9f9",   # high-grade core (near-white)
]
geo_cmap = LinearSegmentedColormap.from_list("geological", geo_colors, N=512)

fig = plt.figure(figsize=(16, 5.2), facecolor="#0d1b2a")
fig.suptitle(
    "Synthetic Ore Grade Dataset  ·  50 × 50 Exploration Grid",
    color="white", fontsize=14, fontweight="bold", y=1.01
)

gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)

# ── Panel A: Heatmap ──────────────────────────────────────────────────────────
ax_heat = fig.add_subplot(gs[0])
im = ax_heat.imshow(
    ore_grade,
    origin="lower",
    cmap=geo_cmap,
    interpolation="bilinear",
    aspect="equal",
    extent=[0, GRID_SIZE - 1, 0, GRID_SIZE - 1]
)
cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
cbar.set_label("Ore grade (a.u.)", color="white", fontsize=9)
cbar.ax.yaxis.set_tick_params(color="white")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

# Annotate deposit centres
for (cx, cy, label) in [(15, 35, "Deposit 1"), (35, 18, "Deposit 2")]:
    ax_heat.scatter(cx, cy, s=80, marker="*", color="white", zorder=5,
                    linewidths=0.5, edgecolors="#0d1b2a")
    ax_heat.annotate(label, xy=(cx, cy), xytext=(cx + 2, cy + 2),
                     color="white", fontsize=7.5,
                     arrowprops=dict(arrowstyle="-", color="white", lw=0.6))

ax_heat.set_title("(A) True Ore Grade Heatmap", color="white",
                  fontsize=10, pad=8)
ax_heat.set_xlabel("x (grid units)", color="white", fontsize=8)
ax_heat.set_ylabel("y (grid units)", color="white", fontsize=8)
ax_heat.tick_params(colors="white", labelsize=7)
for spine in ax_heat.spines.values():
    spine.set_edgecolor("#555555")
ax_heat.set_facecolor("#0d1b2a")

# ── Panel B: Scatter plot ─────────────────────────────────────────────────────
ax_scat = fig.add_subplot(gs[1])

# Subsample for visual clarity (every 2nd point = 625 pts)
step = 2
xs = df["x"].values.reshape(GRID_SIZE, GRID_SIZE)[::step, ::step].ravel()
ys = df["y"].values.reshape(GRID_SIZE, GRID_SIZE)[::step, ::step].ravel()
gs_vals = ore_grade[::step, ::step].ravel()

sc = ax_scat.scatter(
    xs, ys,
    c=gs_vals, cmap=geo_cmap,
    s=14, alpha=0.88, linewidths=0,
    vmin=ore_grade.min(), vmax=ore_grade.max()
)
cbar2 = fig.colorbar(sc, ax=ax_scat, fraction=0.046, pad=0.04)
cbar2.set_label("Ore grade (a.u.)", color="white", fontsize=9)
cbar2.ax.yaxis.set_tick_params(color="white")
plt.setp(cbar2.ax.yaxis.get_ticklabels(), color="white")

ax_scat.set_title("(B) Scatter Plot (every 2nd cell)", color="white",
                  fontsize=10, pad=8)
ax_scat.set_xlabel("x (grid units)", color="white", fontsize=8)
ax_scat.set_ylabel("y (grid units)", color="white", fontsize=8)
ax_scat.tick_params(colors="white", labelsize=7)
for spine in ax_scat.spines.values():
    spine.set_edgecolor("#555555")
ax_scat.set_facecolor("#0d1b2a")

# ── Panel C: Histogram ────────────────────────────────────────────────────────
ax_hist = fig.add_subplot(gs[2])
grades_flat = ore_grade.ravel()
n_bins = 45

# Colour bins by grade value
n, bin_edges, patches = ax_hist.hist(
    grades_flat, bins=n_bins,
    edgecolor="none", alpha=0.92
)
bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
norm_vals   = (bin_centres - bin_centres.min()) / (bin_centres.max() - bin_centres.min())
for patch, nv in zip(patches, norm_vals):
    patch.set_facecolor(geo_cmap(nv))

# Vertical lines for statistics
mean_g   = grades_flat.mean()
median_g = np.median(grades_flat)
ax_hist.axvline(mean_g,   color="#f9f9f9", lw=1.2, ls="--",
                label=f"Mean   {mean_g:.2f}")
ax_hist.axvline(median_g, color="#d4ac0d", lw=1.2, ls=":",
                label=f"Median {median_g:.2f}")
ax_hist.legend(fontsize=7.5, framealpha=0.25,
               labelcolor="white", facecolor="#1b2631")

ax_hist.set_title("(C) Ore Grade Distribution", color="white",
                  fontsize=10, pad=8)
ax_hist.set_xlabel("Ore grade (a.u.)", color="white", fontsize=8)
ax_hist.set_ylabel("Cell count", color="white", fontsize=8)
ax_hist.tick_params(colors="white", labelsize=7)
for spine in ax_hist.spines.values():
    spine.set_edgecolor("#555555")
ax_hist.set_facecolor("#0d1b2a")

# Add a subtle annotation about the bimodal structure
ax_hist.annotate(
    "Two peaks reflect\ndual-deposit structure",
    xy=(5.5, n.max() * 0.55),
    color="#aaaaaa", fontsize=7, ha="center",
    arrowprops=None
)

# ─────────────────────────────────────────────────────────────────────────────
# 10. SAVE FIGURE
# ─────────────────────────────────────────────────────────────────────────────
plot_path = "synthetic_ore_grade_visualization.png"
plt.savefig(plot_path, dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"[✓] Visualisation saved  →  {plot_path}")
print("\nDataset summary")
print("───────────────")
print(f"  Grid size    : {GRID_SIZE} × {GRID_SIZE} = {GRID_SIZE**2:,} cells")
print(f"  Grade min    : {ore_grade.min():.4f}")
print(f"  Grade max    : {ore_grade.max():.4f}")
print(f"  Grade mean   : {ore_grade.mean():.4f}")
print(f"  Grade std    : {ore_grade.std():.4f}")
print(f"  Cells > 3.0  : {(ore_grade > 3.0).sum():,}  (high-grade zones)")
print(f"  Cells < 0.5  : {(ore_grade < 0.5).sum():,}  (barren/low-grade)")
print(f"\nComponents saved: {output_path}, {plot_path}")
