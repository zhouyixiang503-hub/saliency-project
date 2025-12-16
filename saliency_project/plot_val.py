# plot_val.py
# Robust plotting for saliency validation metrics CSV
# - Hist + KDE (no scipy needed)
# - mean/median lines
# - smart bins (Freedman–Diaconis)
# - tolerant to column name case (CC/cc, KL/kl)
# - category optional

import os
import math
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -------------------------
# Utilities
# -------------------------
def _pick_col(df, candidates):
    """Return the first existing column name from candidates (case-insensitive)."""
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def freedman_diaconis_bins(x, max_bins=80, min_bins=10):
    """
    Freedman–Diaconis rule for bin width:
      h = 2 * IQR * n^{-1/3}
      bins = (max - min) / h
    Works well for continuous metrics; clamps to [min_bins, max_bins].
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return min_bins

    q25, q75 = np.percentile(x, [25, 75])
    iqr = q75 - q25
    if iqr <= 0:
        # fallback: sqrt rule
        b = int(np.sqrt(n))
        return int(np.clip(b, min_bins, max_bins))

    h = 2.0 * iqr * (n ** (-1.0 / 3.0))
    if h <= 0:
        b = int(np.sqrt(n))
        return int(np.clip(b, min_bins, max_bins))

    rng = float(np.max(x) - np.min(x))
    if rng <= 0:
        return min_bins

    b = int(math.ceil(rng / h))
    return int(np.clip(b, min_bins, max_bins))


def kde_gaussian(x, grid, bw=None):
    """
    Gaussian KDE without scipy.
    Uses Silverman's rule of thumb for bandwidth if bw is None:
      bw = 1.06 * std * n^{-1/5}
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.zeros_like(grid)

    std = np.std(x, ddof=1) if n > 1 else 0.0
    if bw is None:
        bw = 1.06 * std * (n ** (-1.0 / 5.0)) if std > 0 else None

    if bw is None or bw <= 1e-12:
        # If variance ~0, return a spike-like very narrow gaussian around the mean
        mu = float(np.mean(x))
        bw = max(1e-3, 0.01 * (np.max(x) - np.min(x) + 1e-6))
        return np.exp(-0.5 * ((grid - mu) / bw) ** 2) / (bw * np.sqrt(2 * np.pi))

    # Vectorized KDE:
    # density(g) = mean( gaussian((g - xi)/bw) ) / bw
    diffs = (grid[:, None] - x[None, :]) / bw
    dens = np.mean(np.exp(-0.5 * diffs * diffs), axis=1) / (bw * np.sqrt(2 * np.pi))
    return dens


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


# -------------------------
# Plotting
# -------------------------
def plot_hist_kde(ax, x, title, xlabel, mode="paper"):
    """
    mode:
      - "engineer": dense ticks, less decoration, more raw detail
      - "paper": cleaner, readable, balanced
      - "intuition": more annotation, slightly smoother KDE
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        ax.set_title(title)
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center")
        return

    bins = freedman_diaconis_bins(x)
    ax.hist(x, bins=bins, density=True, alpha=0.35, edgecolor="none")

    # KDE grid
    xmin, xmax = float(np.min(x)), float(np.max(x))
    pad = 0.05 * (xmax - xmin + 1e-9)
    grid = np.linspace(xmin - pad, xmax + pad, 400)

    bw = None
    if mode == "intuition":
        # slightly smoother KDE
        std = np.std(x, ddof=1) if len(x) > 1 else 0.0
        if std > 0:
            bw = 1.06 * std * (len(x) ** (-1.0 / 5.0)) * 1.25

    dens = kde_gaussian(x, grid, bw=bw)
    ax.plot(grid, dens, linewidth=2)

    mean_v = float(np.mean(x))
    med_v = float(np.median(x))

    ax.axvline(mean_v, linestyle="--", linewidth=1.8)
    ax.axvline(med_v, linestyle=":", linewidth=2.2)

    # annotate
    ytop = ax.get_ylim()[1]
    ax.text(mean_v, 0.92 * ytop, f"mean={mean_v:.4f}", rotation=90, va="top", ha="right")
    ax.text(med_v, 0.92 * ytop, f"median={med_v:.4f}", rotation=90, va="top", ha="left")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")

    if mode == "paper":
        ax.grid(True, alpha=0.25)
    elif mode == "intuition":
        ax.grid(True, alpha=0.35)
    else:  # engineer
        ax.grid(True, alpha=0.15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="runs/val_metrics.csv", help="Path to val_metrics.csv")
    parser.add_argument("--outdir", type=str, default="runs/plots", help="Where to save figures")
    parser.add_argument("--mode", type=str, default="paper", choices=["engineer", "paper", "intuition"],
                        help="Plot style mode")
    parser.add_argument("--topk", type=int, default=25, help="Top-K categories to show (by count)")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    df = pd.read_csv(args.csv)

    cc_col = _pick_col(df, ["CC", "cc"])
    kl_col = _pick_col(df, ["KL", "kl", "KLD", "kld"])
    cat_col = _pick_col(df, ["category", "cat", "class", "label"])

    if cc_col is None or kl_col is None:
        raise ValueError(f"CSV missing metric columns. Found columns: {list(df.columns)}")

    # normalize
    if cat_col is None:
        df["category"] = "unknown"
        cat_col = "category"

    # coerce numeric
    df[cc_col] = pd.to_numeric(df[cc_col], errors="coerce")
    df[kl_col] = pd.to_numeric(df[kl_col], errors="coerce")
    df[cat_col] = df[cat_col].astype(str).fillna("unknown")

    # drop invalid rows for plotting
    dvalid = df[np.isfinite(df[cc_col]) & np.isfinite(df[kl_col])].copy()
    if len(dvalid) == 0:
        raise ValueError("No valid rows after numeric conversion for CC/KL.")

    outdir = ensure_dir(args.outdir)

    # ---- Overall (Hist+KDE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plot_hist_kde(axes[0], dvalid[cc_col].values, "CC distribution (overall)", "CC", mode=args.mode)
    plot_hist_kde(axes[1], dvalid[kl_col].values, "KL distribution (overall)", "KL", mode=args.mode)
    fig.tight_layout()
    overall_path = os.path.join(outdir, "overall_hist_kde.png")
    fig.savefig(overall_path, dpi=200)
    plt.close(fig)

    # ---- By category (mean + median + count)
    grp = dvalid.groupby(cat_col).agg(
        n=(cc_col, "size"),
        cc_mean=(cc_col, "mean"),
        cc_med=(cc_col, "median"),
        kl_mean=(kl_col, "mean"),
        kl_med=(kl_col, "median"),
    ).reset_index()

    grp = grp.sort_values("n", ascending=False)
    grp_top = grp.head(args.topk).copy()

    # CC by category
    fig = plt.figure(figsize=(12, 6))
    x = np.arange(len(grp_top))
    plt.bar(x, grp_top["cc_mean"].values, alpha=0.65, label="mean")
    plt.scatter(x, grp_top["cc_med"].values, marker="x", s=50, label="median")
    plt.xticks(x, grp_top[cat_col].values, rotation=45, ha="right")
    plt.ylabel("CC")
    plt.title(f"CC by category (Top {len(grp_top)} by count)")
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    cc_path = os.path.join(outdir, "cc_by_category.png")
    plt.savefig(cc_path, dpi=200)
    plt.close()

    # KL by category
    fig = plt.figure(figsize=(12, 6))
    x = np.arange(len(grp_top))
    plt.bar(x, grp_top["kl_mean"].values, alpha=0.65, label="mean")
    plt.scatter(x, grp_top["kl_med"].values, marker="x", s=50, label="median")
    plt.xticks(x, grp_top[cat_col].values, rotation=45, ha="right")
    plt.ylabel("KL")
    plt.title(f"KL by category (Top {len(grp_top)} by count)")
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    kl_path = os.path.join(outdir, "kl_by_category.png")
    plt.savefig(kl_path, dpi=200)
    plt.close()

    print("Done.")
    print(f"Read CSV: {args.csv}")
    print(f"Using CC column: {cc_col}")
    print(f"Using KL column: {kl_col}")
    print(f"Using category column: {cat_col}")
    print(f"Saved: {overall_path}")
    print(f"Saved: {cc_path}")
    print(f"Saved: {kl_path}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()