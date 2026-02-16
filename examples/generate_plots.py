#!/usr/bin/env python3
"""Generate publication-quality diagnostic plots for all SynFin presets.

Produces three PNG files in the project root:
  - univariate_comparison.png  — price paths, return distributions, vol clustering
  - distribution_diagnostics.png — QQ plots + ACF of squared returns
  - portfolio_analysis.png — correlation heatmaps, eigenvalue spectrum, rolling corr
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.stats import norm, kurtosis, skew

from synfin import UnivariateEngine
from synfin.core.portfolio_engine import PortfolioEngine
from synfin.presets import (
    equity_calm,
    equity_crisis,
    gaussian_baseline,
    multi_asset,
    regime_switching,
    stressed_portfolio,
)

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
})

COLORS = ["#2196F3", "#4CAF50", "#F44336", "#FF9800"]
PRESET_NAMES = ["gaussian_baseline", "equity_calm", "equity_crisis", "regime_switching"]
SEED = 42
N_STEPS = 2520
N_PATHS = 500
OUT_DIR = "/Users/tamnun/projects/synfin"


def _simulate_univariate():
    """Run all 4 univariate presets and return results dict."""
    presets = {
        "gaussian_baseline": gaussian_baseline,
        "equity_calm": equity_calm,
        "equity_crisis": equity_crisis,
        "regime_switching": regime_switching,
    }
    results = {}
    for name, fn in presets.items():
        cfg = fn(n_steps=N_STEPS, n_paths=N_PATHS, seed=SEED)
        results[name] = UnivariateEngine(cfg).simulate()
        print(f"  simulated {name}")
    return results


def _simulate_multivariate():
    """Run both multivariate presets and return results dict."""
    results = {}
    for name, fn in [("multi_asset", multi_asset), ("stressed_portfolio", stressed_portfolio)]:
        cfg = fn(n_assets=5, n_steps=N_STEPS, n_paths=N_PATHS, seed=SEED)
        results[name] = PortfolioEngine(cfg).simulate()
        print(f"  simulated {name}")
    return results


def _acf(x, max_lag=50):
    """Sample autocorrelation function."""
    x = x - x.mean()
    n = len(x)
    var = np.var(x)
    if var == 0:
        return np.zeros(max_lag + 1)
    acf_vals = np.correlate(x, x, mode="full")[n - 1:]
    acf_vals = acf_vals[:max_lag + 1] / (var * n)
    return acf_vals


# ── Plot 1: Univariate Comparison ────────────────────────────────────────────

def plot_univariate_comparison(results):
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(3, 4, hspace=0.35, wspace=0.3)

    path_idx = 0

    for i, name in enumerate(PRESET_NAMES):
        res = results[name]
        col = COLORS[i]
        prices = res.prices[:, path_idx]
        rets = res.returns[:, path_idx]

        # Row 1: Price paths (5 paths)
        ax = fig.add_subplot(gs[0, i])
        for p in range(min(5, res.n_paths)):
            ax.plot(res.prices[:, p], alpha=0.6, linewidth=0.5)
        ax.set_title(name.replace("_", " ").title(), fontweight="bold")
        ax.set_ylabel("Price" if i == 0 else "")
        ax.set_xlabel("Days")

        # Row 2: Return distribution
        ax = fig.add_subplot(gs[1, i])
        ax.hist(rets, bins=80, density=True, alpha=0.7, color=col, edgecolor="none")
        x_grid = np.linspace(rets.min(), rets.max(), 200)
        ax.plot(x_grid, norm.pdf(x_grid, rets.mean(), rets.std()), "k--",
                linewidth=1, alpha=0.7, label="Normal")
        kurt_val = kurtosis(rets, fisher=True)
        skew_val = skew(rets)
        ax.set_title(f"kurt={kurt_val:.1f}, skew={skew_val:.2f}", fontsize=8)
        ax.set_ylabel("Density" if i == 0 else "")
        ax.set_xlabel("Return")

        # Row 3: Conditional volatility
        ax = fig.add_subplot(gs[2, i])
        ax.plot(res.conditional_vol[:, path_idx] * np.sqrt(252) * 100,
                color=col, linewidth=0.5, alpha=0.8)
        ax.set_title("Ann. Cond. Vol (%)", fontsize=8)
        ax.set_ylabel("Vol (%)" if i == 0 else "")
        ax.set_xlabel("Days")

    fig.suptitle("SynFin Univariate Preset Comparison", fontsize=13, fontweight="bold", y=0.98)
    out = f"{OUT_DIR}/univariate_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


# ── Plot 2: Distribution Diagnostics ─────────────────────────────────────────

def plot_distribution_diagnostics(results):
    fig = plt.figure(figsize=(14, 7))
    gs = gridspec.GridSpec(2, 4, hspace=0.35, wspace=0.3)

    for i, name in enumerate(PRESET_NAMES):
        res = results[name]
        col = COLORS[i]
        rets = res.returns[:, 0]

        # Row 1: QQ plot against normal
        ax = fig.add_subplot(gs[0, i])
        sorted_rets = np.sort(rets)
        n = len(sorted_rets)
        theoretical = norm.ppf(np.linspace(1 / (n + 1), n / (n + 1), n))
        ax.scatter(theoretical, sorted_rets, s=1, alpha=0.4, color=col)
        lim = max(abs(theoretical.min()), abs(theoretical.max()))
        ax.plot([-lim, lim], [-lim * rets.std() + rets.mean(),
                              lim * rets.std() + rets.mean()],
                "k--", linewidth=0.8, alpha=0.6)
        ax.set_title(name.replace("_", " ").title(), fontweight="bold")
        ax.set_ylabel("Sample quantiles" if i == 0 else "")
        ax.set_xlabel("Theoretical quantiles")

        # Row 2: ACF of squared returns (vol clustering proxy)
        ax = fig.add_subplot(gs[1, i])
        sq_rets = rets ** 2
        acf_vals = _acf(sq_rets, max_lag=50)
        ax.bar(range(len(acf_vals)), acf_vals, color=col, alpha=0.7, width=1.0)
        # 95% CI
        ci = 1.96 / np.sqrt(len(sq_rets))
        ax.axhline(ci, color="k", linestyle="--", linewidth=0.7, alpha=0.5)
        ax.axhline(-ci, color="k", linestyle="--", linewidth=0.7, alpha=0.5)
        ax.set_title("ACF of $r_t^2$", fontsize=9)
        ax.set_ylabel("ACF" if i == 0 else "")
        ax.set_xlabel("Lag")

    fig.suptitle("SynFin Distribution Diagnostics", fontsize=13, fontweight="bold", y=0.98)
    out = f"{OUT_DIR}/distribution_diagnostics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


# ── Plot 3: Portfolio Analysis ────────────────────────────────────────────────

def plot_portfolio_analysis(mv_results):
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(3, 2, hspace=0.4, wspace=0.3)

    for j, (name, res) in enumerate(mv_results.items()):
        n_assets = res.n_assets
        panel = res.returns_panel[:, :, 0]  # (N, T) for path 0
        nice_name = name.replace("_", " ").title()

        # Row 1: Correlation heatmap (full-sample)
        ax = fig.add_subplot(gs[0, j])
        corr = np.corrcoef(panel)
        im = ax.imshow(corr, vmin=0, vmax=1, cmap="RdYlBu_r", aspect="equal")
        ax.set_xticks(range(n_assets))
        ax.set_yticks(range(n_assets))
        ax.set_xticklabels([f"A{i+1}" for i in range(n_assets)], fontsize=8)
        ax.set_yticklabels([f"A{i+1}" for i in range(n_assets)], fontsize=8)
        for ii in range(n_assets):
            for jj in range(n_assets):
                ax.text(jj, ii, f"{corr[ii, jj]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{nice_name} — Correlation", fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.8)

        # Row 2: Eigenvalue spectrum
        ax = fig.add_subplot(gs[1, j])
        eigs = res.eigenvalue_spectrum(path_idx=0)
        ax.bar(range(1, len(eigs) + 1), eigs, color="#2196F3" if j == 0 else "#F44336",
               alpha=0.8, edgecolor="white")
        # Marchenko-Pastur upper bound
        T = res.n_steps
        q = n_assets / T
        mp_upper = (1 + np.sqrt(q)) ** 2
        ax.axhline(mp_upper, color="k", linestyle="--", linewidth=1, alpha=0.6,
                    label=f"MP upper = {mp_upper:.2f}")
        ax.set_xlabel("Eigenvalue index")
        ax.set_ylabel("Eigenvalue")
        ax.set_title(f"{nice_name} — Eigenvalue Spectrum", fontweight="bold")
        ax.legend(fontsize=8)

        # Row 3: Rolling correlation (mean off-diagonal)
        ax = fig.add_subplot(gs[2, j])
        window = 63
        rolling_corr = res.realized_correlation(window=window, path_idx=0)  # (T-w+1, N, N)
        mask = np.triu(np.ones((n_assets, n_assets), dtype=bool), k=1)
        mean_corr = np.array([rc[mask].mean() for rc in rolling_corr])
        ax.plot(range(window - 1, window - 1 + len(mean_corr)), mean_corr,
                color="#2196F3" if j == 0 else "#F44336", linewidth=0.8)
        ax.axhline(corr[mask].mean(), color="k", linestyle="--", linewidth=0.8,
                    alpha=0.5, label=f"Full-sample = {corr[mask].mean():.2f}")
        ax.set_xlabel("Days")
        ax.set_ylabel("Mean pairwise corr")
        ax.set_title(f"{nice_name} — Rolling Correlation ({window}d)", fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("SynFin Portfolio Analysis", fontsize=13, fontweight="bold", y=0.98)
    out = f"{OUT_DIR}/portfolio_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Simulating univariate presets...")
    uv = _simulate_univariate()

    print("Simulating multivariate presets...")
    mv = _simulate_multivariate()

    print("Generating plots...")
    plot_univariate_comparison(uv)
    plot_distribution_diagnostics(uv)
    plot_portfolio_analysis(mv)

    print("Done.")
