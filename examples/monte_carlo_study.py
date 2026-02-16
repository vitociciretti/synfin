#!/usr/bin/env python3
"""Monte Carlo simulation study for SynFin preset calibration validation.

Runs R independent simulations per preset, computes summary statistics,
and flags implausible behaviour with PASS / WARN / FAIL checks.
"""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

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

# ── Parameters ───────────────────────────────────────────────────────────────
R = 50  # repetitions per preset
N_STEPS = 2520  # 10 years daily
N_PATHS = 200
BASE_SEED = 1000

UNIVARIATE_PRESETS = {
    "gaussian_baseline": gaussian_baseline,
    "equity_calm": equity_calm,
    "equity_crisis": equity_crisis,
    "regime_switching": regime_switching,
}

MULTIVARIATE_PRESETS = {
    "multi_asset": multi_asset,
    "stressed_portfolio": stressed_portfolio,
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def _univariate_stats(result) -> dict:
    """Compute summary statistics from a UnivariateResult (medians across paths)."""
    rets = result.returns  # (T, M)
    ann_ret = np.median(rets.mean(axis=0)) * 252
    ann_vol = np.median(rets.std(axis=0, ddof=1)) * np.sqrt(252)
    mdd = np.median(result.max_drawdown())
    kurt = np.median(kurtosis(rets, axis=0, fisher=True))  # excess kurtosis
    sk = np.median(skew(rets, axis=0))
    sr = np.median(result.sharpe_ratio())
    return {
        "Ann. Return (%)": ann_ret * 100,
        "Ann. Vol (%)": ann_vol * 100,
        "Max DD (%)": mdd * 100,
        "Kurtosis": kurt,
        "Skewness": sk,
        "Sharpe": sr,
    }


def _run_univariate(preset_fn, run_idx: int) -> dict:
    seed = BASE_SEED + run_idx
    cfg = preset_fn(n_steps=N_STEPS, n_paths=N_PATHS, seed=seed)
    result = UnivariateEngine(cfg).simulate()
    return _univariate_stats(result)


def _run_multivariate(preset_fn, run_idx: int) -> dict:
    seed = BASE_SEED + run_idx
    cfg = preset_fn(n_assets=5, n_steps=N_STEPS, n_paths=N_PATHS, seed=seed)
    result = PortfolioEngine(cfg).simulate()

    # Average per-asset stats across assets
    per_asset = [_univariate_stats(ar) for ar in result.asset_results]
    avg = {}
    for key in per_asset[0]:
        avg[key] = np.mean([d[key] for d in per_asset])

    # Mean pairwise correlation (full-sample, path 0)
    panel = result.returns_panel[:, :, 0]  # (N, T)
    corr = np.corrcoef(panel)
    n = corr.shape[0]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    avg["Mean Pairwise Corr"] = corr[mask].mean()

    # Top eigenvalue ratio
    eigs = result.eigenvalue_spectrum(path_idx=0)
    avg["Top Eigenvalue Ratio"] = eigs[0] / eigs.sum()

    return avg


# ── Checks ───────────────────────────────────────────────────────────────────

def _check(name: str, mean_val: float, is_gaussian: bool = False) -> str:
    if name == "Ann. Return (%)":
        if mean_val < -10 or mean_val > 20:
            return "FAIL"
        if mean_val < -5 or mean_val > 15:
            return "WARN"
        return "PASS"
    if name == "Ann. Vol (%)":
        if mean_val < 5 or mean_val > 50:
            return "WARN"
        return "PASS"
    if name == "Max DD (%)":
        if mean_val > 0 or mean_val < -100:
            return "FAIL"
        if mean_val < -70 or mean_val > -5:
            return "WARN"
        return "PASS"
    if name == "Kurtosis":
        if not is_gaussian and mean_val < 2.5:
            return "WARN"
        return "PASS"
    if name == "Mean Pairwise Corr":
        if mean_val < 0.05 or mean_val > 0.95:
            return "WARN"
        return "PASS"
    return "PASS"


# ── Main ─────────────────────────────────────────────────────────────────────

def run_study():
    n_presets = len(UNIVARIATE_PRESETS) + len(MULTIVARIATE_PRESETS)
    print("=" * 62)
    print(f"  SynFin Monte Carlo Study — {R} runs × {n_presets} presets")
    print("=" * 62)

    all_ok = True

    # Univariate presets
    for preset_name, preset_fn in UNIVARIATE_PRESETS.items():
        print(f"\n── {preset_name} " + "─" * max(0, 50 - len(preset_name)))
        rows = []
        for i in range(R):
            rows.append(_run_univariate(preset_fn, i))
            if (i + 1) % 10 == 0:
                print(f"  ... {i + 1}/{R} runs done")
        df = pd.DataFrame(rows)
        is_gaussian = preset_name == "gaussian_baseline"
        all_ok &= _print_summary(df, is_gaussian)

    # Multivariate presets
    for preset_name, preset_fn in MULTIVARIATE_PRESETS.items():
        print(f"\n── {preset_name} (5 assets) " + "─" * max(0, 40 - len(preset_name)))
        rows = []
        for i in range(R):
            rows.append(_run_multivariate(preset_fn, i))
            if (i + 1) % 10 == 0:
                print(f"  ... {i + 1}/{R} runs done")
        df = pd.DataFrame(rows)
        all_ok &= _print_summary(df, is_gaussian=False)

    print("\n" + "=" * 62)
    if all_ok:
        print("  RESULT: All checks PASSED")
    else:
        print("  RESULT: Some checks had WARN or FAIL — review above")
    print("=" * 62)


def _print_summary(df: pd.DataFrame, is_gaussian: bool) -> bool:
    all_pass = True
    header = f"{'Statistic':<22s} {'Mean':>7s} {'Std':>7s}  {'[5th, 95th]':>16s}  {'Check':>5s}"
    print(header)
    print("-" * len(header))
    for col in df.columns:
        vals = df[col].values
        m = np.mean(vals)
        s = np.std(vals, ddof=1)
        p5, p95 = np.percentile(vals, [5, 95])
        check = _check(col, m, is_gaussian)
        if check != "PASS":
            all_pass = False
        fmt_range = f"[{p5:>6.1f}, {p95:>6.1f}]"
        print(f"{col:<22s} {m:>7.2f} {s:>7.2f}  {fmt_range:>16s}  {check:>5s}")
    return all_pass


if __name__ == "__main__":
    run_study()
