"""Level 2 – Joint / multivariate realism tests.

These tests assess cross-asset dependence properties: eigenvalue
spectrum versus random-matrix theory predictions, pairwise correlation
distributions, and lower-tail dependence.
"""

from __future__ import annotations

from typing import List

import numpy as np

from synfin.config import ValidationConfig
from synfin.types import CheckResult, ValidationLevel
from synfin.core.result import PortfolioResult
from synfin.multivariate.correlation import CorrelationMatrix
from synfin.validation.level1_marginal import ValidationResult


# ---------------------------------------------------------------------------
_LEVEL = ValidationLevel.JOINT


# ---------------------------------------------------------------------------
# Test 1 – Eigenvalue spectrum vs Marchenko-Pastur
# ---------------------------------------------------------------------------
def test_eigenvalue_spectrum(
    portfolio_result: PortfolioResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that the eigenvalue spectrum contains signal eigenvalues.

    Signal eigenvalues are those exceeding the Marchenko-Pastur upper
    bound for a purely random correlation matrix.  At least one signal
    eigenvalue should exist (the market factor), but if more than half
    of all eigenvalues are classified as signal, the correlation
    structure may be unrealistically strong.

    PASS  if 1 <= n_signal <= floor(N/2)
    WARN  if n_signal > floor(N/2)
    FAIL  if n_signal == 0
    """
    N = portfolio_result.n_assets
    T = portfolio_result.n_steps
    M = portfolio_result.n_paths
    _, lambda_max = CorrelationMatrix.marchenko_pastur_bounds(N, T)

    # Aggregate across multiple paths (up to 10) for robustness
    n_sample_paths = min(M, 10)
    signal_counts = []
    for p_idx in range(n_sample_paths):
        eigenvalues = portfolio_result.eigenvalue_spectrum(path_idx=p_idx)
        signal_counts.append(int(np.sum(eigenvalues > lambda_max)))
    n_signal = int(np.median(signal_counts))

    if n_signal == 0:
        outcome = CheckResult.FAIL
    elif n_signal > N / 2:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.PASS

    return ValidationResult(
        name="eigenvalue_spectrum",
        level=_LEVEL,
        result=outcome,
        statistic=float(n_signal),
        threshold=1.0,
        detail=(
            f"{n_signal} of {N} eigenvalues above MP upper bound "
            f"({lambda_max:.4f}).  "
            f"PASS if 1 <= n_signal <= {N // 2}, WARN if > {N // 2}."
        ),
    )


# ---------------------------------------------------------------------------
# Test 2 – Pairwise correlation distribution
# ---------------------------------------------------------------------------
def test_pairwise_correlation_distribution(
    portfolio_result: PortfolioResult,
    significance: float = 0.05,
    corr_range_low: float = 0.05,
    corr_range_high: float = 0.80,
) -> ValidationResult:
    """Check that pairwise correlations are in a realistic range.

    We compute the sample correlation matrix for a single path and
    extract the upper-triangle entries.  The mean absolute correlation
    should be between ``corr_range_low`` and ``corr_range_high``.

    PASS  if corr_range_low <= mean|rho| <= corr_range_high
    FAIL  otherwise
    """
    N = portfolio_result.n_assets
    M = portfolio_result.n_paths
    n_sample_paths = min(M, 10)

    # Aggregate pairwise correlations across multiple paths
    abs_corr_values = []
    for p_idx in range(n_sample_paths):
        panel = portfolio_result.returns_panel[:, :, p_idx]  # (N, T)
        R = np.corrcoef(panel)  # (N, N)
        upper_idx = np.triu_indices(N, k=1)
        abs_corr_values.append(np.mean(np.abs(R[upper_idx])))

    mean_abs_corr = float(np.median(abs_corr_values))

    if corr_range_low <= mean_abs_corr <= corr_range_high:
        outcome = CheckResult.PASS
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="pairwise_correlation_distribution",
        level=_LEVEL,
        result=outcome,
        statistic=mean_abs_corr,
        threshold=corr_range_low,
        detail=(
            f"Mean |correlation| = {mean_abs_corr:.4f} over "
            f"{N * (N - 1) // 2} pairs (PASS if in "
            f"[{corr_range_low}, {corr_range_high}])."
        ),
    )


# ---------------------------------------------------------------------------
# Test 3 – Tail dependence
# ---------------------------------------------------------------------------
def test_tail_dependence(
    portfolio_result: PortfolioResult,
    significance: float = 0.05,
    tail_quantile: float = 0.05,
) -> ValidationResult:
    """Estimate lower-tail dependence between asset pairs.

    For each pair of assets we count the fraction of time that both
    are simultaneously below their ``tail_quantile`` percentile.  Under
    independence this fraction would be tail_quantile^2.  For Student-t
    copula dependence structures the lower-tail dependence coefficient
    chi_lower should be strictly greater than zero.

    PASS  if median chi_lower > 0 (i.e., above the independence level)
    FAIL  otherwise
    """
    N = portfolio_result.n_assets
    T = portfolio_result.n_steps
    M = portfolio_result.n_paths
    n_sample_paths = min(M, 10)

    # Aggregate tail dependence across multiple paths
    chi_values: list[float] = []
    for p_idx in range(n_sample_paths):
        panel = portfolio_result.returns_panel[:, :, p_idx]  # (N, T)
        for i in range(N):
            for j in range(i + 1, N):
                thresh_i = np.quantile(panel[i], tail_quantile)
                thresh_j = np.quantile(panel[j], tail_quantile)
                joint_exceedance = np.mean(
                    (panel[i] < thresh_i) & (panel[j] < thresh_j)
                )
                chi_lower = joint_exceedance / tail_quantile - tail_quantile
                chi_values.append(chi_lower)

    if len(chi_values) == 0:
        return ValidationResult(
            name="tail_dependence",
            level=_LEVEL,
            result=CheckResult.SKIP,
            statistic=0.0,
            threshold=0.0,
            detail="Fewer than 2 assets; tail dependence test skipped.",
        )

    median_chi = float(np.median(chi_values))
    outcome = CheckResult.PASS if median_chi > 0.0 else CheckResult.FAIL

    return ValidationResult(
        name="tail_dependence",
        level=_LEVEL,
        result=outcome,
        statistic=median_chi,
        threshold=0.0,
        detail=(
            f"Median lower-tail chi = {median_chi:.6f} across "
            f"{len(chi_values)} pairs (PASS if > 0, "
            f"quantile={tail_quantile})."
        ),
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_level2(
    portfolio_result: PortfolioResult,
    config: ValidationConfig | float = 0.05,
) -> List[ValidationResult]:
    """Execute all Level-2 joint / multivariate realism tests.

    Parameters
    ----------
    portfolio_result : PortfolioResult
        Multi-asset simulation output to validate.
    config : ValidationConfig or float
        Full validation config, or significance level for backward compat.

    Returns
    -------
    list[ValidationResult]
        One entry per test.
    """
    if isinstance(config, (int, float)):
        sig = float(config)
        corr_low, corr_high = 0.05, 0.80
        tail_q = 0.05
    else:
        sig = config.significance_level
        corr_low = config.corr_range_low
        corr_high = config.corr_range_high
        tail_q = config.tail_quantile

    return [
        test_eigenvalue_spectrum(portfolio_result, sig),
        test_pairwise_correlation_distribution(
            portfolio_result, sig,
            corr_range_low=corr_low, corr_range_high=corr_high,
        ),
        test_tail_dependence(portfolio_result, sig, tail_quantile=tail_q),
    ]
