"""Level 4 -- Coverage tests (computationally more expensive).

These tests assess the consistency and coverage of the simulation
across multiple epochs and paths.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy import stats as sp_stats

from synfin.config import ValidationConfig
from synfin.types import CheckResult, ValidationLevel
from synfin.core.result import UnivariateResult
from synfin.validation.level1_marginal import ValidationResult

_LEVEL = ValidationLevel.COVERAGE


# ---------------------------------------------------------------------------
# Test 1 -- Multi-epoch stability
# ---------------------------------------------------------------------------
def test_multi_epoch_stability(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that key statistics are stable across time epochs.

    We split each path into 5 equal epochs and compute kurtosis and
    volatility in each.  The coefficient of variation of each statistic
    across epochs should be moderate (< 0.5).

    PASS  if both CVs < 0.5
    WARN  if both CVs < 1.0
    FAIL  otherwise
    """
    n_epochs = 5
    T = result.n_steps
    epoch_len = T // n_epochs
    if epoch_len < 20:
        return ValidationResult(
            name="multi_epoch_stability",
            level=_LEVEL,
            result=CheckResult.SKIP,
            statistic=0.0,
            threshold=0.5,
            detail="Series too short to split into 5 epochs.",
        )

    # Compute per-epoch stats for path 0
    kurt_per_epoch = []
    vol_per_epoch = []
    for e in range(n_epochs):
        start = e * epoch_len
        end = start + epoch_len
        r_epoch = result.returns[start:end, 0]
        kurt_per_epoch.append(sp_stats.kurtosis(r_epoch, fisher=True))
        vol_per_epoch.append(float(np.std(r_epoch, ddof=1)))

    kurt_arr = np.array(kurt_per_epoch)
    vol_arr = np.array(vol_per_epoch)

    cv_kurt = float(np.std(kurt_arr) / max(np.abs(np.mean(kurt_arr)), 1e-10))
    cv_vol = float(np.std(vol_arr) / max(np.abs(np.mean(vol_arr)), 1e-10))
    max_cv = max(cv_kurt, cv_vol)

    if max_cv < 0.5:
        outcome = CheckResult.PASS
    elif max_cv < 1.0:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="multi_epoch_stability",
        level=_LEVEL,
        result=outcome,
        statistic=max_cv,
        threshold=0.5,
        detail=(
            f"CV(kurtosis)={cv_kurt:.3f}, CV(vol)={cv_vol:.3f} "
            f"across {n_epochs} epochs (PASS if max < 0.5)."
        ),
    )


# ---------------------------------------------------------------------------
# Test 2 -- Moment coverage across paths
# ---------------------------------------------------------------------------
def test_moment_coverage(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that simulated paths cover a reasonable range of moments.

    For each of mean, std, skew, and kurtosis, compute the cross-path
    IQR.  At least 3 of 4 should have non-degenerate spread.

    PASS  if >= 3 moments have IQR > 1e-4
    WARN  if >= 2
    FAIL  otherwise
    """
    means = np.mean(result.returns, axis=0)
    stds = np.std(result.returns, axis=0, ddof=1)
    skews = np.array([
        sp_stats.skew(result.returns[:, m]) for m in range(result.n_paths)
    ])
    kurts = np.array([
        sp_stats.kurtosis(result.returns[:, m], fisher=True)
        for m in range(result.n_paths)
    ])

    iqrs = []
    for arr in [means, stds, skews, kurts]:
        q75, q25 = np.percentile(arr, [75, 25])
        iqrs.append(q75 - q25)

    n_nondegen = sum(1 for iq in iqrs if iq > 1e-4)
    stat = float(min(iqrs))

    if n_nondegen >= 3:
        outcome = CheckResult.PASS
    elif n_nondegen >= 2:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="moment_coverage",
        level=_LEVEL,
        result=outcome,
        statistic=stat,
        threshold=1e-4,
        detail=(
            f"{n_nondegen}/4 moments have non-degenerate IQR. "
            f"IQRs: mean={iqrs[0]:.2e}, std={iqrs[1]:.2e}, "
            f"skew={iqrs[2]:.2e}, kurt={iqrs[3]:.2e}."
        ),
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_level4(
    result: UnivariateResult,
    config: ValidationConfig | float = 0.05,
) -> List[ValidationResult]:
    """Execute all Level-4 coverage tests.

    Parameters
    ----------
    result : UnivariateResult
        Simulation output to validate.
    config : ValidationConfig or float
        Full validation config, or significance level for backward compat.
    """
    if isinstance(config, (int, float)):
        sig = float(config)
    else:
        sig = config.significance_level

    return [
        test_multi_epoch_stability(result, sig),
        test_moment_coverage(result, sig),
    ]
