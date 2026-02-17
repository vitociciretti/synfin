"""Validation pipeline and report aggregation.

Orchestrates the five validation levels and produces a
structured report with pass/fail summary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import pandas as pd

from synfin.config import ValidationConfig
from synfin.core.result import PortfolioResult, UnivariateResult
from synfin.types import CheckResult
from synfin.validation.level1_marginal import ValidationResult, run_level1
from synfin.validation.level2_joint import run_level2
from synfin.validation.level3_dynamics import run_level3
from synfin.validation.level4_coverage import run_level4
from synfin.validation.level5_discriminative import run_level5


# ---------------------------------------------------------------------------
# Report container
# ---------------------------------------------------------------------------
@dataclass
class ValidationReport:
    """Aggregated results from all validation levels."""

    level1_results: List[ValidationResult] = field(default_factory=list)
    level2_results: List[ValidationResult] = field(default_factory=list)
    level3_results: List[ValidationResult] = field(default_factory=list)
    level4_results: List[ValidationResult] = field(default_factory=list)
    level5_results: List[ValidationResult] = field(default_factory=list)

    @property
    def all_results(self) -> List[ValidationResult]:
        return (
            self.level1_results
            + self.level2_results
            + self.level3_results
            + self.level4_results
            + self.level5_results
        )

    @property
    def pass_rate(self) -> float:
        """Fraction of non-SKIP tests that passed."""
        active = [r for r in self.all_results if r.result != CheckResult.SKIP]
        if not active:
            return 0.0
        n_pass = sum(1 for r in active if r.result == CheckResult.PASS)
        return n_pass / len(active)

    def summary(self) -> str:
        """Return a formatted text summary of all results."""
        lines = ["=" * 60, "SYNFIN VALIDATION REPORT", "=" * 60, ""]

        level_names = {
            1: "Level 1 - Marginal Realism",
            2: "Level 2 - Joint Realism",
            3: "Level 3 - Dynamic Realism",
            4: "Level 4 - Coverage",
            5: "Level 5 - Discriminative Power",
        }

        for level_num, results in [
            (1, self.level1_results),
            (2, self.level2_results),
            (3, self.level3_results),
            (4, self.level4_results),
            (5, self.level5_results),
        ]:
            if not results:
                continue
            lines.append(f"--- {level_names[level_num]} ---")
            for r in results:
                icon = {
                    CheckResult.PASS: "[PASS]",
                    CheckResult.FAIL: "[FAIL]",
                    CheckResult.WARN: "[WARN]",
                    CheckResult.SKIP: "[SKIP]",
                }[r.result]
                lines.append(
                    f"  {icon} {r.name:35s}  "
                    f"stat={r.statistic:+.4f}  thr={r.threshold:+.4f}"
                )
            lines.append("")

        active = [r for r in self.all_results if r.result != CheckResult.SKIP]
        n_pass = sum(1 for r in active if r.result == CheckResult.PASS)
        n_warn = sum(1 for r in active if r.result == CheckResult.WARN)
        n_fail = sum(1 for r in active if r.result == CheckResult.FAIL)
        n_skip = sum(1 for r in self.all_results if r.result == CheckResult.SKIP)

        lines.append("-" * 60)
        lines.append(
            f"TOTAL: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL, "
            f"{n_skip} SKIP  |  Pass rate: {self.pass_rate:.0%}"
        )
        lines.append("=" * 60)
        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """Export all results to a DataFrame."""
        rows = []
        for r in self.all_results:
            rows.append({
                "level": r.level.value,
                "name": r.name,
                "result": r.result.name,
                "statistic": r.statistic,
                "threshold": r.threshold,
                "detail": r.detail,
            })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class ValidationPipeline:
    """Orchestrates validation across all enabled levels."""

    def __init__(self, config: ValidationConfig | None = None) -> None:
        self._config = config or ValidationConfig()

    def validate_univariate(
        self, result: UnivariateResult,
    ) -> ValidationReport:
        """Run all enabled validation levels on a univariate result.

        Parameters
        ----------
        result : UnivariateResult
            Simulation output to validate.

        Returns
        -------
        ValidationReport
        """
        cfg = self._config
        report = ValidationReport()

        if cfg.level1_enabled:
            report.level1_results = run_level1(result, cfg)

        if cfg.level3_enabled:
            report.level3_results = run_level3(result, cfg)

        if cfg.level4_enabled:
            report.level4_results = run_level4(result, cfg)

        if cfg.level5_enabled:
            report.level5_results = run_level5(result, cfg)

        return report

    def validate_portfolio(
        self, portfolio_result: PortfolioResult,
    ) -> ValidationReport:
        """Run all enabled levels on a portfolio result.

        Level 1, 3-5 are run on **every** asset's UnivariateResult
        and the results are aggregated. Level 2 is run on the
        PortfolioResult (joint tests).

        Parameters
        ----------
        portfolio_result : PortfolioResult

        Returns
        -------
        ValidationReport
        """
        cfg = self._config
        report = ValidationReport()
        assets = portfolio_result.asset_results

        if cfg.level1_enabled:
            for asset in assets:
                report.level1_results.extend(run_level1(asset, cfg))

        if cfg.level2_enabled:
            report.level2_results = run_level2(portfolio_result, cfg)

        if cfg.level3_enabled:
            for asset in assets:
                report.level3_results.extend(run_level3(asset, cfg))

        if cfg.level4_enabled:
            for asset in assets:
                report.level4_results.extend(run_level4(asset, cfg))

        if cfg.level5_enabled:
            for asset in assets:
                report.level5_results.extend(run_level5(asset, cfg))

        return report

