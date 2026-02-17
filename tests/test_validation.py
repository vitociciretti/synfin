"""Tests for the SynFin validation framework: Level 1, Level 3, and the pipeline."""

import numpy as np
import pandas as pd
import pytest

from synfin import UnivariateEngine, UnivariateConfig
from synfin.config import (
    InnovationConfig,
    VolatilityConfig,
    MeanConfig,
    RegimeConfig,
    JumpConfig,
    ValidationConfig,
)
from synfin.presets import gaussian_baseline, equity_calm, multi_asset
from synfin.types import InnovationType, VolatilityType, CheckResult
from synfin.validation.level1_marginal import (
    ValidationResult,
    test_fat_tails as _test_fat_tails,
    test_vol_clustering as _test_vol_clustering,
    test_acf_decay as _test_acf_decay,
)
from synfin.validation.level2_joint import (
    test_eigenvalue_spectrum as _test_eigenvalue_spectrum,
    test_pairwise_correlation_distribution as _test_pairwise_corr,
    test_tail_dependence as _test_tail_dependence,
)
from synfin.validation.level3_dynamics import (
    test_drawdown_realism as _test_drawdown_realism,
    test_vol_of_vol as _test_vol_of_vol,
)
from synfin.validation.report import ValidationPipeline, ValidationReport
from synfin.core.portfolio_engine import PortfolioEngine


# ---------------------------------------------------------------------------
# Fixtures — larger sizes for reliable statistical tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def equity_calm_result():
    """Pre-simulate equity_calm once for the module."""
    cfg = equity_calm(n_steps=504, n_paths=50, seed=42)
    engine = UnivariateEngine(cfg)
    return engine.simulate()


@pytest.fixture(scope="module")
def gaussian_result():
    """Pre-simulate gaussian_baseline once for the module."""
    cfg = gaussian_baseline(n_steps=504, n_paths=50, seed=42)
    engine = UnivariateEngine(cfg)
    return engine.simulate()


# ===========================================================================
# Level 1 tests
# ===========================================================================
class TestLevel1:
    """Test Level-1 marginal realism validators."""

    def test_fat_tails_pass(self, equity_calm_result):
        """equity_calm with skewed-t and GARCH should pass or warn on fat tails."""
        vr = _test_fat_tails(equity_calm_result)
        assert isinstance(vr, ValidationResult)
        assert vr.result in (CheckResult.PASS, CheckResult.WARN), (
            f"equity_calm should exhibit fat tails, got {vr.result.name} "
            f"with kurtosis={vr.statistic:.4f}"
        )

    def test_vol_clustering_pass(self, equity_calm_result):
        """equity_calm with GARCH should exhibit volatility clustering."""
        vr = _test_vol_clustering(equity_calm_result)
        assert vr.result in (CheckResult.PASS, CheckResult.WARN), (
            f"equity_calm should show vol clustering, got {vr.result.name}"
        )

    def test_acf_decay_pass(self, equity_calm_result):
        """ACF of raw returns should be near zero (efficient markets)."""
        vr = _test_acf_decay(equity_calm_result)
        assert vr.result in (CheckResult.PASS, CheckResult.WARN), (
            f"equity_calm ACF(1) should be near zero, got {vr.result.name} "
            f"with |ACF|={vr.statistic:.6f}"
        )

    def test_gaussian_fails_fat_tails(self, gaussian_result):
        """Gaussian baseline (no GARCH, no skew-t) should fail fat tails."""
        vr = _test_fat_tails(gaussian_result)
        assert vr.result == CheckResult.FAIL, (
            f"Gaussian baseline should fail fat tails, got {vr.result.name} "
            f"with kurtosis={vr.statistic:.4f}"
        )


# ===========================================================================
# Level 3 tests
# ===========================================================================
class TestLevel3:
    """Test Level-3 dynamic realism validators."""

    def test_drawdown_realism(self, equity_calm_result):
        vr = _test_drawdown_realism(equity_calm_result)
        assert isinstance(vr, ValidationResult)
        # Drawdown statistic should be negative
        assert vr.statistic < 0, "Max drawdown should be negative"

    def test_vol_of_vol(self, equity_calm_result):
        """GARCH model should produce time-varying realised volatility."""
        vr = _test_vol_of_vol(equity_calm_result)
        assert vr.statistic > 0, "Vol-of-vol should be positive"
        assert vr.result in (CheckResult.PASS, CheckResult.WARN), (
            f"equity_calm should have vol-of-vol, got {vr.result.name}"
        )


# ===========================================================================
# ValidationPipeline tests
# ===========================================================================
class TestValidationPipeline:
    """Test the pipeline orchestrator and report."""

    def test_pipeline_runs(self, equity_calm_result):
        vcfg = ValidationConfig(
            level1_enabled=True,
            level2_enabled=False,
            level3_enabled=True,
            level4_enabled=False,
            level5_enabled=False,
        )
        pipeline = ValidationPipeline(vcfg)
        report = pipeline.validate_univariate(equity_calm_result)
        assert isinstance(report, ValidationReport)
        assert len(report.level1_results) > 0
        assert len(report.level3_results) > 0

    def test_report_summary(self, equity_calm_result):
        vcfg = ValidationConfig(
            level1_enabled=True,
            level2_enabled=False,
            level3_enabled=False,
            level4_enabled=False,
            level5_enabled=False,
        )
        pipeline = ValidationPipeline(vcfg)
        report = pipeline.validate_univariate(equity_calm_result)
        summary = report.summary()
        assert isinstance(summary, str)
        assert "VALIDATION REPORT" in summary
        assert "TOTAL:" in summary

    def test_report_to_dataframe(self, equity_calm_result):
        vcfg = ValidationConfig(
            level1_enabled=True,
            level2_enabled=False,
            level3_enabled=True,
            level4_enabled=False,
            level5_enabled=False,
        )
        pipeline = ValidationPipeline(vcfg)
        report = pipeline.validate_univariate(equity_calm_result)
        df = report.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert "name" in df.columns
        assert "result" in df.columns
        assert "statistic" in df.columns
        assert len(df) == len(report.all_results)


# ===========================================================================
# Level 2 tests
# ===========================================================================
@pytest.fixture(scope="module")
def portfolio_result():
    """Pre-simulate a multi-asset portfolio for Level 2 tests."""
    cfg = multi_asset(n_assets=4, n_steps=504, n_paths=30, seed=42)
    engine = PortfolioEngine(cfg)
    return engine.simulate()


class TestLevel2:
    """Test Level-2 joint / multivariate validators."""

    def test_eigenvalue_spectrum(self, portfolio_result):
        vr = _test_eigenvalue_spectrum(portfolio_result)
        assert isinstance(vr, ValidationResult)
        assert vr.result in (CheckResult.PASS, CheckResult.WARN)

    def test_pairwise_correlation(self, portfolio_result):
        vr = _test_pairwise_corr(portfolio_result)
        assert isinstance(vr, ValidationResult)
        assert vr.result == CheckResult.PASS

    def test_tail_dependence(self, portfolio_result):
        vr = _test_tail_dependence(portfolio_result)
        assert isinstance(vr, ValidationResult)
        # Student-t copula should produce positive tail dependence
        assert vr.statistic > 0

    def test_portfolio_validation_e2e(self, portfolio_result):
        """Full portfolio pipeline including Level 2, validating all assets."""
        vcfg = ValidationConfig(
            level1_enabled=True,
            level2_enabled=True,
            level3_enabled=True,
            level4_enabled=False,
            level5_enabled=False,
        )
        pipeline = ValidationPipeline(vcfg)
        report = pipeline.validate_portfolio(portfolio_result)
        n_assets = len(portfolio_result.asset_results)
        assert len(report.level2_results) == 3  # joint tests: once
        assert len(report.level1_results) == 7 * n_assets  # per-asset
        assert len(report.level3_results) == 4 * n_assets  # per-asset
        assert report.pass_rate > 0.0
