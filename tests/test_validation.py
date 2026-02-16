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
from synfin.presets import gaussian_baseline, equity_calm
from synfin.types import InnovationType, VolatilityType, TestResult
from synfin.validation.level1_marginal import (
    ValidationResult,
    test_fat_tails as _test_fat_tails,
    test_vol_clustering as _test_vol_clustering,
    test_acf_decay as _test_acf_decay,
)
from synfin.validation.level3_dynamics import (
    test_drawdown_realism as _test_drawdown_realism,
    test_vol_of_vol as _test_vol_of_vol,
)
from synfin.validation.report import ValidationPipeline, ValidationReport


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
        assert vr.result in (TestResult.PASS, TestResult.WARN), (
            f"equity_calm should exhibit fat tails, got {vr.result.name} "
            f"with kurtosis={vr.statistic:.4f}"
        )

    def test_vol_clustering_pass(self, equity_calm_result):
        """equity_calm with GARCH should exhibit volatility clustering."""
        vr = _test_vol_clustering(equity_calm_result)
        assert vr.result in (TestResult.PASS, TestResult.WARN), (
            f"equity_calm should show vol clustering, got {vr.result.name}"
        )

    def test_acf_decay_pass(self, equity_calm_result):
        """ACF of raw returns should be near zero (efficient markets)."""
        vr = _test_acf_decay(equity_calm_result)
        assert vr.result in (TestResult.PASS, TestResult.WARN), (
            f"equity_calm ACF(1) should be near zero, got {vr.result.name} "
            f"with |ACF|={vr.statistic:.6f}"
        )

    def test_gaussian_fails_fat_tails(self, gaussian_result):
        """Gaussian baseline (no GARCH, no skew-t) should fail fat tails."""
        vr = _test_fat_tails(gaussian_result)
        assert vr.result == TestResult.FAIL, (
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
        assert vr.result in (TestResult.PASS, TestResult.WARN), (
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
