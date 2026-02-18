"""Configuration dataclasses for every toggleable feature.

All configs are frozen (immutable after creation). When ``enabled=False``,
the engine bypasses the component entirely.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from synfin.types import CopulaType, InnovationType, JumpType, VolatilityType


# ── Innovation distribution ──────────────────────────────────────────────
@dataclass(frozen=True)
class InnovationConfig:
    """Configuration for the innovation (noise) distribution.

    When ``enabled=True`` and ``distribution=SKEWED_T``:
        eps_t ~ Skewed-t(nu, lam)
    When ``enabled=False`` or ``distribution=GAUSSIAN``:
        eps_t ~ N(0, 1)
    """

    enabled: bool = True
    distribution: InnovationType = InnovationType.SKEWED_T
    nu: float = 5.0        # degrees of freedom (>2 for finite variance)
    lam: float = -0.1      # Hansen skewness parameter (0 = symmetric)

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        if self.distribution == InnovationType.SKEWED_T:
            if self.nu <= 2.0:
                raise ValueError(
                    f"Skewed-t requires nu > 2 for finite variance, got {self.nu}."
                )
            if not (-1.0 < self.lam < 1.0):
                raise ValueError(
                    f"Hansen skewness parameter lam must be in (-1, 1), got {self.lam}."
                )


# ── Volatility (GJR-GARCH) ──────────────────────────────────────────────
@dataclass(frozen=True)
class VolatilityConfig:
    """Configuration for conditional volatility.

    When ``enabled=True``:
        sigma^2_t = omega + (alpha + gamma*I[eps<0])*eps^2_{t-1}
                    + beta*sigma^2_{t-1}
    When ``enabled=False``:
        sigma_t = sigma_constant  (flat vol)
    """

    enabled: bool = True
    model: VolatilityType = VolatilityType.GJR_GARCH
    omega: float = 1e-6
    alpha: float = 0.05
    beta: float = 0.90
    gamma: float = 0.04       # leverage (asymmetry) coefficient
    sigma_constant: float = 0.01

    @property
    def persistence(self) -> float:
        """GARCH persistence: alpha + beta + gamma/2."""
        return self.alpha + self.beta + self.gamma / 2.0

    def validate(self) -> None:
        """Raise if GARCH parameters are non-stationary or invalid."""
        if not self.enabled or self.model != VolatilityType.GJR_GARCH:
            return
        if self.omega <= 0:
            raise ValueError(
                f"omega must be positive for GARCH variance dynamics, got {self.omega}."
            )
        p = self.persistence
        if p >= 1.0:
            raise ValueError(
                f"GJR-GARCH persistence {p:.4f} >= 1.0 — non-stationary configuration "
                f"(alpha={self.alpha}, beta={self.beta}, gamma={self.gamma})."
            )

    @property
    def unconditional_variance(self) -> float:
        """Long-run variance omega / (1 - persistence)."""
        p = self.persistence
        if p >= 1.0:
            return float("inf")
        return self.omega / (1.0 - p)


# ── Conditional mean (AR(p)) ────────────────────────────────────────────
@dataclass(frozen=True)
class MeanConfig:
    """Configuration for the conditional mean model.

    When ``enabled=True``:
        mu_t = c + sum(phi_i * r_{t-i})
    When ``enabled=False``:
        mu_t = c  (constant)
    """

    enabled: bool = False
    c: float = 0.0
    phi: tuple[float, ...] = ()

    @property
    def p(self) -> int:
        """AR order."""
        return len(self.phi)


# ── Regime switching ─────────────────────────────────────────────────────
@dataclass(frozen=True)
class RegimeConfig:
    """Configuration for Markov regime switching.

    When ``enabled=True``:
        S_t ~ Markov chain with n_regimes states.
        Each regime has its own volatility, mean, and innovation configs.
    When ``enabled=False``:
        K = 1 (single regime).
    """

    enabled: bool = False
    n_regimes: int = 2
    transition_matrix: Optional[np.ndarray] = field(
        default=None, repr=False, hash=False, compare=False
    )
    regime_volatility: tuple[VolatilityConfig, ...] = ()
    regime_mean: tuple[MeanConfig, ...] = ()
    regime_innovation: tuple[InnovationConfig, ...] = ()
    initial_probabilities: Optional[np.ndarray] = field(
        default=None, repr=False, hash=False, compare=False
    )
    # Gradual transition parameters (0 = instant switch, default)
    transition_window_min: int = 0
    transition_window_max: int = 0
    transition_instant_prob: float = 0.1  # prob of instant switch (exogenous shock)

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        if self.n_regimes < 2:
            raise ValueError(
                f"Regime switching requires n_regimes >= 2, got {self.n_regimes}."
            )
        if self.transition_matrix is not None:
            P = np.asarray(self.transition_matrix)
            if P.shape != (self.n_regimes, self.n_regimes):
                raise ValueError(
                    f"Transition matrix shape {P.shape} does not match "
                    f"n_regimes={self.n_regimes} (expected ({self.n_regimes}, {self.n_regimes}))."
                )
            if np.any(P < 0):
                raise ValueError("Transition matrix must have non-negative entries.")
            row_sums = P.sum(axis=1)
            if not np.allclose(row_sums, 1.0, atol=1e-6):
                raise ValueError(
                    f"Transition matrix rows must sum to 1.0, got row sums: {row_sums}."
                )
        if self.transition_window_min < 0 or self.transition_window_max < 0:
            raise ValueError("Transition window parameters must be non-negative.")
        if self.transition_window_min > self.transition_window_max and self.transition_window_max > 0:
            raise ValueError(
                f"transition_window_min ({self.transition_window_min}) > "
                f"transition_window_max ({self.transition_window_max})."
            )


# ── Jump component ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class JumpConfig:
    """Configuration for the jump component.

    When ``enabled=True``:
        J_t = sum_{i=1}^{N_t} Y_i,  N_t ~ Poisson(lambda_j),
        Y_i ~ N(mu_j, sigma_j)
    When ``enabled=False``:
        J_t = 0
    """

    enabled: bool = False
    jump_type: JumpType = JumpType.POISSON_GAUSSIAN
    lambda_j: float = 0.05   # jump intensity (expected jumps per period)
    mu_j: float = -0.02      # mean jump size (negative = crash bias)
    sigma_j: float = 0.03    # jump size std dev

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        if self.lambda_j < 0:
            raise ValueError(f"Jump intensity lambda_j must be >= 0, got {self.lambda_j}.")
        if self.sigma_j <= 0:
            raise ValueError(f"Jump size std dev sigma_j must be > 0, got {self.sigma_j}.")


# ── Copula (multivariate) ───────────────────────────────────────────────
@dataclass(frozen=True)
class CopulaConfig:
    """Configuration for the copula dependence structure."""

    enabled: bool = True
    copula_type: CopulaType = CopulaType.STUDENT_T
    dof: float = 8.0          # degrees of freedom for Student-t copula
    theta: float = 2.0        # Clayton copula parameter

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        if self.copula_type == CopulaType.STUDENT_T and self.dof <= 2.0:
            raise ValueError(
                f"Student-t copula requires dof > 2, got {self.dof}."
            )
        if self.copula_type == CopulaType.CLAYTON and self.theta <= 0:
            raise ValueError(
                f"Clayton copula requires theta > 0, got {self.theta}."
            )


# ── Correlation shock ────────────────────────────────────────────────────
@dataclass(frozen=True)
class CorrelationShockConfig:
    """Configuration for eigenvalue-based correlation shock.

    ``shock_magnitude``: s in lambda'_i = lambda_i * (1 + s).
    ``target_eigenvalues``: which eigenvalues to shock — "signal", "all",
        or an explicit tuple of indices.
    """

    enabled: bool = False
    shock_magnitude: float = 0.5
    target_eigenvalues: str = "signal"
    mp_significance: float = 0.05


# ── Common jumps (multivariate) ─────────────────────────────────────────
@dataclass(frozen=True)
class CommonJumpConfig:
    """Configuration for the systemic + idiosyncratic jump split.

    J_it = beta_i * J_common_t + J_idio_it
    """

    enabled: bool = False
    common_jump: JumpConfig = field(default_factory=JumpConfig)
    idio_jump: JumpConfig = field(default_factory=JumpConfig)


# ── Factor model ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class FactorModelConfig:
    """Configuration for the factor model layer.

    r_it = beta_i' * F_t + epsilon_it
    Used for large-N portfolio simulation.
    """

    enabled: bool = False
    n_factors: int = 3


# ── Top-level configs ────────────────────────────────────────────────────
@dataclass(frozen=True)
class UnivariateConfig:
    """Complete configuration for a single asset's return process."""

    innovation: InnovationConfig = field(default_factory=InnovationConfig)
    volatility: VolatilityConfig = field(default_factory=VolatilityConfig)
    mean: MeanConfig = field(default_factory=MeanConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    jump: JumpConfig = field(default_factory=JumpConfig)

    n_steps: int = 252 * 10       # 10 years of daily data
    n_paths: int = 1000           # Monte Carlo paths
    seed: Optional[int] = None
    dt: float = 1.0 / 252        # time step in years

    def with_overrides(self, **kwargs: object) -> UnivariateConfig:
        """Create a new config with selected fields overridden.

        Accepts top-level fields directly.  For nested frozen configs
        (e.g. ``volatility``, ``innovation``), pass a **dict** of the
        sub-fields to update — the existing sub-config is merged with
        the dict to produce a new one.

        Examples
        --------
        >>> cfg.with_overrides(n_paths=500)
        >>> cfg.with_overrides(volatility={"alpha": 0.08, "beta": 0.88})
        >>> cfg.with_overrides(
        ...     n_steps=5040,
        ...     innovation={"nu": 4.0, "lam": -0.15},
        ... )
        """
        updates: dict = {}
        for key, value in kwargs.items():
            if isinstance(value, dict):
                current = getattr(self, key)
                updates[key] = replace(current, **value)
            else:
                updates[key] = value
        return replace(self, **updates)


@dataclass(frozen=True)
class PortfolioConfig:
    """Complete configuration for multi-asset simulation."""

    asset_names: tuple[str, ...] = ()
    asset_configs: tuple[UnivariateConfig, ...] = ()
    correlation_matrix: Optional[np.ndarray] = field(
        default=None, repr=False, hash=False, compare=False
    )

    copula: CopulaConfig = field(default_factory=CopulaConfig)
    correlation_shock: CorrelationShockConfig = field(
        default_factory=CorrelationShockConfig
    )
    common_jump: CommonJumpConfig = field(default_factory=CommonJumpConfig)
    common_jump_betas: Optional[np.ndarray] = field(
        default=None, repr=False, hash=False, compare=False
    )
    factor_model: FactorModelConfig = field(default_factory=FactorModelConfig)
    factor_loadings: Optional[np.ndarray] = field(
        default=None, repr=False, hash=False, compare=False
    )
    regime_factor_loadings: Optional[tuple[np.ndarray, ...]] = field(
        default=None, repr=False, hash=False, compare=False
    )

    n_steps: int = 252 * 10
    n_paths: int = 1000
    seed: Optional[int] = None
    dt: float = 1.0 / 252

    def with_overrides(self, **kwargs: object) -> PortfolioConfig:
        """Create a new config with selected fields overridden.

        Same semantics as :meth:`UnivariateConfig.with_overrides` —
        pass a **dict** to merge into a nested frozen sub-config.
        """
        updates: dict = {}
        for key, value in kwargs.items():
            if isinstance(value, dict):
                current = getattr(self, key)
                updates[key] = replace(current, **value)
            else:
                updates[key] = value
        return replace(self, **updates)


# ── Validation config ────────────────────────────────────────────────────
@dataclass(frozen=True)
class ValidationConfig:
    """Configuration for which validation levels to run."""

    level1_enabled: bool = True
    level2_enabled: bool = True
    level3_enabled: bool = True
    level4_enabled: bool = False    # expensive: multi-epoch
    level5_enabled: bool = False    # expensive: strategy tests

    significance_level: float = 0.05
    n_bootstrap: int = 1000
    n_calibration_epochs: int = 10
    n_strategy_trials: int = 100

    # Level 1 – Marginal realism
    acf_max_lag: int = 10
    aggregation_horizons: tuple[int, ...] = (1, 5, 21, 63)

    # Level 2 – Joint realism
    corr_range_low: float = 0.05
    corr_range_high: float = 0.80
    tail_quantile: float = 0.05

    # Level 3 – Dynamic realism
    vol_of_vol_window: int = 21
    drawdown_range: tuple[float, float] | None = None  # None = auto-scale with n_steps

    # Level 5 – Discriminative power
    momentum_lookback: int = 21
    ma_fast: int = 5
    ma_slow: int = 21
