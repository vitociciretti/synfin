"""Simulation result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from synfin.types import Float1D, Float2D, Float3D
from synfin.config import UnivariateConfig, PortfolioConfig


@dataclass
class UnivariateResult:
    """Container for single-asset simulation output.

    All arrays have shape ``(n_steps, n_paths)`` unless noted.
    """

    config: UnivariateConfig
    returns: Float2D
    prices: Float2D
    conditional_vol: Float2D
    conditional_mean: Float2D
    innovations: Float2D
    jumps: Float2D
    regime_states: Optional[np.ndarray] = None  # int, (n_steps, n_paths)

    @property
    def n_steps(self) -> int:
        return self.returns.shape[0]

    @property
    def n_paths(self) -> int:
        return self.returns.shape[1]

    # ── Derived quantities ────────────────────────────────────────────
    def drawdowns(self) -> Float2D:
        """Peak-to-trough drawdown series."""
        cum = np.cumsum(self.returns, axis=0)
        running_max = np.maximum.accumulate(cum, axis=0)
        return cum - running_max

    def realized_vol(self, window: int = 21) -> Float2D:
        """Rolling realised volatility (annualised)."""
        n, m = self.returns.shape
        if n < window:
            return np.full_like(self.returns, np.nan)
        out = np.full((n, m), np.nan, dtype=np.float64)
        for t in range(window - 1, n):
            block = self.returns[t - window + 1: t + 1, :]
            out[t, :] = np.std(block, axis=0, ddof=1) * np.sqrt(252)
        return out

    def max_drawdown(self) -> Float1D:
        """Maximum drawdown per path."""
        dd = self.drawdowns()
        return np.min(dd, axis=0)

    def sharpe_ratio(self, risk_free: float = 0.0) -> Float1D:
        """Annualised Sharpe ratio per path."""
        excess = self.returns - risk_free / 252
        return np.mean(excess, axis=0) / np.std(excess, axis=0, ddof=1) * np.sqrt(252)

    def to_dataframe(self, path_idx: int = 0) -> pd.DataFrame:
        """Export a single path to ``DataFrame``."""
        return pd.DataFrame({
            "return": self.returns[:, path_idx],
            "price": self.prices[:, path_idx],
            "vol": self.conditional_vol[:, path_idx],
            "mean": self.conditional_mean[:, path_idx],
            "innovation": self.innovations[:, path_idx],
            "jump": self.jumps[:, path_idx],
            **(
                {"regime": self.regime_states[:, path_idx]}
                if self.regime_states is not None
                else {}
            ),
        })


@dataclass
class PortfolioResult:
    """Container for multi-asset simulation output."""

    config: PortfolioConfig
    asset_results: tuple[UnivariateResult, ...]
    returns_panel: Float3D              # (N, T, n_paths)
    correlation_matrix: np.ndarray      # (N, N) input (possibly shocked)
    regime_states: Optional[np.ndarray] = None  # shared regime

    @property
    def n_assets(self) -> int:
        return self.returns_panel.shape[0]

    @property
    def n_steps(self) -> int:
        return self.returns_panel.shape[1]

    @property
    def n_paths(self) -> int:
        return self.returns_panel.shape[2]

    def realized_correlation(
        self, window: int = 63, path_idx: int = 0
    ) -> np.ndarray:
        """Rolling realized correlation for a single path.

        Returns shape ``(T - window + 1, N, N)``.
        """
        panel = self.returns_panel[:, :, path_idx]  # (N, T)
        N, T = panel.shape
        out = np.full((T - window + 1, N, N), np.nan)
        for t in range(window - 1, T):
            block = panel[:, t - window + 1: t + 1]  # (N, window)
            out[t - window + 1] = np.corrcoef(block)
        return out

    def eigenvalue_spectrum(self, path_idx: int = 0) -> Float1D:
        """Eigenvalues of the sample correlation matrix (one path)."""
        panel = self.returns_panel[:, :, path_idx]  # (N, T)
        R = np.corrcoef(panel)
        return np.sort(np.linalg.eigvalsh(R))[::-1]
