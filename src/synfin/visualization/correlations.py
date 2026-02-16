"""Correlation and eigenvalue visualizations for portfolio results."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from synfin.core.result import PortfolioResult


class CorrelationPlotter:
    """Correlation analysis plots."""

    @staticmethod
    def correlation_heatmap(result: PortfolioResult) -> go.Figure:
        """Interactive correlation heatmap."""
        R = result.correlation_matrix
        names = list(result.config.asset_names) or [
            f"Asset {i}" for i in range(result.n_assets)
        ]

        fig = go.Figure(data=go.Heatmap(
            z=R, x=names, y=names,
            colorscale="RdBu_r", zmid=0,
            text=np.round(R, 2).astype(str),
            texttemplate="%{text}",
            colorbar=dict(title="ρ"),
        ))
        fig.update_layout(
            title="Correlation Matrix",
            template="plotly_dark", height=500,
        )
        return fig

    @staticmethod
    def eigenvalue_spectrum(
        result: PortfolioResult,
        T_obs: int | None = None,
        path_idx: int = 0,
    ) -> go.Figure:
        """Eigenvalue histogram with Marchenko-Pastur overlay."""
        eigs = result.eigenvalue_spectrum(path_idx)
        N = result.n_assets
        T = T_obs if T_obs is not None else result.n_steps

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=np.arange(1, N + 1), y=eigs,
            marker_color="cornflowerblue", name="Eigenvalues",
        ))

        # MP bounds
        if T > 0:
            q = N / T
            lam_plus = (1 + np.sqrt(q)) ** 2
            lam_minus = max((1 - np.sqrt(q)) ** 2, 0)
            fig.add_hline(
                y=lam_plus, line_dash="dash", line_color="red",
                annotation_text=f"MP upper = {lam_plus:.2f}",
            )
            fig.add_hline(
                y=lam_minus, line_dash="dash", line_color="orange",
                annotation_text=f"MP lower = {lam_minus:.2f}",
            )

        fig.update_layout(
            title="Eigenvalue Spectrum vs Marchenko-Pastur",
            xaxis_title="Eigenvalue index", yaxis_title="λ",
            template="plotly_dark", height=450,
        )
        return fig

    @staticmethod
    def rolling_correlation(
        result: PortfolioResult,
        asset_i: int = 0,
        asset_j: int = 1,
        window: int = 63,
        path_idx: int = 0,
    ) -> go.Figure:
        """Rolling pairwise correlation between two assets."""
        r_i = result.returns_panel[asset_i, :, path_idx]
        r_j = result.returns_panel[asset_j, :, path_idx]
        T = len(r_i)

        rolling_corr = np.full(T, np.nan)
        for t in range(window - 1, T):
            block_i = r_i[t - window + 1: t + 1]
            block_j = r_j[t - window + 1: t + 1]
            rolling_corr[t] = np.corrcoef(block_i, block_j)[0, 1]

        names = list(result.config.asset_names) or [
            f"Asset {i}" for i in range(result.n_assets)
        ]
        name_i = names[asset_i] if asset_i < len(names) else f"Asset {asset_i}"
        name_j = names[asset_j] if asset_j < len(names) else f"Asset {asset_j}"

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=np.arange(T), y=rolling_corr, mode="lines",
            line=dict(color="orange", width=1.5),
            name=f"ρ({name_i}, {name_j})",
        ))

        # Input correlation reference
        if result.correlation_matrix is not None:
            target = result.correlation_matrix[asset_i, asset_j]
            fig.add_hline(
                y=target, line_dash="dash", line_color="red",
                annotation_text=f"Input ρ = {target:.2f}",
            )

        fig.update_layout(
            title=f"Rolling {window}-Day Correlation: {name_i} vs {name_j}",
            xaxis_title="Day", yaxis_title="Correlation",
            template="plotly_dark", height=400,
        )
        return fig
