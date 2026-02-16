"""Time series visualizations: price paths, returns, drawdowns, regimes."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from synfin.core.result import UnivariateResult


class SeriesPlotter:
    """Interactive time-series plots using Plotly."""

    @staticmethod
    def price_paths(
        result: UnivariateResult,
        n_show: int = 50,
        title: str = "Simulated Price Paths",
    ) -> go.Figure:
        """Plot *n_show* price paths with quantile bands."""
        fig = go.Figure()
        T = result.n_steps
        x = np.arange(T)

        # Quantile bands
        q05 = np.percentile(result.prices, 5, axis=1)
        q25 = np.percentile(result.prices, 25, axis=1)
        q50 = np.median(result.prices, axis=1)
        q75 = np.percentile(result.prices, 75, axis=1)
        q95 = np.percentile(result.prices, 95, axis=1)

        fig.add_trace(go.Scatter(
            x=x, y=q95, mode="lines", line=dict(width=0),
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=x, y=q05, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(68,68,68,0.1)",
            name="5th–95th pctl",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=q75, mode="lines", line=dict(width=0),
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=x, y=q25, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(68,68,68,0.2)",
            name="25th–75th pctl",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=q50, mode="lines",
            line=dict(color="white", width=2), name="Median",
        ))

        # Individual paths
        show = min(n_show, result.n_paths)
        for i in range(show):
            fig.add_trace(go.Scatter(
                x=x, y=result.prices[:, i], mode="lines",
                line=dict(width=0.5, color="rgba(100,149,237,0.3)"),
                showlegend=False,
            ))

        fig.update_layout(
            title=title, xaxis_title="Day", yaxis_title="Price",
            template="plotly_dark", height=500,
        )
        return fig

    @staticmethod
    def returns_with_vol(
        result: UnivariateResult, path_idx: int = 0
    ) -> go.Figure:
        """Subplot: returns (top) and conditional vol (bottom)."""
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            subplot_titles=("Returns", "Conditional Volatility"),
            vertical_spacing=0.08,
        )
        x = np.arange(result.n_steps)
        r = result.returns[:, path_idx]
        v = result.conditional_vol[:, path_idx]

        colors = np.where(r >= 0, "rgba(0,200,83,0.6)", "rgba(255,82,82,0.6)")

        fig.add_trace(go.Bar(
            x=x, y=r, marker_color=colors.tolist(), name="Returns",
            showlegend=False,
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=x, y=v, mode="lines",
            line=dict(color="orange", width=1.5), name="Vol",
        ), row=2, col=1)

        fig.update_layout(
            template="plotly_dark", height=600,
            title="Returns & Conditional Volatility",
        )
        return fig

    @staticmethod
    def drawdown_plot(
        result: UnivariateResult, path_idx: int = 0
    ) -> go.Figure:
        """Drawdown chart with highlighted max-drawdown period."""
        dd = result.drawdowns()[:, path_idx]
        x = np.arange(result.n_steps)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=dd, mode="lines", fill="tozeroy",
            fillcolor="rgba(255,82,82,0.3)",
            line=dict(color="red", width=1), name="Drawdown",
        ))

        # Mark max drawdown
        max_dd_idx = int(np.argmin(dd))
        fig.add_annotation(
            x=max_dd_idx, y=dd[max_dd_idx],
            text=f"Max DD: {dd[max_dd_idx]:.4f}",
            showarrow=True, arrowhead=2,
            font=dict(color="white"),
        )

        fig.update_layout(
            title="Drawdown", xaxis_title="Day",
            yaxis_title="Drawdown (log-return)",
            template="plotly_dark", height=400,
        )
        return fig

    @staticmethod
    def regime_overlay(
        result: UnivariateResult, path_idx: int = 0
    ) -> go.Figure:
        """Returns with regime states as background colour bands."""
        if result.regime_states is None:
            return SeriesPlotter.returns_with_vol(result, path_idx)

        fig = go.Figure()
        x = np.arange(result.n_steps)
        r = result.returns[:, path_idx]
        states = result.regime_states[:, path_idx]

        regime_colors = [
            "rgba(0,100,200,0.15)",
            "rgba(200,50,50,0.15)",
            "rgba(50,200,50,0.15)",
            "rgba(200,200,50,0.15)",
        ]

        # Background regime bands
        unique_regimes = np.unique(states)
        for k in unique_regimes:
            mask = states == k
            changes = np.diff(mask.astype(int))
            starts = np.where(changes == 1)[0] + 1
            ends = np.where(changes == -1)[0] + 1
            if mask[0]:
                starts = np.concatenate([[0], starts])
            if mask[-1]:
                ends = np.concatenate([ends, [len(mask)]])
            color = regime_colors[int(k) % len(regime_colors)]
            for s, e in zip(starts, ends):
                fig.add_vrect(
                    x0=s, x1=e, fillcolor=color,
                    layer="below", line_width=0,
                )

        fig.add_trace(go.Scatter(
            x=x, y=r, mode="lines",
            line=dict(color="white", width=0.8), name="Returns",
        ))

        fig.update_layout(
            title="Returns with Regime Overlay",
            xaxis_title="Day", yaxis_title="Return",
            template="plotly_dark", height=500,
        )
        return fig
