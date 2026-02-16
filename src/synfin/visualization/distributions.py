"""Distribution diagnostics: QQ plots, histograms, tail analysis, ACF."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from synfin.core.result import UnivariateResult
from synfin._numerics import acf_numba


class DistributionPlotter:
    """Distribution diagnostic plots."""

    @staticmethod
    def qq_plot(
        result: UnivariateResult, path_idx: int = 0
    ) -> go.Figure:
        """QQ plot of returns against a normal distribution."""
        r = np.sort(result.returns[:, path_idx])
        n = len(r)
        theoretical = stats.norm.ppf(
            (np.arange(1, n + 1) - 0.5) / n
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=theoretical, y=r, mode="markers",
            marker=dict(size=3, color="cornflowerblue"),
            name="Sample vs Normal",
        ))
        # 45-degree reference line
        lo = min(theoretical.min(), r.min())
        hi = max(theoretical.max(), r.max())
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[lo, hi], mode="lines",
            line=dict(color="red", dash="dash"), name="45° line",
        ))

        fig.update_layout(
            title="QQ Plot (vs Normal)",
            xaxis_title="Theoretical Quantiles",
            yaxis_title="Sample Quantiles",
            template="plotly_dark", height=500,
        )
        return fig

    @staticmethod
    def return_histogram(
        result: UnivariateResult,
        path_idx: int = 0,
        overlay_normal: bool = True,
    ) -> go.Figure:
        """Histogram of returns with optional normal overlay."""
        r = result.returns[:, path_idx]

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=r, nbinsx=100, histnorm="probability density",
            marker_color="rgba(100,149,237,0.6)",
            name="Returns",
        ))

        if overlay_normal:
            x_range = np.linspace(r.min(), r.max(), 300)
            pdf = stats.norm.pdf(x_range, loc=r.mean(), scale=r.std())
            fig.add_trace(go.Scatter(
                x=x_range, y=pdf, mode="lines",
                line=dict(color="red", width=2),
                name=f"Normal(μ={r.mean():.4f}, σ={r.std():.4f})",
            ))

        fig.update_layout(
            title="Return Distribution",
            xaxis_title="Return", yaxis_title="Density",
            template="plotly_dark", height=450,
        )
        return fig

    @staticmethod
    def tail_plot(result: UnivariateResult, path_idx: int = 0) -> go.Figure:
        """Log-log tail plot (complementary CDF) with Hill estimator fit."""
        r = np.abs(result.returns[:, path_idx])
        r_sorted = np.sort(r)[::-1]
        n = len(r_sorted)
        x = r_sorted
        y = np.arange(1, n + 1) / n  # empirical CCDF

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=np.log10(x), y=np.log10(y), mode="markers",
            marker=dict(size=2, color="cornflowerblue"),
            name="Empirical tail",
        ))

        # Hill estimator fit line
        from synfin._numerics import hill_estimator
        k = max(int(0.05 * n), 10)
        alpha = hill_estimator(r_sorted, k)
        x_fit = np.log10(r_sorted[:k])
        y_fit = np.log10(k / n) - alpha * (x_fit - np.log10(r_sorted[k]))
        fig.add_trace(go.Scatter(
            x=x_fit, y=y_fit, mode="lines",
            line=dict(color="red", width=2),
            name=f"Hill α={alpha:.2f}",
        ))

        fig.update_layout(
            title="Tail Plot (log-log CCDF)",
            xaxis_title="log₁₀(|r|)", yaxis_title="log₁₀(P(|R|>r))",
            template="plotly_dark", height=450,
        )
        return fig

    @staticmethod
    def acf_plot(
        result: UnivariateResult,
        path_idx: int = 0,
        max_lag: int = 50,
    ) -> go.Figure:
        """ACF of returns, |returns|, and returns²."""
        r = result.returns[:, path_idx]
        acf_r = acf_numba(r, max_lag)
        acf_abs = acf_numba(np.abs(r), max_lag)
        acf_sq = acf_numba(r ** 2, max_lag)
        lags = np.arange(max_lag + 1)

        # Bartlett confidence band
        n = len(r)
        ci = 1.96 / np.sqrt(n)

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            subplot_titles=("ACF of r_t", "ACF of |r_t|", "ACF of r_t²"),
            vertical_spacing=0.08,
        )

        for i, (acf_vals, name, color) in enumerate([
            (acf_r, "r", "cornflowerblue"),
            (acf_abs, "|r|", "orange"),
            (acf_sq, "r²", "green"),
        ], start=1):
            fig.add_trace(go.Bar(
                x=lags[1:], y=acf_vals[1:],
                marker_color=color, name=name, showlegend=True,
            ), row=i, col=1)
            fig.add_hline(y=ci, line_dash="dash", line_color="red",
                          row=i, col=1)
            fig.add_hline(y=-ci, line_dash="dash", line_color="red",
                          row=i, col=1)

        fig.update_layout(
            template="plotly_dark", height=700,
            title="Autocorrelation Functions",
        )
        return fig
