"""Validation-specific plots: scorecard, Taylor effect, aggregational Gaussianity."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from synfin.core.result import UnivariateResult
from synfin._numerics import acf_numba


class ValidationPlotter:
    """Plots tied to validation test results."""

    @staticmethod
    def scorecard(report) -> go.Figure:
        """Visual scorecard: green/yellow/red per test."""
        from synfin.types import CheckResult

        all_results = (
            report.level1_results + report.level2_results
            + report.level3_results + report.level4_results
            + report.level5_results
        )
        if not all_results:
            fig = go.Figure()
            fig.update_layout(title="No validation results")
            return fig

        names = [r.name for r in all_results]
        colors = []
        for r in all_results:
            if r.result == CheckResult.PASS:
                colors.append("green")
            elif r.result == CheckResult.WARN:
                colors.append("orange")
            elif r.result == CheckResult.FAIL:
                colors.append("red")
            else:
                colors.append("gray")

        fig = go.Figure(data=go.Bar(
            x=names, y=[1] * len(names),
            marker_color=colors,
            text=[r.result.name for r in all_results],
            textposition="inside",
        ))
        fig.update_layout(
            title="Validation Scorecard",
            yaxis_visible=False,
            template="plotly_dark", height=300,
        )
        return fig

    @staticmethod
    def taylor_effect_plot(
        result: UnivariateResult, path_idx: int = 0
    ) -> go.Figure:
        """Plot ACF(|r|^d, lag=1) vs d for d in [0.25, 3.0]."""
        r = result.returns[:, path_idx]
        d_values = np.linspace(0.25, 3.0, 30)
        acf_at_lag1 = []

        for d in d_values:
            x = np.abs(r) ** d
            acf_vals = acf_numba(x, 1)
            acf_at_lag1.append(acf_vals[1])

        acf_at_lag1 = np.array(acf_at_lag1)
        peak_d = d_values[np.argmax(acf_at_lag1)]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=d_values, y=acf_at_lag1, mode="lines+markers",
            line=dict(color="orange", width=2),
            marker=dict(size=5), name="ACF(|r|^d, lag=1)",
        ))
        fig.add_vline(
            x=peak_d, line_dash="dash", line_color="red",
            annotation_text=f"Peak at d={peak_d:.2f}",
        )
        fig.add_vline(
            x=1.0, line_dash="dot", line_color="green",
            annotation_text="d=1 (Taylor)",
        )
        fig.add_vline(
            x=2.0, line_dash="dot", line_color="yellow",
            annotation_text="d=2 (variance)",
        )

        fig.update_layout(
            title="Taylor Effect: ACF(|r|^d, lag=1) vs d",
            xaxis_title="d", yaxis_title="ACF at lag 1",
            template="plotly_dark", height=400,
        )
        return fig

    @staticmethod
    def aggregational_gaussianity_plot(
        result: UnivariateResult, path_idx: int = 0
    ) -> go.Figure:
        """Plot excess kurtosis vs aggregation horizon."""
        from scipy.stats import kurtosis as _kurtosis

        r = result.returns[:, path_idx]
        horizons = [1, 5, 10, 21, 63, 126]
        kurt_values = []

        for h in horizons:
            n_blocks = len(r) // h
            if n_blocks < 10:
                break
            agg = r[: n_blocks * h].reshape(n_blocks, h).sum(axis=1)
            kurt_values.append(_kurtosis(agg, fisher=True))

        valid_horizons = horizons[: len(kurt_values)]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=valid_horizons, y=kurt_values,
            mode="lines+markers",
            line=dict(color="cornflowerblue", width=2),
            marker=dict(size=8), name="Excess kurtosis",
        ))
        fig.add_hline(
            y=0, line_dash="dash", line_color="red",
            annotation_text="Gaussian (κ=0)",
        )

        fig.update_layout(
            title="Aggregational Gaussianity",
            xaxis_title="Aggregation horizon (days)",
            yaxis_title="Excess kurtosis",
            xaxis_type="log",
            template="plotly_dark", height=400,
        )
        return fig

    @staticmethod
    def multifractal_scaling_plot(
        result: UnivariateResult, path_idx: int = 0
    ) -> go.Figure:
        """Plot scaling exponent tau(q) vs q."""
        r = result.returns[:, path_idx]
        q_values = np.linspace(0.5, 5.0, 20)
        horizons = [1, 2, 5, 10, 21]

        tau_values = []
        for q in q_values:
            log_moments = []
            log_horizons = []
            for h in horizons:
                n_blocks = len(r) // h
                if n_blocks < 10:
                    continue
                agg = r[: n_blocks * h].reshape(n_blocks, h).sum(axis=1)
                moment = np.mean(np.abs(agg) ** q)
                if moment > 0:
                    log_moments.append(np.log(moment))
                    log_horizons.append(np.log(h))
            if len(log_moments) >= 3:
                slope, _ = np.polyfit(log_horizons, log_moments, 1)
                tau_values.append(slope)
            else:
                tau_values.append(np.nan)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=q_values, y=tau_values, mode="lines+markers",
            line=dict(color="orange", width=2),
            marker=dict(size=5), name="τ(q)",
        ))
        # Linear reference (monofractal)
        valid = ~np.isnan(tau_values)
        if valid.any():
            h_est = np.array(tau_values)[valid][0] / q_values[valid][0]
            fig.add_trace(go.Scatter(
                x=q_values, y=h_est * q_values,
                mode="lines", line=dict(color="red", dash="dash"),
                name=f"Linear (H={h_est:.2f})",
            ))

        fig.update_layout(
            title="Multifractal Scaling: τ(q) vs q",
            xaxis_title="q", yaxis_title="τ(q)",
            template="plotly_dark", height=400,
        )
        return fig
