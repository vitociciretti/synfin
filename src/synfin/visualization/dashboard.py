"""Multi-tab interactive HTML dashboard aggregating all visualization modules.

Generates a self-contained HTML file with tabbed navigation, dark theme styling,
and embedded Plotly figures.  Each figure is generated independently so a single
failure never breaks the entire dashboard.
"""

from __future__ import annotations

import html
import logging
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import plotly.io as pio

if TYPE_CHECKING:
    import plotly.graph_objects as go

from synfin.core.result import PortfolioResult, UnivariateResult
from synfin.visualization.correlations import CorrelationPlotter
from synfin.visualization.distributions import DistributionPlotter
from synfin.visualization.series import SeriesPlotter
from synfin.visualization.validation_plots import ValidationPlotter

logger = logging.getLogger(__name__)

# Try to import ValidationReport; it may not exist yet.
try:
    from synfin.validation.report import ValidationReport as _VR

    _HAS_VALIDATION_REPORT = True
except ImportError:  # pragma: no cover
    _VR = None
    _HAS_VALIDATION_REPORT = False


# ---------------------------------------------------------------------------
# HTML template fragments
# ---------------------------------------------------------------------------

_CSS = """\
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                 Helvetica, Arial, sans-serif;
    background: #111111;
    color: #e0e0e0;
}
.header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    padding: 18px 32px;
    border-bottom: 2px solid #0f3460;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.header h1 {
    font-size: 1.4rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}
.header .subtitle {
    font-size: 0.82rem;
    color: #8899aa;
}
.tab-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 2px;
    background: #1a1a2e;
    padding: 6px 24px 0 24px;
    border-bottom: 1px solid #2a2a4a;
}
.tab-btn {
    padding: 10px 22px;
    border: none;
    background: transparent;
    color: #8899aa;
    font-size: 0.88rem;
    font-weight: 500;
    cursor: pointer;
    border-bottom: 3px solid transparent;
    transition: color 0.2s, border-color 0.2s;
    white-space: nowrap;
}
.tab-btn:hover {
    color: #c0d0e0;
}
.tab-btn.active {
    color: #66bbff;
    border-bottom-color: #66bbff;
}
.tab-content {
    display: none;
    padding: 20px 28px 40px 28px;
}
.tab-content.active {
    display: block;
}
.figure-row {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 16px;
}
.figure-cell {
    flex: 1 1 48%;
    min-width: 420px;
}
.figure-cell.full {
    flex: 1 1 100%;
}
.error-card {
    background: #2a1a1a;
    border: 1px solid #5a2a2a;
    border-radius: 6px;
    padding: 18px 24px;
    margin-bottom: 16px;
    font-size: 0.85rem;
    color: #ff8888;
}
.error-card pre {
    margin-top: 8px;
    font-size: 0.78rem;
    color: #cc8888;
    white-space: pre-wrap;
    word-break: break-word;
}
"""

_JS = """\
function showTab(tabId) {
    document.querySelectorAll('.tab-content').forEach(function(el) {
        el.classList.remove('active');
    });
    document.querySelectorAll('.tab-btn').forEach(function(el) {
        el.classList.remove('active');
    });
    document.getElementById('tab-' + tabId).classList.add('active');
    document.querySelector('[data-tab="' + tabId + '"]').classList.add('active');
    // Trigger Plotly relayout for proper sizing in newly-visible containers
    var plots = document.getElementById('tab-' + tabId).querySelectorAll('.js-plotly-plot');
    plots.forEach(function(p) {
        Plotly.Plots.resize(p);
    });
}
document.addEventListener('DOMContentLoaded', function() {
    var first = document.querySelector('.tab-btn');
    if (first) first.click();
});
"""

_PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fig_to_html(fig: go.Figure) -> str:
    """Render a single Plotly figure to an embeddable HTML div."""
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=False,
        config={
            "responsive": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )


def _safe_figure(
    label: str,
    fn: Any,
    *args: Any,
    **kwargs: Any,
) -> str:
    """Call *fn* and return the HTML div, or an error card on failure."""
    try:
        fig = fn(*args, **kwargs)
        return _fig_to_html(fig)
    except Exception:
        tb = traceback.format_exc()
        logger.warning("Dashboard: failed to render '%s': %s", label, tb)
        escaped_label = html.escape(label)
        escaped_tb = html.escape(tb)
        return (
            f'<div class="error-card">'
            f"<strong>Could not render: {escaped_label}</strong>"
            f"<pre>{escaped_tb}</pre>"
            f"</div>"
        )


def _build_html(
    title: str,
    subtitle: str,
    tabs: list[tuple[str, str]],
) -> str:
    """Assemble the full HTML document.

    Parameters
    ----------
    title : str
        Dashboard title shown in the header.
    subtitle : str
        Secondary text in the header (e.g. config summary).
    tabs : list[tuple[str, str]]
        Each element is ``(tab_label, inner_html)``.  Empty tabs are skipped.
    """
    # Filter out empty/None tabs
    tabs = [(label, content) for label, content in tabs if content]

    tab_buttons = []
    tab_panels = []
    for idx, (label, content) in enumerate(tabs):
        tab_id = f"t{idx}"
        active_cls = " active" if idx == 0 else ""
        tab_buttons.append(
            f'<button class="tab-btn{active_cls}" data-tab="{tab_id}" '
            f'onclick="showTab(\'{tab_id}\')">{html.escape(label)}</button>'
        )
        tab_panels.append(
            f'<div id="tab-{tab_id}" class="tab-content{active_cls}">'
            f"{content}</div>"
        )

    buttons_html = "\n".join(tab_buttons)
    panels_html = "\n".join(tab_panels)
    escaped_title = html.escape(title)
    escaped_subtitle = html.escape(subtitle)

    return f"""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{escaped_title}</title>
<script src="{_PLOTLY_CDN}"></script>
<style>
{_CSS}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>{escaped_title}</h1>
    <div class="subtitle">{escaped_subtitle}</div>
  </div>
</div>
<div class="tab-bar">
{buttons_html}
</div>
{panels_html}
<script>
{_JS}
</script>
</body>
</html>
"""


def _row(*cells: str, full: bool = False) -> str:
    """Wrap one or more figure HTML snippets in a flex row."""
    cls = "figure-cell full" if full else "figure-cell"
    inner = "".join(f'<div class="{cls}">{c}</div>' for c in cells)
    return f'<div class="figure-row">{inner}</div>'


def _config_subtitle(config: Any) -> str:
    """Extract a short human-readable summary from a config object."""
    parts: list[str] = []
    try:
        if hasattr(config, "n_steps"):
            parts.append(f"{config.n_steps:,} steps")
        if hasattr(config, "n_paths"):
            parts.append(f"{config.n_paths:,} paths")
        if hasattr(config, "volatility") and hasattr(config.volatility, "model"):
            parts.append(str(config.volatility.model.name))
        if hasattr(config, "innovation") and hasattr(config.innovation, "distribution"):
            parts.append(str(config.innovation.distribution.name))
        if hasattr(config, "regime") and config.regime.enabled:
            parts.append(f"{config.regime.n_regimes} regimes")
        if hasattr(config, "jump") and config.jump.enabled:
            parts.append(str(config.jump.jump_type.name))
    except (AttributeError, TypeError):
        pass
    return " | ".join(parts) if parts else ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class Dashboard:
    """Multi-tab interactive HTML dashboard.

    All methods are static and produce self-contained ``.html`` files that
    can be opened in any modern browser.  Plotly.js is loaded from CDN so no
    local installation is needed to view the output.
    """

    @staticmethod
    def univariate_dashboard(
        result: UnivariateResult,
        report: Optional[Any] = None,
        output_path: str = "synfin_dashboard.html",
    ) -> str:
        """Generate a comprehensive single-asset dashboard.

        Tabs
        ----
        1. **Price & Returns** -- ``price_paths`` + ``returns_with_vol``
        2. **Distributions** -- ``qq_plot`` + ``return_histogram``
        3. **Tails & ACF** -- ``tail_plot`` + ``acf_plot``
        4. **Drawdowns** -- ``drawdown_plot``
        5. **Validation** -- ``scorecard`` + ``taylor_effect`` +
           ``aggregational_gaussianity`` + ``multifractal_scaling``
           *(only when* ``report`` *is provided)*
        6. **Regime** -- ``regime_overlay``
           *(only when regime states are present)*

        Parameters
        ----------
        result : UnivariateResult
            Simulation output to visualise.
        report : ValidationReport, optional
            If supplied, a Validation tab is added.
        output_path : str
            File path for the generated HTML dashboard.

        Returns
        -------
        str
            The absolute path to the written HTML file.
        """
        tabs: list[tuple[str, str]] = []

        # -- Tab 1: Price & Returns -----------------------------------------
        price_html = _safe_figure(
            "Price Paths", SeriesPlotter.price_paths, result,
        )
        returns_html = _safe_figure(
            "Returns & Volatility", SeriesPlotter.returns_with_vol, result,
        )
        tabs.append(("Price & Returns", _row(price_html, returns_html)))

        # -- Tab 2: Distributions -------------------------------------------
        qq_html = _safe_figure(
            "QQ Plot", DistributionPlotter.qq_plot, result,
        )
        hist_html = _safe_figure(
            "Return Histogram", DistributionPlotter.return_histogram, result,
        )
        tabs.append(("Distributions", _row(qq_html, hist_html)))

        # -- Tab 3: Tails & ACF --------------------------------------------
        tail_html = _safe_figure(
            "Tail Plot", DistributionPlotter.tail_plot, result,
        )
        acf_html = _safe_figure(
            "ACF Plot", DistributionPlotter.acf_plot, result,
        )
        tabs.append(("Tails & ACF", _row(tail_html, acf_html)))

        # -- Tab 4: Drawdowns ----------------------------------------------
        dd_html = _safe_figure(
            "Drawdown", SeriesPlotter.drawdown_plot, result,
        )
        tabs.append(("Drawdowns", _row(dd_html, full=True)))

        # -- Tab 5: Validation (optional) -----------------------------------
        if report is not None:
            sections: list[str] = []
            sections.append(
                _safe_figure("Scorecard", ValidationPlotter.scorecard, report)
            )
            sections.append(
                _safe_figure(
                    "Taylor Effect",
                    ValidationPlotter.taylor_effect_plot,
                    result,
                )
            )
            sections.append(
                _safe_figure(
                    "Aggregational Gaussianity",
                    ValidationPlotter.aggregational_gaussianity_plot,
                    result,
                )
            )
            sections.append(
                _safe_figure(
                    "Multifractal Scaling",
                    ValidationPlotter.multifractal_scaling_plot,
                    result,
                )
            )
            validation_content = (
                _row(sections[0], full=True)
                + _row(sections[1], sections[2])
                + _row(sections[3], full=True)
            )
            tabs.append(("Validation", validation_content))

        # -- Tab 6: Regime (optional) ---------------------------------------
        if result.regime_states is not None:
            regime_html = _safe_figure(
                "Regime Overlay", SeriesPlotter.regime_overlay, result,
            )
            tabs.append(("Regime", _row(regime_html, full=True)))

        # -- Assemble -------------------------------------------------------
        subtitle = _config_subtitle(result.config)
        doc = _build_html("SynFin Univariate Dashboard", subtitle, tabs)
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
        logger.info("Dashboard written to %s", out)
        return str(out)

    @staticmethod
    def portfolio_dashboard(
        portfolio_result: PortfolioResult,
        report: Optional[Any] = None,
        output_path: str = "synfin_portfolio_dashboard.html",
    ) -> str:
        """Generate a multi-asset portfolio dashboard.

        Tabs
        ----
        1. **Asset Detail** -- ``price_paths`` + ``returns_with_vol``
           for the first asset
        2. **Correlations** -- ``correlation_heatmap`` +
           ``eigenvalue_spectrum``
        3. **Rolling Correlations** -- ``rolling_correlation`` for all
           unique asset pairs (up to a sensible limit)
        4. **Distributions** -- ``qq_plot`` + ``return_histogram`` of the
           first asset
        5. **Validation** -- ``scorecard`` *(only when* ``report`` *is
           provided)*

        Parameters
        ----------
        portfolio_result : PortfolioResult
            Multi-asset simulation output.
        report : ValidationReport, optional
            If supplied, a Validation tab is added.
        output_path : str
            File path for the generated HTML dashboard.

        Returns
        -------
        str
            The absolute path to the written HTML file.
        """
        tabs: list[tuple[str, str]] = []
        first_asset = (
            portfolio_result.asset_results[0]
            if portfolio_result.asset_results
            else None
        )

        # Resolve asset names for labelling
        try:
            asset_names: list[str] = list(
                portfolio_result.config.asset_names
            ) or [
                f"Asset {i}" for i in range(portfolio_result.n_assets)
            ]
        except (AttributeError, IndexError, TypeError):
            asset_names = [
                f"Asset {i}" for i in range(portfolio_result.n_assets)
            ]

        # -- Tab 1: First asset detail --------------------------------------
        if first_asset is not None:
            price_html = _safe_figure(
                f"Price Paths ({asset_names[0]})",
                SeriesPlotter.price_paths,
                first_asset,
            )
            returns_html = _safe_figure(
                f"Returns & Vol ({asset_names[0]})",
                SeriesPlotter.returns_with_vol,
                first_asset,
            )
            tabs.append(
                (f"Asset Detail ({asset_names[0]})", _row(price_html, returns_html))
            )

        # -- Tab 2: Correlations --------------------------------------------
        heatmap_html = _safe_figure(
            "Correlation Heatmap",
            CorrelationPlotter.correlation_heatmap,
            portfolio_result,
        )
        eigen_html = _safe_figure(
            "Eigenvalue Spectrum",
            CorrelationPlotter.eigenvalue_spectrum,
            portfolio_result,
        )
        tabs.append(("Correlations", _row(heatmap_html, eigen_html)))

        # -- Tab 3: Rolling Correlations ------------------------------------
        n_assets = portfolio_result.n_assets
        # Limit the number of pairs to avoid an enormous tab.
        _MAX_PAIRS = 10
        pair_plots: list[str] = []
        pair_count = 0
        for i in range(n_assets):
            for j in range(i + 1, n_assets):
                if pair_count >= _MAX_PAIRS:
                    break
                name_i = asset_names[i] if i < len(asset_names) else f"Asset {i}"
                name_j = asset_names[j] if j < len(asset_names) else f"Asset {j}"
                pair_html = _safe_figure(
                    f"Rolling Corr ({name_i} vs {name_j})",
                    CorrelationPlotter.rolling_correlation,
                    portfolio_result,
                    asset_i=i,
                    asset_j=j,
                )
                pair_plots.append(pair_html)
                pair_count += 1
            if pair_count >= _MAX_PAIRS:
                break

        if pair_plots:
            # Lay out pair plots two per row
            rolling_content = ""
            for k in range(0, len(pair_plots), 2):
                batch = pair_plots[k : k + 2]
                if len(batch) == 2:
                    rolling_content += _row(batch[0], batch[1])
                else:
                    rolling_content += _row(batch[0], full=True)
            tabs.append(("Rolling Correlations", rolling_content))

        # -- Tab 4: Distributions (first asset) -----------------------------
        if first_asset is not None:
            qq_html = _safe_figure(
                f"QQ Plot ({asset_names[0]})",
                DistributionPlotter.qq_plot,
                first_asset,
            )
            hist_html = _safe_figure(
                f"Return Histogram ({asset_names[0]})",
                DistributionPlotter.return_histogram,
                first_asset,
            )
            tabs.append(("Distributions", _row(qq_html, hist_html)))

        # -- Tab 5: Validation (optional) -----------------------------------
        if report is not None:
            scorecard_html = _safe_figure(
                "Scorecard",
                ValidationPlotter.scorecard,
                report,
            )
            validation_content = _row(scorecard_html, full=True)

            # If a first-asset result is available, add deeper diagnostics
            if first_asset is not None:
                taylor_html = _safe_figure(
                    "Taylor Effect",
                    ValidationPlotter.taylor_effect_plot,
                    first_asset,
                )
                agg_html = _safe_figure(
                    "Aggregational Gaussianity",
                    ValidationPlotter.aggregational_gaussianity_plot,
                    first_asset,
                )
                mf_html = _safe_figure(
                    "Multifractal Scaling",
                    ValidationPlotter.multifractal_scaling_plot,
                    first_asset,
                )
                validation_content += _row(taylor_html, agg_html)
                validation_content += _row(mf_html, full=True)

            tabs.append(("Validation", validation_content))

        # -- Assemble -------------------------------------------------------
        n_str = f"{portfolio_result.n_assets} assets"
        try:
            names_str = ", ".join(asset_names[: min(5, len(asset_names))])
            if len(asset_names) > 5:
                names_str += ", ..."
            subtitle = f"{n_str} ({names_str})"
        except (AttributeError, IndexError, TypeError):
            subtitle = n_str

        doc = _build_html("SynFin Portfolio Dashboard", subtitle, tabs)
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
        logger.info("Dashboard written to %s", out)
        return str(out)
