"""SynFin Quickstart — simulate realistic equity returns in 10 lines.

Run:
    python examples/quickstart.py
"""

from synfin import UnivariateConfig, UnivariateEngine
from synfin.presets import equity_calm
from synfin.visualization.dashboard import Dashboard

# 1. Pick a preset (or build your own config)
config = equity_calm(n_steps=2520, n_paths=500, seed=42)

# 2. Simulate
engine = UnivariateEngine(config)
result = engine.simulate()

# 3. Quick stats
print(f"Simulated {result.n_steps} steps × {result.n_paths} paths")
print(f"Median final price : {result.prices[-1, :].mean():.2f}")
print(f"Median Sharpe ratio: {result.sharpe_ratio().mean():.3f}")
print(f"Median max drawdown: {result.max_drawdown().mean():.3%}")

# 4. Optional: run validation
try:
    from synfin.validation.report import ValidationPipeline
    from synfin.presets import default_validation

    pipeline = ValidationPipeline(default_validation())
    report = pipeline.validate_univariate(result)
    print(f"\nValidation pass rate: {report.pass_rate:.0%}")
    print(report.summary())
except ImportError:
    report = None
    print("\n(Validation module not available)")

# 5. Generate interactive HTML dashboard
output = Dashboard.univariate_dashboard(result, report=report)
print(f"\nDashboard saved to: {output}")
