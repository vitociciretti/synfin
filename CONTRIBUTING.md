# Contributing to SynFin

Thank you for your interest in contributing to SynFin.

## Reporting Issues

If you find a bug or have a feature request, please open an issue on the GitHub repository with:

- A clear description of the problem or feature
- A minimal reproducible example (if reporting a bug)
- Your Python version and OS

## Development Setup

```bash
git clone https://github.com/vitociciretti/synfin.git
cd synfin
pip install -e ".[dev]"
```

## Running Tests

```bash
python -m pytest tests/ -v
```

On macOS with Apple Silicon, use:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests/ -v
```

## Code Style

This project uses [ruff](https://docs.astral.sh/ruff/) for linting with a line length of 100 characters. Run before submitting:

```bash
ruff check src/ tests/
```

## Pull Requests

1. Fork the repository and create a feature branch
2. Add tests for any new functionality
3. Ensure all tests pass and ruff reports no errors
4. Submit a pull request with a clear description of changes

## Code of Conduct

Be respectful and constructive in all interactions.
