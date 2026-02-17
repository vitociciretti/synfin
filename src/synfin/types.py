"""Type aliases and enumerations for the SynFin package."""

from __future__ import annotations

from enum import Enum, auto
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

# ---------------------------------------------------------------------------
# Array type aliases
# ---------------------------------------------------------------------------
Float1D: TypeAlias = npt.NDArray[np.float64]  # (T,) or (N,)
Float2D: TypeAlias = npt.NDArray[np.float64]  # (T, n_paths) or (N, T)
Float3D: TypeAlias = npt.NDArray[np.float64]  # (N, T, n_paths)
Int1D: TypeAlias = npt.NDArray[np.int64]
Int2D: TypeAlias = npt.NDArray[np.int64]
Bool1D: TypeAlias = npt.NDArray[np.bool_]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class InnovationType(Enum):
    GAUSSIAN = auto()
    SKEWED_T = auto()
    NIG = auto()


class VolatilityType(Enum):
    CONSTANT = auto()
    GJR_GARCH = auto()
    EGARCH = auto()


class JumpType(Enum):
    POISSON_GAUSSIAN = auto()
    KOU = auto()
    HAWKES = auto()


class CopulaType(Enum):
    GAUSSIAN = auto()
    STUDENT_T = auto()
    CLAYTON = auto()


class ValidationLevel(Enum):
    MARGINAL = 1
    JOINT = 2
    DYNAMICS = 3
    COVERAGE = 4
    DISCRIMINATIVE = 5


class CheckResult(Enum):
    PASS = auto()
    FAIL = auto()
    WARN = auto()
    SKIP = auto()


# Backward compatibility alias
TestResult = CheckResult
