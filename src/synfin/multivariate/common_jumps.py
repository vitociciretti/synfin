from __future__ import annotations
import numpy as np
from synfin.config import CommonJumpConfig
from synfin.components.jumps import create_jump
from synfin.types import Float2D

class CommonJumpGenerator:
    def __init__(self, config: CommonJumpConfig) -> None:
        self._config = config
        self._common = create_jump(config.common_jump)
        self._idio = create_jump(config.idio_jump)

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def simulate_common(self, T: int, M: int, rng: np.random.Generator) -> Float2D:
        if not self._config.enabled:
            return np.zeros((T, M), dtype=np.float64)
        return self._common.simulate(T, M, rng)

    def simulate_idio(self, T: int, M: int, rng: np.random.Generator) -> Float2D:
        if not self._config.enabled:
            return np.zeros((T, M), dtype=np.float64)
        return self._idio.simulate(T, M, rng)
