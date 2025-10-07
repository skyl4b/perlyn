from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any, TypeAlias

    import numpy.typing as npt

Rng: TypeAlias = int | np.integer | np.random.Generator | None


def default_interpolant(t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Interpolate using the default polynomial for Perlin noise."""
    return t * t * t * (t * (t * 6 - 15) + 10)


def check_random_state(seed: Rng | Any = None) -> np.random.Generator:
    """Parse the provided seed or numpy generator."""
    if seed is None:
        return np.random.default_rng()
    if isinstance(seed, (int, np.integer)):
        return np.random.default_rng(seed)
    if isinstance(seed, np.random.Generator):
        return seed

    raise ValueError(f"Invalid rng type: {type(seed)}")
