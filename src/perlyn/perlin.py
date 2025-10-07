from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from perlyn.utils import check_random_state, default_interpolant

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    from perlyn.utils import Rng


def sample_unit_vectors(
    n_dim: int,
    shape: npt.NDArray[np.int64],
    seed: Rng | None = None,
) -> npt.NDArray[np.float64]:
    """Sample unit vectors uniformly on the n-dimensional sphere.

    This function generates random vectors from a multivariate normal
    distribution and normalizes them to lie on the surface of the unit
    sphere. In the rare event that a zero vector is sampled (zero norm),
    those entries are resampled to ensure all outputs are valid unit vectors.

    Args:
        n_dim: Number of elements in each vector to
            generate per entry in `shape`.
        shape: Shape of the output batch, excluding the final dimension
            for the vector length. For example,
            ``shape=(3,)`` with ``n_dim=5`` will produce an
            array of shape ``(3, 5)``.
        seed: If not None, use a dedicated RNG with the given seed
            (int or Generator); otherwise use NumPy default RNG.

    Returns:
        An array of sampled unit vectors. Each vector
            lies on the surface of the n-dimensional unit sphere.

    """
    rng = check_random_state(seed)
    u = rng.normal(size=(*shape, n_dim))
    norms = np.linalg.norm(u, axis=-1, keepdims=True)

    # Avoid division by zero by resampling vectors
    zero_mask = norms == 0
    while np.any(zero_mask):
        u[zero_mask[..., 0], :] = rng.normal(
            size=u[zero_mask[..., 0], :].shape,
        )
        norms = np.linalg.norm(u, axis=-1, keepdims=True)
        zero_mask = norms == 0

    u /= norms
    return u


def generate_perlin_noise(
    shape: Sequence[int],
    resolution: Sequence[int],
    tileable: Sequence[bool] | None = None,
    interpolant: Callable[
        [npt.NDArray[np.float64]],
        npt.NDArray[np.float64],
    ] = default_interpolant,
    seed: Rng = None,
) -> npt.NDArray[np.float64]:
    """Generate an N-D numpy array of Perlin noise.

    Args:
        shape: Output shape (length-N).
            Each shape must be a multiple of resolution.
        resolution: Number of periods along each axis (length-N).
        tileable: Whether the noise should be tileable along each axis
            (length-N). Defaults to all False.
        interpolant: Smooth interpolation function on [0,1],
            default is 6t^5 - 15t^4 + 10t^3.
        seed: If not None, use a dedicated RNG with the given seed
            (int or Generator); otherwise use NumPy default RNG.

    Returns:
        An array of shape `shape` with Perlin noise in [-1, 1] (roughly).

    Raises:
        ValueError: If shape and resolution lengths differ, or any shape[i]
            is not a multiple of resolution[i], or any resolution[i] < 1.

    """
    shape: npt.NDArray[np.int64] = np.array([int(s) for s in shape])
    resolution: npt.NDArray[np.int64] = np.array([int(r) for r in resolution])
    tileable: npt.NDArray[np.bool] = (
        np.array(tileable)
        if tileable is not None
        else np.zeros(shape.size, dtype=np.bool)
    )
    rng = check_random_state(seed)

    # Validate arguments
    if (
        shape.ndim != 1
        or resolution.ndim != 1
        or shape.size != resolution.size
    ):
        raise ValueError(
            "shape and resolution must have the same length, "
            f"got {len(shape)} and {len(resolution)}",
        )
    if (resolution < 1).any():
        raise ValueError("All resolutions must be >= 1.")
    if (shape % resolution != 0).any():
        raise ValueError(
            "Each shape[i] must be a multiple of resolution[i];"
            f"got shape={shape}, res={resolution}",
        )
    if tileable.size != shape.size:
        raise ValueError(
            "tileable must have the same length as shape/resolution",
        )

    # Dimensions for the perlin noise generation,
    # n-dimensional hypercube.
    n_dim = shape.size

    # Grid of local coordinates (fractional position inside each cell),
    # shape: (*shape, N). coords_1d ranges in [0, resolution[i]) with shape[i]
    # samples; after % 1.0 we obtain the local fractional coordinates
    # within the current cell.
    coords_1d = [
        np.linspace(0.0, float(r), int(s), endpoint=False)
        for s, r in zip(shape, resolution, strict=True)
    ]
    # List of n_dim arrays shaped (*shape)
    mesh = np.meshgrid(*coords_1d, indexing="ij")
    grid = np.stack(mesh, axis=-1) % 1.0  # (*shape, n_dim) in [0,1)

    # Sample edge gradient vectors on the N-sphere and build
    # the gradient lattice
    gradients = sample_unit_vectors(
        n_dim,
        # (resolution[i] + 1) nodes per axis
        shape=resolution + 1,
        seed=rng,
    )

    # Make gradients tileable by copying first slice into last slice
    # for axes that are tileable
    for axis in np.nonzero(tileable)[0]:  # Iterate over tileable axes
        # Place the 0th slice at the last index along this axis
        source = (
            (slice(None),) * axis
            + (0,)
            # Obs: n_dim +1 for the vector components axis
            + (slice(None),) * ((n_dim + 1) - (axis + 1))
        )
        destination = (
            (slice(None),) * axis
            + (-1,)
            + (slice(None),) * ((n_dim + 1) - (axis + 1))
        )
        gradients[destination] = gradients[source]

    # Expand gradients to match the query grid by repeating each cell
    # block repeat[i] times along axis i. After repeating, we'll slice
    # per-corner so that shapes align.
    repeats: npt.NDArray[np.int64] = np.where(
        resolution != 0,
        shape // resolution,
        0,
    )
    for axis, repeat in enumerate(repeats):
        if repeat > 1:
            gradients = gradients.repeat(repeat, axis=axis)

    # Build all 2^N corner contributions (ramp values), vectorized over
    # the whole grid. We'll store them into an array noise
    # with shape (2,)*N + shape, where the leading N axes
    # index the binary corner (bit 0..N-1 corresponds to axis 0..N-1).
    noise = np.empty((*((2,) * n_dim), *shape), dtype=np.float64)

    # Precompute t for interpolation (same shape as grid[..., i])
    t = interpolant(grid)  # shape: (*shape, N)

    # Helper: construct per-corner slices into the expanded gradient lattice.
    # For corner bit b in {0,1}, slice is:
    #   start = b * d[i]
    #   stop  = -d[i] if b==0 else None
    # This ensures g_corner has shape == shape.
    def corner_gradient_slice(bits: tuple[int, ...]):
        idx = []
        for b, di in zip(bits, repeats, strict=True):
            if b == 0:
                # [: -d] when di>0 else [:]
                idx.append(slice(None, -di if di > 0 else None))
            else:
                # [d: ]
                idx.append(slice(di, None))
        idx.append(slice(None))  # keep the vector components axis
        return tuple(idx)

    # For the position offsets (grid - corner_bit),
    # we subtract a length-N vector of 0/1 which broadcasts
    # against the last dimension of grid.
    for bits in np.ndindex(*((2,) * n_dim)):
        g_corner = gradients[corner_gradient_slice(bits)]  # shape: (*shape, N)
        offset = grid - np.array(bits, dtype=np.float64)  # shape: (*shape, N)
        ramp = np.einsum(
            "...k,...k->...",
            offset,
            g_corner,
        )  # dot along last axis -> (*shape)
        noise[bits] = ramp  # assign to the corner slot

    # Multilinear interpolation across N axes using the
    # precomputed t[..., axis]. We arranged the corner axes in
    # the same order as spatial axes, so we can repeatedly
    # linearly interpolate along the first corner axis at each step.
    for axis in range(n_dim):
        # After each step, noise loses one corner axis (the first one).
        noise = noise[0] + (noise[1] - noise[0]) * t[..., axis]

    # noise is now shape == (*shape,)
    return noise


def generate_fractal_noise(
    shape: Sequence[int],
    resolution: Sequence[int],
    octaves: int = 1,
    persistence: float = 0.5,
    lacunarity: int = 2,
    tileable: Sequence[bool] | None = None,
    interpolant: Callable[
        [npt.NDArray[np.float64]],
        npt.NDArray[np.float64],
    ] = default_interpolant,
    seed: Rng | None = None,
) -> npt.NDArray[np.float64]:
    """Generate n-dimensional fractal (fBm) noise by summing Perlin octaves.

    Args:
        shape: Output array shape (length-N).
            Each entry must be a positive int.
        resolution: Base number of periods along each axis (length-N);
            entries must be >=1.
        octaves: Number of octaves to sum (>=1). Each octave multiplies
            frequency by ``lacunarity`` and amplitude by ``persistence``.
        persistence: Amplitude multiplier per octave (typically in (0, 1]).
        lacunarity: Integer frequency multiplier per octave (>=1). Enforced
            as an int so that per-octave resolutions remain integer.
        tileable: Whether to make the result tileable along each axis
            (length-N). If ``None``, defaults to all ``False``.
        interpolant: Smooth interpolation function on [0,1],
            default is 6t^5 - 15t^4 + 10t^3.
        seed: If not None, use a dedicated RNG with the given seed
            (int or Generator); otherwise use NumPy default RNG.


    Returns:
        An array of shape ``shape`` containing fractal noise.


    Raises:
        ValueError: On invalid shapes/resolutions or when ``shape[i]`` is not a
            multiple of ``res[i] * (lacunarity ** (octaves - 1))``
            for some axis.

    """
    # Ensure the final octave's frequency divides the shape.
    max_frequency = lacunarity ** (octaves - 1)
    if any(
        s % (r * max_frequency) != 0
        for s, r in zip(shape, resolution, strict=True)
    ):
        raise ValueError(
            "Each shape[i] must be a multiple of "
            "res[i] * (lacunarity ** (octaves - 1)).",
        )
    rng = check_random_state(seed)

    noise = np.zeros(tuple(shape), dtype=np.float64)
    frequency = 1
    amplitude = 1
    for _ in range(octaves):
        # Accumulate octaves:
        #   - frequency = lacunarity**k
        #   - amplitude = persistence**k
        octave_resolution = tuple(int(frequency * r) for r in resolution)
        noise += amplitude * generate_perlin_noise(
            shape=shape,
            resolution=octave_resolution,
            tileable=tileable,
            interpolant=interpolant,
            seed=rng,
        )
        frequency *= lacunarity
        amplitude *= persistence

    return noise


def perlin_fbm(
    shape: Sequence[int],
    resolution: Sequence[int],
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    seed: Rng = 0,
    tileable: Sequence[bool] | None = None,
) -> np.ndarray:
    """Fractal Brownian Motion via octave summation of your Perlin."""
    rng = check_random_state(seed)
    total = np.zeros(shape, dtype=np.float64)
    amp = 1.0
    freq_res = np.array(resolution, dtype=int)
    amp_sum = 0.0
    for _ in range(octaves):
        # Ensure shape remains multiple of freq_res:
        if np.any(np.array(shape) % freq_res != 0):
            # Bring freq_res down so it's a divisor of shape
            freq_res = np.maximum(1, np.gcd(freq_res, np.array(shape)))
        total += amp * generate_perlin_noise(
            shape=shape,
            resolution=freq_res,
            seed=rng,
            tileable=tileable,
        )
        amp_sum += amp
        amp *= persistence
        freq_res = np.maximum(1, (freq_res * lacunarity).astype(int))
    return total / max(amp_sum, 1e-12)
