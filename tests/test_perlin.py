from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from perlyn import (
    generate_fractal_noise,
    generate_perlin_noise,
    sample_unit_vectors,
)

if TYPE_CHECKING:
    from typing import Any, Final

    import numpy.typing as npt
    from pytest_mock import MockerFixture

TEST_SEED_GENERATOR: Final[np.random.Generator] = np.random.default_rng(42)
"""The seed to employ during tests."""

MAX_SEED: Final[int] = 65536
"""The maximum seed to be used in a test."""


@pytest.mark.parametrize(
    "n_dim, shape",
    [
        (1, (4,)),
        (2, (3, 5)),
        (3, (2, 2, 2)),
        (5, (7,)),
    ],
)
def test_sample_unit_vectors_norms_are_one(
    n_dim: int,
    shape: tuple[int, ...],
) -> None:
    """Ensure all sampled unit vectors have norm equal to one."""
    norm_tol = 1e-12  # Tolerance for the norm deviation

    rng = np.random.default_rng(TEST_SEED_GENERATOR.integers(MAX_SEED))
    u = sample_unit_vectors(
        n_dim=n_dim,
        shape=np.array(shape, dtype=np.int64),
        seed=rng,
    )
    assert u.shape == (*shape, n_dim)
    norms = np.linalg.norm(u, axis=-1)
    assert np.allclose(norms, 1.0, rtol=0, atol=norm_tol)


def test_sample_unit_vectors_is_uniform_in_2d() -> None:
    """Check rough uniformity in 2D: mean vector should be close to zero."""
    mean_tol = 0.02  # Reasonable tolerance over the number of samples above
    n_samples = 20000  # Should be a high number to prevent randomness

    rng = np.random.default_rng(TEST_SEED_GENERATOR.integers(MAX_SEED))
    u = sample_unit_vectors(
        n_dim=2,
        shape=np.array((n_samples,), dtype=np.int64),
        seed=rng,
    )
    mean = u.mean(axis=0)
    assert np.all(np.abs(mean) < mean_tol)


def test_sample_unit_vectors_resamples_zero(mocker: MockerFixture) -> None:
    """Force RNG to generate zeros once and check the zero-norm case."""
    norm_tol = 1e-12  # Tolerance for the norm deviation
    max_fake_calls = 2  # Number of fake calls before real normal

    rng = np.random.default_rng(TEST_SEED_GENERATOR.integers(MAX_SEED))

    real_normal = np.random.Generator.normal
    calls = 0

    def fake_normal(*args: Any, **kwargs: Any) -> npt.NDArray[np.float64]:
        nonlocal calls
        calls += 1
        if calls <= max_fake_calls:
            size = kwargs["size"] if "size" in kwargs else args[0]
            return np.zeros(size, dtype=np.float64)

        # Wrap original
        return real_normal(rng, *args, **kwargs)

    # Mock Rng generator
    fake_rng = mocker.Mock(spec=np.random.Generator)
    fake_rng.normal.side_effect = fake_normal

    u = sample_unit_vectors(
        n_dim=3,
        shape=np.array((10,), dtype=np.int64),
        seed=fake_rng,
    )
    norms = np.linalg.norm(u, axis=-1)
    assert calls == (max_fake_calls + 1)
    assert np.allclose(norms, 1.0, rtol=0, atol=norm_tol)


@pytest.mark.parametrize(
    "shape,resolution",
    [((8,), (0,)), ((8, 8), (2, -2)), ((4, 6, 8), (1, 1, -5))],
)
def test_generate_perlin_noise_rejects_zero_or_negative_resolution(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
) -> None:
    """Resolutions must be strictly positive; verify ValueError is raised."""
    with pytest.raises(ValueError):
        generate_perlin_noise(
            shape=shape,
            resolution=resolution,
            seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
        )


@pytest.mark.parametrize(
    "shape,resolution",
    [((7,), (4,)), ((8, 9), (2, 2)), ((5, 5, 5), (2, 2, 2))],
)
def test_generate_perlin_noise_shape_must_be_multiple_of_resolution(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
) -> None:
    """Ensure shape are multiples of resolution; otherwise ValueError."""
    with pytest.raises(ValueError):
        generate_perlin_noise(
            shape=shape,
            resolution=resolution,
            seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
        )


def test_generate_perlin_noise_len_mismatch() -> None:
    """Shape and resolution must have the same length; mismatch ValueError."""
    with pytest.raises(ValueError):
        generate_perlin_noise(
            shape=(8, 8),
            resolution=(2,),
            seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
        )


def test_generate_perlin_noise_tileable_len_mismatch() -> None:
    """Tileable argument must match dimensionality of shape/resolution."""
    with pytest.raises(ValueError):
        generate_perlin_noise(
            shape=(8, 8),
            resolution=(2, 2),
            tileable=(False, True, True),
            seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
        )


@pytest.mark.parametrize(
    "shape,resolution",
    [
        ((8,), (2,)),
        ((16,), (4,)),
        ((8, 8), (2, 2)),
        ((12, 8), (3, 2)),
        ((6, 8, 10), (3, 2, 5)),
    ],
)
def test_generate_perlin_noise_shapes_and_bounds(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
) -> None:
    """Generated noise should have correct shape and values within bounds."""
    bound = 1.5  # Perlin noise bound

    arr = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
    )
    assert arr.shape == tuple(shape)
    assert np.isfinite(arr).all()
    assert arr.min() >= -bound and arr.max() <= bound


@pytest.mark.parametrize(
    "shape,resolution",
    [((8,), (2,)), ((8, 8), (2, 2)), ((6, 10, 4), (3, 5, 2))],
)
def test_generate_perlin_noise_reproducible_with_int_seed(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
) -> None:
    """Using the same integer seed should yield reproducible noise arrays."""
    seed = TEST_SEED_GENERATOR.integers(MAX_SEED)
    a = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=seed,
    )
    b = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=seed,
    )
    assert np.allclose(a, b)


@pytest.mark.parametrize(
    "shape,resolution",
    [((8,), (2,)), ((8, 8), (2, 2)), ((12, 8), (3, 2))],
)
def test_generate_perlin_noise_reproducible_with_generator_seed(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
) -> None:
    """Using seeded generator instances should produce reproducible arrays."""
    seed = TEST_SEED_GENERATOR.integers(MAX_SEED)
    a = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=np.random.default_rng(seed),
    )
    b = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=np.random.default_rng(seed),
    )
    assert np.allclose(a, b)


@pytest.mark.parametrize(
    "shape,resolution",
    [((10, 10), (5, 5)), ((4, 4, 4), (2, 2, 2))],
)
def test_generate_perlin_noise_tileable_vs_not_has_difference(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
) -> None:
    """Compare tileable vs non-tileable outputs; they should differ."""
    seed = TEST_SEED_GENERATOR.integers(MAX_SEED)
    a = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        tileable=tuple(False for _ in shape),
        seed=seed,
    )
    b = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        tileable=tuple(True for _ in shape),
        seed=seed,
    )
    assert not np.allclose(a, b)


@pytest.mark.parametrize(
    "shape,resolution",
    [((8,), (2,)), ((8, 8), (2, 2)), ((6, 8, 10), (3, 2, 5))],
)
def test_generate_perlin_noise_linear_interpolant_matches_reference_shape(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
) -> None:
    """Ensure a linear interpolant yields correct shape and values."""
    arr = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        interpolant=lambda t: t,
        seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
    )
    assert arr.shape == tuple(shape)
    assert np.isfinite(arr).all()


@pytest.mark.parametrize(
    "shape,resolution",
    [((2,), (1,)), ((4, 4), (1, 1)), ((6, 8), (3, 4))],
)
def test_generate_perlin_noise_resolution_edges(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
) -> None:
    """Smoke-test correctness on small shapes and edge-case resolutions."""
    arr = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
    )
    assert arr.shape == tuple(shape)
    assert np.isfinite(arr).all()


def test_generate_perlin_noise_multidim_gradient_alignment() -> None:
    """Verify higher-dimensional generation works and yields stable values."""
    shape = (6, 8, 10, 4)
    resolution = (3, 2, 5, 2)
    arr = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
    )
    assert arr.shape == shape
    idxs = [(0, 0, 0, 0), (5, 7, 9, 3), (1, 2, 3, 1)]
    vals = [arr[i] for i in idxs]
    assert np.isfinite(vals).all()


@pytest.mark.parametrize("n_dim", [2, 3])
def test_generate_perlin_noise_variance_scales_with_resolution(
    n_dim: int,
) -> None:
    """Check that higher resolution tends to increase variance of the noise."""
    shape = tuple(64 for _ in range(n_dim))
    low = generate_perlin_noise(
        shape=shape,
        resolution=tuple(2 for _ in range(n_dim)),
        seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
    )
    high = generate_perlin_noise(
        shape=shape,
        resolution=tuple(8 for _ in range(n_dim)),
        seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
    )
    assert np.var(high) >= np.var(low)


def test_generate_perlin_noise_perf_smoke() -> None:
    """Perlin performance sanity test, ensure no slow paths or OOM errors."""
    shape = (64, 64)
    resolution = (8, 8)
    noise = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
    )
    assert noise.shape == shape


@pytest.mark.parametrize(
    "shape,resolution,octaves,lacunarity",
    [
        ((64,), (2,), 3, 2),
        ((64, 64), (2, 2), 4, 2),
        ((48, 32, 24), (3, 2, 1), 3, 2),
    ],
)
def test_fractal_noise_perf_smoke(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
    octaves: int,
    lacunarity: int,
) -> None:
    """Fractal performance sanity test, ensure no slow paths or OOM errors."""
    noise = generate_fractal_noise(
        shape=shape,
        resolution=resolution,
        octaves=octaves,
        lacunarity=lacunarity,
        seed=TEST_SEED_GENERATOR.integers(MAX_SEED),
    )
    assert noise.shape == tuple(shape)
    assert np.isfinite(noise).all()


@pytest.mark.parametrize(
    "shape,resolution,octaves,lacunarity",
    [
        ((64,), (2,), 3, 2),
        ((64, 64), (4, 4), 2, 2),
        ((54, 36, 27), (3, 2, 1), 3, 3),
    ],
)
def test_fractal_noise_reproducible(
    shape: tuple[int, ...],
    resolution: tuple[int, ...],
    octaves: int,
    lacunarity: int,
) -> None:
    """Fractal noise reproducibility, same seed should get same results."""
    seed_1 = TEST_SEED_GENERATOR.integers(MAX_SEED)
    seed_2 = TEST_SEED_GENERATOR.integers(MAX_SEED)

    a = generate_fractal_noise(
        shape=shape,
        resolution=resolution,
        octaves=octaves,
        lacunarity=lacunarity,
        seed=seed_1,
    )
    b = generate_fractal_noise(
        shape=shape,
        resolution=resolution,
        octaves=octaves,
        lacunarity=lacunarity,
        seed=seed_1,
    )
    c = generate_fractal_noise(
        shape=shape,
        resolution=resolution,
        octaves=octaves,
        lacunarity=lacunarity,
        seed=seed_2,
    )

    assert np.allclose(a, b)
    assert not np.allclose(a, c)


@pytest.mark.parametrize("n_dim", [1, 2, 3])
def test_fractal_noise_variance_increases_with_octaves(n_dim: int) -> None:
    """Adding octaves (with persistence>0) should not decrease variance."""
    seed = TEST_SEED_GENERATOR.integers(MAX_SEED)

    shape = tuple(64 for _ in range(n_dim))
    resolution = tuple(2 for _ in range(n_dim))

    a = generate_fractal_noise(
        shape=shape,
        resolution=resolution,
        octaves=1,
        persistence=0.6,
        lacunarity=2,
        seed=seed,
    )
    b = generate_fractal_noise(
        shape=shape,
        resolution=resolution,
        octaves=3,
        persistence=0.6,
        lacunarity=2,
        seed=seed,
    )
    assert np.var(b) >= np.var(a) * 0.99


def test_fractal_noise_persistence_effect() -> None:
    """Lower persistence should reduce total energy when octaves > 1."""
    seed = TEST_SEED_GENERATOR.integers(MAX_SEED)

    shape = (64, 64)
    resolution = (4, 4)

    hi = generate_fractal_noise(
        shape=shape,
        resolution=resolution,
        octaves=4,
        persistence=0.8,
        lacunarity=2,
        seed=seed,
    )
    lo = generate_fractal_noise(
        shape=shape,
        resolution=resolution,
        octaves=4,
        persistence=0.3,
        lacunarity=2,
        seed=seed,
    )

    assert np.std(hi) > np.std(lo)
