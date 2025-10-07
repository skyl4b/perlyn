"""Perlin noise demos: plots and GIFs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps, colors
from PIL import Image

from perlyn import generate_fractal_noise, generate_perlin_noise

if TYPE_CHECKING:
    from typing import Final

    import numpy.typing as npt

PLOT_RNG: Final[np.random.Generator] = np.random.default_rng(42)
"""The RNG generator for the plots."""

OUTPUT_PATH: Path = Path(__file__).parents[2] / "assets"
"""Default output path for the generated plots."""


def _parse_path(path: Path | None, default_name: str) -> Path:
    """Parse a provided plot path."""
    if path is None:
        path = OUTPUT_PATH / default_name
    elif path.is_dir():
        path /= default_name

    return path


def _save_fig(path: Path) -> None:
    """Save figure to path."""
    path.parent.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()


def noise_1d_line_plot(path: Path | None = None) -> None:
    """Line plot of the generated 1D Perlin noise."""
    path = _parse_path(path, "perlin_1d.png")

    samples = 2048
    noise = generate_perlin_noise(
        shape=(samples,),
        resolution=(8,),
        seed=PLOT_RNG,
    )

    plt.figure(figsize=(9, 3.2))
    plt.plot(np.linspace(0, 1, samples), noise)
    plt.xlabel("x (normalized)")
    plt.ylabel("noise")
    plt.title("1D Perlin noise (resolution=8)")

    _save_fig(path)


def noise_2d_heatmap(path: Path | None = None) -> None:
    """Heatmap of the generated 2D Perlin noise."""
    path = _parse_path(path, "perlin_2d.png")

    shape = (512, 512)
    resolution = (8, 8)
    noise = generate_perlin_noise(
        shape,
        resolution,
        seed=PLOT_RNG,
    )

    plt.figure(figsize=(5.6, 5.6))
    plt.imshow(noise, origin="lower", interpolation="lanczos", cmap="gray")
    plt.title("2D Perlin noise (512x512, resolution=8x8)")
    plt.axis("off")

    _save_fig(path)


def noise_2d_tileable_plot(path: Path | None = None) -> None:
    """Demo of the tileable generated 2D Perlin noise (wraps seamlessly)."""
    path = _parse_path(path, "perlin_2d_tileable.png")

    shape = (512, 512)
    resolution = (8, 8)
    noise = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=PLOT_RNG,
        tileable=(True, True),
    )
    tile2x2 = np.block([[noise, noise], [noise, noise]])

    plt.figure(figsize=(6.4, 6.4))
    plt.imshow(tile2x2, origin="lower", interpolation="lanczos", cmap="gray")
    plt.title("Tiled 2x2 Perlin Noise (wraps seamlessly)")
    plt.axis("off")

    _save_fig(path)


def noise_2d_resolution_comparison(path: Path | None = None) -> None:
    """Resolution effect with multiple 2D Perlin noise generations."""
    path = _parse_path(path, "perlin_2d_resolution_comparison.png")

    _, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, r in zip(axes, [4, 8, 16, 32], strict=True):
        img = generate_perlin_noise(
            shape=(256, 256),
            resolution=(r, r),
            seed=PLOT_RNG,
        )
        ax.imshow(img, origin="lower", interpolation="lanczos", cmap="gray")
        ax.set_title(f"resolution={r}x{r}")
        ax.axis("off")

    _save_fig(path)


def fractal_2d_plot(path: Path | None = None) -> None:
    """Fractal pattern demonstration with multiple Perlin octaves."""
    path = _parse_path(path, "fractal_2d_plot.png")

    fbm = generate_fractal_noise(
        shape=(512, 512),
        resolution=(4, 4),
        octaves=6,
        persistence=0.5,
        lacunarity=2,
        seed=PLOT_RNG,
    )

    plt.figure(figsize=(5.6, 5.6))
    plt.imshow(fbm, origin="lower", interpolation="lanczos", cmap="gray")
    plt.title("fBm: 6 octaves (p=0.5, L=2)")
    plt.axis("off")

    _save_fig(path)


def noise_3d_slices(path: Path | None = None) -> None:
    """Animate 3D Perlin noise as you move through 2D slices."""
    path = _parse_path(path, "perlin_3d_slices.gif")
    noise = generate_perlin_noise(
        shape=(128, 128, 64),
        resolution=(8, 8, 4),
        seed=PLOT_RNG,
        tileable=(True, True, True),
    )
    frames = []

    for k in range(noise.shape[2]):
        layer = noise[..., k]
        layer_image = (
            255 * (layer - layer.min()) / (np.ptp(layer) + 1e-9)
        ).astype(np.uint8)
        frames.append(Image.fromarray(layer_image))

    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
    )


def noise_3d_voxels(path: Path | None = None) -> None:
    """3D Perlin noise colored voxel plot."""
    path = _parse_path(path, "perlin_3d_voxel.png")

    noise = generate_perlin_noise(
        shape=(16, 16, 16),
        resolution=(4, 4, 4),
        seed=PLOT_RNG,
    )

    # Normalize to 0..1
    voxel = (noise - noise.min()) / (np.ptp(noise) + 1e-9)

    # Occupancy mask: keep mid-to-high values to avoid a fully opaque cube
    threshold = 0.68  # lower -> denser
    occ = voxel > threshold

    # Per-voxel colors with alpha from value
    vals = voxel.copy()
    cmap = colormaps.get_cmap("Blues")
    rgba = cmap(vals)
    rgba[~occ] = (0, 0, 0, 0)

    xyz = np.indices(np.array(voxel.shape) + 1)

    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(*xyz, occ, facecolors=rgba, edgecolor="k")
    ax.view_init(elev=20, azim=20)
    ax.set_box_aspect((voxel.shape[0], voxel.shape[1], voxel.shape[2]))
    ax.set_axis_off()
    ax.set_title("3D Perlin Noise — Colored Voxels")

    # Draw 3D grid
    nx, ny, nz = voxel.shape
    # vertical (z) lines
    for x in range(nx + 1):
        for y in range(ny + 1):
            ax.plot(
                [x, x],
                [y, y],
                [0, nz],
                color="gray",
                linewidth=1.0,
                alpha=1.0 if (x in {0, nx} and y in {0, ny}) else 0.2,
            )
    # x-axis lines
    for y in range(ny + 1):
        for z in range(nz + 1):
            ax.plot(
                [0, nx],
                [y, y],
                [z, z],
                color="gray",
                linewidth=1.0,
                alpha=1.0 if (y in {0, ny} and z in {0, nz}) else 0.2,
            )
    # y-axis lines
    for x in range(nx + 1):
        for z in range(nz + 1):
            ax.plot(
                [x, x],
                [0, ny],
                [z, z],
                color="gray",
                linewidth=1.0,
                alpha=1.0 if (x in {0, nx} and z in {0, nz}) else 0.2,
            )

    _save_fig(path)


def _build_gapped_grid(
    n_voxels_axis: int,
    voxel_size: float = 1.0,
    gap_size: float = 0.25,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    # Expand grid with gaps
    n_grid_axis = 2 * n_voxels_axis - 1
    intervals = np.array(
        [voxel_size if i % 2 == 0 else gap_size for i in range(n_grid_axis)],
        float,
    )
    edges = np.concatenate([[0.0], np.cumsum(intervals)])
    x, y, z = np.meshgrid(edges, edges, edges, indexing="ij")

    # Non-gaps voxels mask
    base = np.zeros((n_grid_axis, n_grid_axis, n_grid_axis), dtype=bool)
    base[0::2, 0::2, 0::2] = True  # only even cells are logical voxels

    return x, y, z, base


def noise_3d_voxels_gapped(path: Path | None = None) -> None:
    """3D 'Perlin-like' noise colored voxel plot with REAL gaps."""
    path = _parse_path(path, "perlin_3d_voxel.png")

    # Use a cubic shape (n, n, n)
    shape = (6, 6, 6)
    resolution = (2, 2, 2)

    threshold = 0.68
    cmap_name = "Blues"
    alpha_inside = 0.98
    outline_empty = True

    vals = generate_perlin_noise(
        shape=shape,
        resolution=resolution,
        seed=PLOT_RNG,
    )
    vals = (vals - vals.min()) / (np.ptp(vals) + 1e-12)  # [0,1]

    occ = vals > threshold
    norm = colors.Normalize(vmin=0.0, vmax=1.0, clip=True)
    cmap = colormaps.get_cmap(cmap_name)
    rgba_vals = cmap(norm(vals))
    rgba_vals[..., 3] = np.where(occ, alpha_inside, 0.0)

    n_voxels_axis = shape[0]
    x, y, z, base = _build_gapped_grid(n_voxels_axis)
    n_grid_axis = 2 * n_voxels_axis - 1

    filled = np.zeros((n_grid_axis, n_grid_axis, n_grid_axis), dtype=bool)
    facecols = np.zeros(
        (n_grid_axis, n_grid_axis, n_grid_axis, 4),
        dtype=float,
    )
    filled[0::2, 0::2, 0::2] = occ
    facecols[0::2, 0::2, 0::2, :] = rgba_vals

    # --- plot ---
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, projection="3d")

    # Occupied voxels: faces only (no edges)
    ax.voxels(
        x,
        y,
        z,
        np.logical_and(base, filled),
        facecolors=facecols,
        edgecolor="k",
        shade=True,
    )

    # Empty logical voxels: transparent faces, visible edges (wireframe)
    if outline_empty:
        empty_mask = np.zeros(
            (n_grid_axis, n_grid_axis, n_grid_axis),
            dtype=bool,
        )
        empty_mask[0::2, 0::2, 0::2] = ~occ
        invisible_faces = np.ones(
            (n_grid_axis, n_grid_axis, n_grid_axis, 4),
            dtype=float,
        )
        invisible_faces[..., 3] = 0.5
        ax.voxels(
            x,
            y,
            z,
            np.logical_and(base, empty_mask),
            facecolors=invisible_faces,
            edgecolor=(0, 0, 0, 1.0),
            linewidth=0.5,
            shade=False,
        )

    ax.view_init(elev=20, azim=20)
    ax.set_box_aspect((
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min(),
    ))
    ax.set_axis_off()
    ax.set_title("3D Noise — Gapped Voxels")

    _save_fig(path)


if __name__ == "__main__":
    import inspect
    import sys

    # Run all functions in this file
    current_module = sys.modules[__name__]
    functions = inspect.getmembers(current_module, inspect.isfunction)

    for name, function in functions:
        if function.__module__ == __name__ and not name.startswith("_"):
            print(f"Running plot {name}()...")
            function()
