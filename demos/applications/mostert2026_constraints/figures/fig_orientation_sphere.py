#!/usr/bin/env python3
r"""Figure: distribution of the current cell directions on the unit sphere, equal-area projection.

Each element contributes its current direction :math:`\mathbf f = \mathbf F\mathbf f_0/\|\mathbf F\mathbf f_0\|`,
weighted by its reference volume. The axis :math:`\pm\mathbf f` is
mapped onto the unit disc by the Lambert azimuthal equal-area projection seen from +z (``common.lambert``):
centre = cells along the thickness z, rim = cells in the plane xy, dotted circle = 45 deg out of the plane. The map
preserves areas, so the colour (density of directions divided by the density of an isotropic set, linear scale
0-3 in discrete classes of width 0.25, the white class [0.875, 1.125] centred on 1, saturated above 3, colour-blind-safe
RdBu) is 1 everywhere for an isotropic population, > 1 where directions accumulate and < 1 where they are depleted.

Columns: free disc, held disc, microtissue on pillars (whole gel; core patch in stage B), and the 130 x 130 um central
region of interest of the microtissue (the region imaged by Mostert et al.). Rows: 2 min after the activation,
48 h (end of stage A), 96 h (48 h after the release). Above each disc: order parameters S_z and the in-plane
anisotropy index AI of the same population.

Data: ``fibre_current`` of the HDF5 files (cached in ``cache/sphere_<fmax>.npz``).
Usage: ``python3 fig_orientation_sphere.py [--fmax 80] [--refresh]``.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROWS = (("2 min", 120.0), ("48 h", c.T48), ("96 h", 2 * c.T48))
COLS = (
	("free", "free disc"),
	("held", "held disc"),
	("pillars", "pillars, whole gel"),
	("pillars_roi", "pillars, central ROI"),
)
VMAX = 3.0
"""Upper bound of the linear colour scale (density ratio); larger values saturate."""
CMAP = LinearSegmentedColormap.from_list(
	"density",
	[(0.0, "#2166ac"), (0.5 / VMAX, "#92c5de"), (1.0 / VMAX, "#f7f7f7"), (1.75 / VMAX, "#f4a582"), (1.0, "#b2182b")],
)
"""Linear map of the density ratio on [0, VMAX], white at 1 (isotropic); ColorBrewer RdBu colours (colour-blind
safe)."""
"""Discrete levels of the colour scale: classes of width 0.25 centred on 0.25 k, so that one class, [0.875, 1.125],
is centred on the isotropic density (white)."""


def source(col: str, time_s: float):
	"""(case, time in the run, mask name) of one panel."""
	if col in ("free", "held"):
		return col, time_s, "gel"
	mask = "roi" if col == "pillars_roi" else "gel"
	return ("pillars_A", time_s, mask) if time_s <= c.T48 else ("pillars_B", time_s - c.T48, mask)


def build(fmax: int) -> Dict[str, c.Array]:
	"""Current cell directions and weights of every panel (column case, row time), cached.

	Args:
	    fmax: Level (kPa).

	Returns:
	    ``<col>_<row>_f`` (unit vectors), ``<col>_<row>_w`` (volume weights), ``<col>_<row>_t`` (time, s).
	"""
	out = {}
	readers = {}
	for col, _ in COLS:
		for row, (_, time_s) in enumerate(ROWS):
			case, t, mask = source(col, time_s)
			r = readers.setdefault(case, c.Results(case, fmax))
			i = r.frame(t)
			sel = getattr(r, mask)
			out[f"{col}_{row}_f"] = c.unit(r.field("fibre_current", i)[sel])
			out[f"{col}_{row}_w"] = r.volumes[sel]
			out[f"{col}_{row}_t"] = np.array(r.times[i])
	return out


def draw(ax: Any, f: c.Array, w: c.Array, bins: int, norm: Any, cmap: Any) -> Any:
	"""Draw the equal-area density map of the directions ``f`` (weights ``w``) on ``ax``.

	Args:
	    ax: Axes.
	    f: Unit directions, shape (n, 3).
	    w: Weights, shape (n,).
	    bins: Bins per axis of the projection square.
	    norm: Colour normalisation of the density ratio.
	    cmap: Discrete colour map of the density ratio.

	Returns:
	    The image artist.
	"""
	xy = c.lambert(f)
	edges = np.linspace(-1.0, 1.0, bins + 1)
	sub = 0.5 * (np.linspace(-1, 1, 16 * bins + 1)[1:] + np.linspace(-1, 1, 16 * bins + 1)[:-1])
	cover = ((sub[None, :] ** 2 + sub[:, None] ** 2) <= 1.0).reshape(bins, 16, bins, 16).mean(axis=(1, 3))
	area = (edges[1] - edges[0]) ** 2 * np.maximum(cover, 0.25)
	hist, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=bins, range=[[-1, 1], [-1, 1]], weights=w / w.sum())
	ratio = np.ma.masked_where(cover < 0.25, np.maximum(hist, 1e-4) * np.pi / area)
	image = ax.pcolormesh(edges, edges, ratio, cmap=cmap, norm=norm, shading="flat", rasterized=True)
	from matplotlib.patches import Circle

	clip = Circle((0, 0), 1.0, transform=ax.transData)
	image.set_clip_path(clip)
	s = np.linspace(0, 2 * np.pi, 361)
	ax.plot(np.cos(s), np.sin(s), color=c.INK, lw=0.7)
	ring = np.sqrt(1.0 - np.sin(np.radians(45.0)))
	ax.plot(ring * np.cos(s), ring * np.sin(s), color=c.MUTED, lw=0.5, ls=":")
	ax.plot([-1, 1], [0, 0], color=c.MUTED, lw=0.4, ls=":")
	ax.plot([0, 0], [-1, 1], color=c.MUTED, lw=0.4, ls=":")
	ax.text(1.04, 0, "x", va="center", fontsize=6, color=c.MUTED)
	ax.text(0, 1.04, "y", ha="center", va="bottom", fontsize=6, color=c.MUTED)
	ax.text(0.05, -0.05, "z", ha="left", va="top", fontsize=6, color=c.INK)
	ax.set_aspect("equal")
	ax.set_xlim(-1.12, 1.15)
	ax.set_ylim(-1.12, 1.15)
	ax.axis("off")
	return image


def main(fmax: int) -> None:
	"""Draw the grid of equal-area projections (``out/fig_orientation_sphere``).

	Args:
	    fmax: Level (kPa).
	"""
	data = c.cached(f"sphere_{fmax:03d}", lambda: build(fmax))
	from matplotlib.colors import BoundaryNorm, ListedColormap

	edges = np.concatenate([[0.0], np.arange(0.125, VMAX, 0.25), [VMAX]])  # one class [0.875, 1.125] centred on 1
	centres = 0.5 * (edges[1:] + edges[:-1])
	cmap = ListedColormap([CMAP(x / VMAX) for x in centres])
	norm = BoundaryNorm(edges, len(centres))
	fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(6.6, 5.4), gridspec_kw={"wspace": 0.05, "hspace": 0.32})
	image = None
	for j, (col, title) in enumerate(COLS):
		for i, (label, _) in enumerate(ROWS):
			f, w = data[f"{col}_{i}_f"], data[f"{col}_{i}_w"]
			ax = axes[i, j]
			image = draw(ax, f, w, 12 if col == "pillars_roi" else 24, norm, cmap)
			order = c.order_parameters(f, w)
			ai, _ = c.anisotropy_index(f, w)
			ax.set_title(rf"$S_z={order[2]:+.2f}$, AI$={ai:.2f}$", fontsize=6.3, pad=1)
			if i == 0:
				ax.text(0.5, 1.28, title, transform=ax.transAxes, ha="center", fontweight="bold", fontsize=7)
			if j == 0:
				ax.text(
					-0.12,
					0.5,
					label + ("\n(stage A)" if label == "48 h" else "\n(B, +48 h)" if label == "96 h" else ""),
					transform=ax.transAxes,
					ha="right",
					va="center",
					fontsize=7,
				)
	if image is None:
		raise ValueError("No panel drawn.")
	bar = fig.colorbar(
		image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02, ticks=[0, 0.5, 1, 1.5, 2, 2.5, 3], extend="max"
	)
	bar.set_label("density / isotropic density")
	c.set_outline_width(bar, 0.4)
	c.save(fig, "fig_orientation_sphere")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
