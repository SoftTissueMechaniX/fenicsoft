#!/usr/bin/env python3
r"""Figure (version of 2026-12-11): distribution of the current cell directions in the central region of interest.

Same projection, colour scale and data as ``fig_orientation_sphere.py``, restricted after the review of the draft to
the central 130 x 130 um region of interest (whole thickness) of the three configurations, in the order free disc -
pillars - held disc, so that the three columns sample the same region (the region imaged by Mostert et al. 2026).
The whole-gel version remains ``fig_orientation_sphere.py``.

Rows: 2 min after the activation, 48 h (end of stage A), 96 h (48 h after the release for the pillars).
Data: ``fibre_current`` of the HDF5 files; ROI of the discs cached in ``cache/sphere_roi_<fmax>.npz``, ROI of the
pillars read from ``cache/sphere_<fmax>.npz``. Usage: ``python3 fig_orientation_sphere_roi.py [--fmax 80]``.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
import matplotlib.pyplot as plt  # noqa: E402
from mostert2026_constraints.figures import common as c  # noqa: E402
from mostert2026_constraints.figures import fig_orientation_sphere as sph  # noqa: E402

COLS = (("free", "free disc"), ("pillars_roi", "pillars"), ("held", "held disc"))


def build_discs(fmax: int) -> Dict[str, c.Array]:
	"""Directions and weights of the discs in their central ROI at the three times of ``sph.ROWS``."""
	out = {}
	for case in ("free", "held"):
		r = c.Results(case, fmax)
		for row, (_, time_s) in enumerate(sph.ROWS):
			i = r.frame(time_s)
			out[f"{case}_{row}_f"] = c.unit(r.field("fibre_current", i)[r.roi])
			out[f"{case}_{row}_w"] = r.volumes[r.roi]
			out[f"{case}_{row}_t"] = np.array(r.times[i])
	return out


def main(fmax: int) -> None:
	"""Draw the grid of equal-area projections (``out/fig_orientation_sphere_roi``)."""
	data = dict(c.cached(f"sphere_roi_{fmax:03d}", lambda: build_discs(fmax)))
	whole = c.cached(f"sphere_{fmax:03d}", lambda: sph.build(fmax))
	data.update({k: v for k, v in whole.items() if k.startswith("pillars_roi_")})
	from matplotlib.colors import BoundaryNorm, ListedColormap

	edges = np.concatenate([[0.0], np.arange(0.125, sph.VMAX, 0.25), [sph.VMAX]])
	centres = 0.5 * (edges[1:] + edges[:-1])
	cmap = ListedColormap([sph.CMAP(x / sph.VMAX) for x in centres])
	norm = BoundaryNorm(edges, len(centres))
	fig, axes = plt.subplots(len(sph.ROWS), len(COLS), figsize=(5.0, 5.4), gridspec_kw={"wspace": 0.05, "hspace": 0.32})
	image = None
	for j, (col, title) in enumerate(COLS):
		for i, (label, _) in enumerate(sph.ROWS):
			f, w = data[f"{col}_{i}_f"], data[f"{col}_{i}_w"]
			ax = axes[i, j]
			image = sph.draw(ax, f, w, 12, norm, cmap)
			order = c.order_parameters(f, w)
			ai, _ = c.anisotropy_index(f, w)
			ax.set_title(rf"$S_z={order[2]:+.2f}$, AI$={ai:.2f}$", fontsize=6.3, pad=1)
			print(f"{col:12s} {label:6s} n={len(w):5d} S_z={order[2]:+.3f} AI={ai:.3f}")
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
	fig.text(
		0.47,
		0.965,
		r"central region of interest, 130 $\times$ 130 $\mu$m$^2$, whole thickness",
		ha="center",
		fontsize=6.5,
		color=c.MUTED,
	)
	if image is None:
		raise ValueError("No panel drawn.")
	bar = fig.colorbar(
		image, ax=axes.ravel().tolist(), fraction=0.035, pad=0.03, ticks=[0, 0.5, 1, 1.5, 2, 2.5, 3], extend="max"
	)
	bar.set_label("density / isotropic density")
	c.set_outline_width(bar, 0.4)
	c.save(fig, "fig_orientation_sphere_roi")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
