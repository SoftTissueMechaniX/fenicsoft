#!/usr/bin/env python3
r"""Figure: what happens around the pillars. Thickness-averaged fields of the microtissue, reference f_max.

Top row: end of stage A (48 h, twelve pillars). Bottom row: core patch 48 h after the release.
Columns: (1) volume ratio J; (2) tension of the series element T_e; (3) mean tilt of the cells out of the plane,
:math:`\langle\arcsin|f_z|\rangle` (0 = in the plane, 32.7 deg = isotropic); (4) local in-plane alignment
:math:`|\langle e^{2 i\psi}\rangle|` (the anisotropy
index computed bin by bin) with its mean direction as a black tick. Discrete colour scales (at most 13 levels, steps
0.02 for J, 5 kPa, 4 deg, 0.1; colour-blind safe: viridis, magma, cividis, Greens), so that the colour steps act as
isolines.
Thickness average with PyVista (common.column_average), as the other field maps: the element fields are sampled
at the centre of each 12.5 um pixel every 2.5 um through the gel, on the reference configuration, and each column is
averaged. Grey discs: pillar shafts. ``build_binned`` keeps the former average (elements binned on their reference
centroid, weighted by their volume), used by fig_pillar_fields_pyvista.py for the comparison.

Data: HDF5 files (cached in ``cache/pillar_fields_<fmax>.npz``). Usage: ``python3 fig_pillar_fields.py [--fmax 80]``.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

BIN = 12.5e-6
L, M, S, RP = 875.0, 110.0, 218.33, 37.5
PILLARS_A = [
	(M, M),
	(M, M + S),
	(M, L - M - S),
	(M, L - M),
	(L - M, M),
	(L - M, M + S),
	(L - M, L - M - S),
	(L - M, L - M),
	(M + S, M),
	(L - M - S, M),
	(M + S, L - M),
	(L - M - S, L - M),
]
PILLARS_B = [(M + S, M), (L - M - S, M), (M + S, L - M), (L - M - S, L - M)]


def build_binned(fmax: int) -> Dict[str, c.Array]:
	"""Thickness averages by centroid binning (former method, kept for comparison).

	Args:
	    fmax: Level (kPa).

	Returns:
	    Binned maps per stage.
	"""
	out = {}
	edges = np.arange(0.0, 875e-6 + BIN, BIN)
	for case in ("pillars_A", "pillars_B"):
		r = c.Results(case, fmax)
		i = r.frame(c.T48)
		g = r.gel
		x, w = r.centroids[g], r.volumes[g]
		f = c.unit(r.field("fibre_current", i)[g])
		fields = {
			"J": r.field("jacobian", i)[g],
			"Te": r.field("tension_see", i)[g] / 1e3,
			"tilt": np.degrees(np.arcsin(np.abs(f[:, 2]))),
			"c2": np.cos(2 * np.arctan2(f[:, 1], f[:, 0])),
			"s2": np.sin(2 * np.arctan2(f[:, 1], f[:, 0])),
		}
		wsum, _, _ = np.histogram2d(x[:, 0], x[:, 1], bins=[edges, edges], weights=w)
		for k, v in fields.items():
			h, _, _ = np.histogram2d(x[:, 0], x[:, 1], bins=[edges, edges], weights=w * v)
			out[f"{case}_{k}"] = np.where(wsum > 0, h / np.maximum(wsum, 1e-30), np.nan).T
	out["edges"] = edges
	return out


def build(fmax: int) -> Dict[str, c.Array]:
	"""Thickness averages by PyVista column sampling (``common.column_average``) of J, T_e, tilt and alignment.

	Args:
	    fmax: Level (kPa).

	Returns:
	    Maps per stage and the pixel edges (cached).
	"""
	out = {}
	edges = np.arange(0.0, 875e-6 + BIN, BIN)
	centres = 0.5 * (edges[1:] + edges[:-1])
	for case in ("pillars_A", "pillars_B"):
		r = c.Results(case, fmax)
		i = r.frame(c.T48)
		g = r.gel
		f = c.unit(r.field("fibre_current", i)[g])
		psi = np.arctan2(f[:, 1], f[:, 0])
		avg = c.column_average(
			r,
			{
				"J": r.field("jacobian", i)[g],
				"Te": r.field("tension_see", i)[g] / 1e3,
				"tilt": np.degrees(np.arcsin(np.abs(f[:, 2]))),
				"c2": np.cos(2 * psi),
				"s2": np.sin(2 * psi),
			},
			centres,
			centres,
		)
		for k in ("J", "Te", "tilt", "c2", "s2"):
			out[f"{case}_{k}"] = avg[k]
	out["edges"] = edges
	return out


def main(fmax: int) -> None:
	"""Draw the field maps around the pillars (``out/fig_pillar_fields``).

	Args:
	    fmax: Level (kPa).
	"""
	data = c.cached(f"pillar_fields_pv_{fmax:03d}", lambda: build(fmax))
	e = data["edges"] * 1e6
	cols = (
		("J", r"$J$", "viridis", None),
		("Te", r"$T_e$ (kPa)", "magma", None),
		("tilt", r"tilt out of plane (deg)", "cividis", (0, 48)),
		("ai", r"local in-plane alignment", "Greens", (0, 1)),
	)
	fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), gridspec_kw={"wspace": 0.12, "hspace": 0.12})
	for row, (case, pillars, label) in enumerate(
		(("pillars_A", PILLARS_A, "A, 48 h"), ("pillars_B", PILLARS_B, "B, +48 h"))
	):
		for col, (key, title, cmap, lim) in enumerate(cols):
			ax = axes[row, col]
			if key == "ai":
				c2, s2 = data[f"{case}_c2"], data[f"{case}_s2"]
				img = np.hypot(c2, s2)
			else:
				img = data[f"{case}_{key}"]
			if lim is None:
				both = np.concatenate([data[f"pillars_A_{key}"].ravel(), data[f"pillars_B_{key}"].ravel()])
				lim = np.nanpercentile(both, [1, 99])
				st = {"J": 0.02, "Te": 5.0}[key]
				lim = (np.floor(lim[0] / st) * st, np.ceil(lim[1] / st) * st)
			step = {"J": 0.02, "Te": 5.0, "tilt": 4.0, "ai": 0.1}[key]
			nlev = int(round((lim[1] - lim[0]) / step))
			cmap_d, norm, bounds = c.discrete_scale(cmap, lim[0], lim[1], n=nlev)
			im = ax.pcolormesh(
				e, e, np.clip(img, lim[0], lim[1]), cmap=cmap_d, norm=norm, shading="flat", rasterized=True
			)
			if key == "ai":
				xc = 0.5 * (e[1:] + e[:-1])
				grid_x, grid_y = np.meshgrid(xc, xc)
				ang = 0.5 * np.arctan2(data[f"{case}_s2"], data[f"{case}_c2"])
				k = (slice(1, None, 3), slice(1, None, 3))
				ax.quiver(
					grid_x[k],
					grid_y[k],
					np.cos(ang)[k],
					np.sin(ang)[k],
					headwidth=0,
					headlength=0,
					headaxislength=0,
					pivot="middle",
					scale=40,
					width=0.004,
					color="black",
				)
			for px, py in pillars:
				ax.add_patch(Circle((px, py), RP, fc="#9a9a9a", ec="none"))
			ax.set_xlim(0, L)
			ax.set_ylim(0, L)
			ax.set_aspect("equal")
			ax.axis("off")
			if row == 0:
				ax.set_title(title, fontsize=7)
				bar = fig.colorbar(
					im, ax=axes[:, col].tolist(), orientation="horizontal", fraction=0.04, pad=0.03, aspect=18
				)
				c.set_outline_width(bar, 0.4)
				every = 3 if key == "J" else 2
				bar.set_ticks(list(bounds[::every]))
				bar.set_ticklabels([f"{b:g}" for b in np.round(bounds[::every], 3)])
			if col == 0:
				ax.text(-0.06, 0.5, label, transform=ax.transAxes, rotation=90, ha="right", va="center")
	c.save(fig, "fig_pillar_fields")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
