#!/usr/bin/env python3
r"""Check of Fig. 13: the PyVista column average (now used by fig_pillar_fields.py) against the former binning.

fig_pillar_fields.py averages each element field over a 12.5 um pixel by binning the elements on their reference
centroid, weighted by their volume (histogram). Here PyVista samples the same element fields (piecewise constant per
tetrahedron) at the nodes of a regular grid, 12.5 um in x and y and 2.5 um in z through the gel thickness, on the
reference configuration (``ImageData.sample``), then averages each vertical column of samples. Both give a
thickness average per pixel; they differ in the weights (centroid binning vs. length of each element along the
vertical lines) and at the boundaries (pillar shafts, free edges).

Rows: stage A (48 h) and core patch (+48 h), each with the binned map (as in Fig. 13), the PyVista map and their
difference. Same discrete scales as Fig. 13. Prints the mean absolute difference and the correlation per field.
Usage: ``python3 fig_pillar_fields_pyvista.py [--fmax 80] [--refresh]``.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402
from mostert2026_constraints.figures import fig_pillar_fields as f13  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

DZ = 2.5e-6
KEYS = ("J", "Te", "tilt", "ai")


def build(fmax: int) -> Dict[str, c.Array]:
	"""PyVista column averages of J, T_e, tilt and alignment on the pixels of Fig. 13 (cached).

	Args:
	    fmax: Level (kPa).

	Returns:
	    Maps per stage and field.
	"""
	import pyvista as pv

	out = {}
	xc = 0.5 * (np.arange(0.0, 875e-6, f13.BIN) + np.arange(f13.BIN, 875e-6 + f13.BIN, f13.BIN))
	for case in ("pillars_A", "pillars_B"):
		r = c.Results(case, fmax)
		i = r.frame(c.T48)
		g = r.gel
		cells = r.cells[g]
		grid = pv.UnstructuredGrid(
			np.hstack([np.full((len(cells), 1), 4), cells]).ravel(),
			np.full(len(cells), pv.CellType.TETRA, dtype=np.uint8),
			r.points,
		)
		f = c.unit(r.field("fibre_current", i)[g])
		psi = np.arctan2(f[:, 1], f[:, 0])
		grid.cell_data["J"] = r.field("jacobian", i)[g]
		grid.cell_data["Te"] = r.field("tension_see", i)[g] / 1e3
		grid.cell_data["tilt"] = np.degrees(np.arcsin(np.abs(f[:, 2])))
		grid.cell_data["c2"] = np.cos(2 * psi)
		grid.cell_data["s2"] = np.sin(2 * psi)
		zg = r.points[np.unique(cells), 2]
		z = np.arange(zg.min() + 0.5 * DZ, zg.max(), DZ)
		img = pv.ImageData(
			dimensions=(len(xc), len(xc), len(z)), spacing=(f13.BIN, f13.BIN, DZ), origin=(xc[0], xc[0], z[0])
		)
		s = img.sample(grid)
		valid = s["vtkValidPointMask"].reshape(len(z), len(xc), len(xc)).astype(bool)  # (z, y, x)
		for k in ("J", "Te", "tilt", "c2", "s2"):
			v = np.where(valid, s[k].reshape(len(z), len(xc), len(xc)), np.nan)
			with np.errstate(all="ignore"):
				out[f"{case}_{k}"] = np.nanmean(v, axis=0)  # rows = y, columns = x, as in fig_pillar_fields
		out[f"{case}_n"] = valid.sum(axis=0)
	return out


def main(fmax: int) -> None:
	"""Draw binned vs PyVista maps and their difference, print the statistics (``out/fig_pillar_fields_pyvista``).

	Args:
	    fmax: Level (kPa).
	"""
	ref = c.cached(f"pillar_fields_{fmax:03d}", lambda: f13.build_binned(fmax))
	pvd = c.cached(f"pillar_fields_pv_{fmax:03d}", lambda: f13.build(fmax))
	e = ref["edges"] * 1e6
	lims = {"J": (0.7, 0.96), "Te": (30, 70), "tilt": (0, 48), "ai": (0, 1)}
	steps = {"J": 0.02, "Te": 5.0, "tilt": 4.0, "ai": 0.1}
	dlim = {"J": 0.02, "Te": 5.0, "tilt": 8.0, "ai": 0.2}
	cmaps = {"J": "viridis", "Te": "magma", "tilt": "cividis", "ai": "Greens"}
	titles = {"J": r"$J$", "Te": r"$T_e$ (kPa)", "tilt": "tilt (deg)", "ai": "local alignment"}

	def get(d: Dict[str, c.Array], case: str, k: str) -> c.Array:
		return np.hypot(d[f"{case}_c2"], d[f"{case}_s2"]) if k == "ai" else d[f"{case}_{k}"]

	rows = [("pillars_A", "A, 48 h", f13.PILLARS_A), ("pillars_B", "B, +48 h", f13.PILLARS_B)]
	fig, axes = plt.subplots(6, 4, figsize=(7.2, 10.2), gridspec_kw={"wspace": 0.1, "hspace": 0.16})
	for rr, (case, lab, pillars) in enumerate(rows):
		for col, k in enumerate(KEYS):
			a, b = get(ref, case, k), get(pvd, case, k)
			both = np.isfinite(a) & np.isfinite(b)
			mad = np.mean(np.abs(a - b)[both])
			cor = np.corrcoef(a[both], b[both])[0, 1]
			print(
				f"{case} {k}: mean |binned - pyvista| = {mad:.3g}, "
				f"mean (binned - pyvista) = {np.mean((a - b)[both]):.3g}, "
				f"means {np.mean(a[both]):.3g} / {np.mean(b[both]):.3g}, correlation {cor:.3f}, "
				f"pixels only in binned {np.sum(np.isfinite(a) & ~np.isfinite(b))}, only in pyvista "
				f"{np.sum(~np.isfinite(a) & np.isfinite(b))}"
			)
			nlev = int(round((lims[k][1] - lims[k][0]) / steps[k]))
			cm, norm, _ = c.discrete_scale(cmaps[k], *lims[k], n=nlev)
			dcm, dnorm, _ = c.discrete_scale("RdBu_r", -dlim[k], dlim[k], n=8)
			for j, (img, cmap_, norm_, name) in enumerate(
				(
					(a, cm, norm, "binned (former)"),
					(b, cm, norm, "PyVista (Fig. 13)"),
					(a - b, dcm, dnorm, "difference"),
				)
			):
				ax = axes[3 * rr + j, col]
				lo, hi = (norm_.vmin, norm_.vmax)
				im = ax.pcolormesh(e, e, np.clip(img, lo, hi), cmap=cmap_, norm=norm_, shading="flat", rasterized=True)
				for px, py in pillars:
					ax.add_patch(Circle((px, py), f13.RP, fc="none", ec="#555555", lw=0.4))
				ax.set_xlim(0, 875)
				ax.set_ylim(0, 875)
				ax.set_aspect("equal")
				ax.axis("off")
				if 3 * rr + j == 0:
					ax.set_title(titles[k], fontsize=7)
				if col == 0:
					ax.text(
						-0.06,
						0.5,
						f"{lab}\n{name}",
						transform=ax.transAxes,
						rotation=90,
						ha="right",
						va="center",
						fontsize=6,
					)
				if j == 2:
					ax.text(
						0.02,
						0.02,
						f"mean |diff| {mad:.2g}\nr = {cor:.3f}",
						transform=ax.transAxes,
						fontsize=5,
						va="bottom",
					)
				if rr == 1 and j >= 1 and col == 3:
					bar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
					bar.ax.tick_params(labelsize=5)
	c.save(fig, "fig_pillar_fields_pyvista")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
