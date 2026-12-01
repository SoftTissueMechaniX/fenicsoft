#!/usr/bin/env python3
r"""Figure: pore pressure through the thickness of the two discs during the activation (consolidation).

* (a) Held disc (impermeable bottom, drained top): pressure on the axis vs height :math:`z/H` at several times of
  the activation ramp (0-10 s) and after it. Dashed: the parabola :math:`p_b (1 - (z/H)^2)` of one-dimensional
  consolidation under a steady loading rate with a drained top and an impermeable bottom (Terzaghi), scaled on the
  bottom value.
* (b) Free disc (drained on both faces): same; dashed: the parabola :math:`4 p_m (z/H)(1 - z/H)`, drained on both
  faces.
* (c) Pressure at the bottom of the held disc and at mid-height of the free disc vs time.

Colours: time, blue (early) to red (late), the palette of the other ordered series.
Values: pressure interpolated (P1, linear in each tetrahedron, PyVista) at 21 equally spaced heights on seven
vertical lines within 30 um of the axis, averaged over the lines. Reference f_max.

Data: ``pressure_si`` of the HDF5 files (cached in ``cache/pressure_<fmax>.npz``).
Usage: ``python3 fig_pressure_profiles.py [--fmax 80] [--refresh]``.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

TIMES = (0.4, 1.0, 2.0, 5.0, 10.0, 11.0, 12.0)
AXIS_RADIUS = 30e-6


N_HEIGHTS = 21
"""Equally spaced heights at which the pressure is sampled (P1 interpolation in the tetrahedra)."""
LINES = ((0.0, 0.0), (15e-6, 0.0), (-15e-6, 0.0), (0.0, 15e-6), (0.0, -15e-6), (21e-6, 21e-6), (-21e-6, -21e-6))
"""Vertical lines near the axis (offsets from the centre, m) over which the profile is averaged."""


def sample_profile(grid: Any, centre: c.Array, height: float, values: c.Array) -> Tuple[c.Array, c.Array]:
	"""Mean over LINES of the pressure sampled at N_HEIGHTS equally spaced heights (PyVista, linear interpolation)."""
	grid.point_data["p"] = values
	z = np.linspace(0.0, height, N_HEIGHTS)
	prof = []
	for dx, dy in LINES:
		pts = np.c_[np.full(N_HEIGHTS, centre[0] + dx), np.full(N_HEIGHTS, centre[1] + dy), z]
		res = __import__("pyvista").PolyData(pts).sample(grid)
		prof.append(np.where(res["vtkValidPointMask"] > 0, res["p"], np.nan))
	return z / height, np.nanmean(prof, axis=0)


def build(fmax: int) -> Dict[str, c.Array]:
	"""Pore-pressure profiles on the axis during the activation, held and free disc (cached).

	Args:
	    fmax: Level (kPa).

	Returns:
	    ``<case>_z``, ``<case>_p``, ``<case>_t`` per case.
	"""
	import pyvista as pv

	out = {}
	for case in ("held", "free"):
		r = c.Results(case, fmax)
		cells = np.hstack([np.full((len(r.cells), 1), 4), r.cells]).ravel()
		grid = pv.UnstructuredGrid(cells, np.full(len(r.cells), pv.CellType.TETRA, dtype=np.uint8), r.points)
		height = r.points[:, 2].max()
		centre = r.centre_xy
		prof, times = [], []
		zr = np.linspace(0.0, 1.0, N_HEIGHTS)  # z / H of the samples (sample_profile)
		for t in TIMES:
			i = r.frame(t)
			zr, pz = sample_profile(grid, centre, height, r.field("pressure_si", i))
			prof.append(pz)
			times.append(r.times[i])
		early = np.flatnonzero(r.times <= 30.0)
		bottom, mid = [], []
		for i in early:
			_, pz = sample_profile(grid, centre, height, r.field("pressure_si", i))
			bottom.append(pz[0])
			mid.append(pz[N_HEIGHTS // 2])
		out[f"{case}_z"], out[f"{case}_p"], out[f"{case}_t"] = zr, np.array(prof), np.array(times)
		out[f"{case}_tt"], out[f"{case}_pb"], out[f"{case}_pm"] = r.times[early], np.array(bottom), np.array(mid)
	return out


def main(fmax: int) -> None:
	"""Draw the pressure profiles and the Terzaghi-like comparison (``out/fig_pressure_profiles``).

	Args:
	    fmax: Level (kPa).
	"""
	d = c.cached(f"pressure_{fmax:03d}", lambda: build(fmax))
	fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.4, "width_ratios": [1, 1, 1.2]})
	time_colors = c.blue_red(len(TIMES))
	zz = np.linspace(0, 1, 100)
	for ax, case, letter in ((axes[0], "held", "a"), (axes[1], "free", "b")):
		z, pressure = d[f"{case}_z"], d[f"{case}_p"]
		for k, t in enumerate(d[f"{case}_t"]):
			col = time_colors[k]
			ax.plot(pressure[k], z, "o-", ms=1.8, lw=1.0, color=col, label=f"{t:.1f} s")
			if case == "held":
				ref = pressure[k][0] * (1 - zz**2)
			else:
				ref = pressure[k][np.argmin(np.abs(z - 0.5))] * 4 * zz * (1 - zz)
			ax.plot(ref, zz, color=col, lw=0.6, ls=(0, (3, 2)))
		ax.set_ylim(0, 1)
		ax.set_xlim(left=0)
		ax.set_xlabel("pore pressure on the axis (Pa)")
		ax.set_ylabel(r"height $z/H$")
		ax.set_title(
			"held disc (bottom impermeable)" if case == "held" else "free disc (both faces drained)", fontsize=6.5
		)
		c.panel_label(ax, letter, x=-0.3)
	h, labels = axes[0].get_legend_handles_labels()
	fig.legend(
		h,
		labels,
		loc="upper center",
		ncol=len(labels),
		fontsize=6,
		title="time since the activation",
		title_fontsize=6,
		frameon=False,
		bbox_to_anchor=(0.36, -0.02),
		handlelength=1.6,
		columnspacing=1.0,
	)
	ax = axes[2]
	ax.plot(d["held_tt"], d["held_pb"], color=c.CASE_COLORS["held"], label="held disc, bottom")
	ax.plot(d["free_tt"], d["free_pm"], color=c.CASE_COLORS["free"], label="free disc, mid-height")
	ax.axvspan(0, 10, color=c.GRID, alpha=0.5, lw=0)
	ax.text(
		5,
		0.03,
		"activation ramp",
		transform=ax.get_xaxis_transform(),
		ha="center",
		va="bottom",
		fontsize=6,
		color=c.MUTED,
	)
	ax.set_xlim(0, 20)
	ax.set_ylim(bottom=0)
	ax.set_xlabel("time since the activation (s)")
	ax.set_ylabel("pore pressure (Pa)")
	ax.legend(loc="upper right", fontsize=6)
	c.panel_label(ax, "c")
	c.save(fig, "fig_pressure_profiles")
	for case in ("held", "free"):
		print(case, "z/H", d[f"{case}_z"], "p(1 s)", np.round(d[f"{case}_p"][1], 2))


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
