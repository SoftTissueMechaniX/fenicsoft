#!/usr/bin/env python3
r"""Appendix figures: displacement and pore-pressure fields of every configuration, top view and 3D view.

Two figures, one row per configuration (free disc, held disc, microtissue at the end of stage A, core patch 48 h after
the release), reference f_max:

* ``fig_appendix_displacement_discs`` (free and held discs) and ``fig_appendix_displacement_pillars`` (microtissue):
  end of the activation ramp (10 s, before the reorganisation of the cells) and final state (96 h for the discs,
  48 h for stage A, +48 h for stage B). Left: top view of the in-plane displacement
  :math:`\|\mathbf u_{xy}\|` of the thickness-averaged displacement (PyVista sampling, common.column_average:
  pixels of 10 um, samples every 2.5 um through the gel, reference configuration), with arrows of the mean in-plane
  displacement (omitted for the held disc, where :math:`\|\mathbf u_{xy}\| < 1` um). Middle: out-of-plane displacement
  :math:`u_z` of the top face
  (one colour per boundary triangle), which shows the warping of the surface. Right: 3D view of the deformed half
  model, crinkle clip (whole elements whose centroid lies at y <= y_centre), mesh edges shown, true aspect ratio,
  coloured by :math:`\|\mathbf u\|` (3D norm).
* ``fig_appendix_pressure``: time of the largest pressure, 1 s after the start of the activation for the discs and
  stage A, 5 s after the start of the release (end of the release ramp) for stage B. Left: top view of the pore
  pressure averaged through the thickness (same PyVista sampling, pixels of 20 um). Right: same 3D crinkle-clipped half
  view with mesh edges, true aspect ratio, coloured by p.

Discrete colour scales (at most 12 levels, blue-yellow-red RdYlBu), one colour bar per panel; in the displacement
figures the rows of the same configuration (free disc, held disc, microtissue A and B) share their scales;
the dashed line on the top views is the cut plane y = y_c of the 3D views. Pillars in grey.
Data: HDF5 files (no cache: one frame per panel). Usage: ``python3 fig_appendix_fields.py [--fmax 80]``.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

PIXEL = 10e-6
PIXEL_P = 20e-6
Z_SCALE = 1.0  # true aspect ratio
ROWS = {
	"displacement_discs": (
		("free", 10.0, "free disc, 10 s (end of the ramp)"),
		("free", 2 * c.T48, "free disc, 96 h"),
		("held", 10.0, "held disc, 10 s (end of the ramp)"),
		("held", 2 * c.T48, "held disc, 96 h"),
	),
	"displacement_pillars": (
		("pillars_A", 10.0, "pillars, 10 s (end of the ramp)"),
		("pillars_A", c.T48, "pillars, end of stage A (48 h)"),
		("pillars_B", c.T48, "core patch, +48 h"),
	),
	"pressure": (
		("free", 1.0, "free disc, 1 s"),
		("held", 1.0, "held disc, 1 s"),
		("pillars_A", 1.2, "pillars, stage A, 1.2 s"),
		("pillars_B", 5.0, "core patch, 5 s after the release"),
	),
}
STEPS = (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0)


def nice_scale(vmax: float, n_max: int = 12) -> Tuple[float, int]:
	"""Upper bound and step of a discrete scale [0, top] with at most n_max levels."""
	for step in STEPS:
		n = int(np.ceil(vmax / step))
		if n <= n_max:
			return n * step, n
	return vmax, n_max


def nice_range(vmin: float, vmax: float, n_max: int = 12) -> Tuple[float, float, int]:
	"""Bounds and number of levels of a discrete scale covering [vmin, vmax] with a round step."""
	for step in STEPS:
		lo, hi = np.floor(vmin / step) * step, np.ceil(vmax / step) * step
		n = int(round((hi - lo) / step))
		if n <= n_max:
			return float(lo), float(hi), max(n, 1)
	return vmin, vmax, n_max


def top_face(r: c.Results) -> c.Array:
	"""Boundary triangles of the top face of the gel (z = max of the gel), reference configuration."""
	faces, owner = c.boundary_faces(r.cells)
	zmax = r.points[np.unique(r.cells[r.gel])][:, 2].max()
	return faces[r.gel[owner] & np.all(r.points[faces][:, :, 2] > zmax - 1e-7, axis=1)]


SCALE_GROUP = {"free": "free", "held": "held", "pillars_A": "pillars", "pillars_B": "pillars"}
Scales = Dict[str, Tuple[Tuple[float, int], Tuple[float, float, int]]]
"""Configuration -> ((top, levels) of the displacement scale, (lo, hi, levels) of the top-face u_z scale)."""
"""Rows of the same configuration share their colour scales, so that the instants can be compared."""


def shared_scales(rows: Sequence[Tuple[str, float, str]], fmax: int) -> Scales:
	r"""Shared colour scales per configuration, over all its rows.

	Args:
	    rows: ``(case, time, title)`` of the figure.
	    fmax: Level (kPa).

	Returns:
	    Configuration -> ((top, n) of the :math:`\|\mathbf u\|` scale, (lo, hi, n) of the top-face :math:`u_z` scale).
	"""
	umax, zlo, zhi = {}, {}, {}
	for case, t, _ in rows:
		g = SCALE_GROUP[case]
		r = c.Results(case, fmax)
		u = r.field("displacement_si", r.frame(t)) * 1e6
		umax[g] = max(umax.get(g, 0.0), np.nanmax(np.linalg.norm(u[np.unique(r.cells[r.gel])], axis=1)))
		vz = u[top_face(r), 2].mean(axis=1)
		zlo[g] = min(zlo.get(g, np.inf), np.percentile(vz, 0.5))
		zhi[g] = max(zhi.get(g, -np.inf), np.percentile(vz, 99.5))
	return {g: (nice_scale(umax[g]), nice_range(zlo[g], zhi[g], n_max=10)) for g in umax}


def top_face_map(
	fig: Any,
	ax: Any,
	r: c.Results,
	values_node: c.Array,
	cmap_name: str,
	label: str,
	zscale: Optional[Tuple[float, float, int]] = None,
) -> c.Array:
	"""Values on the top face of the gel (z = max of the gel), on the reference configuration, one colour per face.

	Returns:
	    The value of each top-face triangle (mean of its nodes).
	"""
	from matplotlib.tri import Triangulation

	f = top_face(r)
	xy = (r.points[:, :2] - r.centre_xy) * 1e6
	vals = values_node[f].mean(axis=1)
	lo, hi, n = zscale if zscale else nice_range(np.percentile(vals, 0.5), np.percentile(vals, 99.5), n_max=8)
	cmap, norm, bounds = c.discrete_scale(cmap_name, lo, hi, n=n)
	ax.tripcolor(
		Triangulation(xy[:, 0], xy[:, 1], f),
		facecolors=np.clip(vals, lo, hi),
		cmap=cmap,
		norm=norm,
		edgecolors="none",
		rasterized=True,
	)
	bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.046, pad=0.03)
	every = 2 if n > 6 else 1
	bar.set_ticks(bounds[::every])  # main colour bar (map and 3D)
	bar.set_ticklabels([f"{b:g}" for b in np.round(bounds[::every], 3)])
	bar.ax.tick_params(labelsize=5.5)
	bar.set_label(label, fontsize=6)
	c.set_outline_width(bar, 0.4)
	ax.set_aspect("equal")
	ax.set_xlim(-500, 500)
	ax.set_ylim(-500, 500)
	ax.set_xticks([-400, 0, 400])
	ax.set_yticks([])
	ax.tick_params(labelsize=5.5)
	ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=6)
	ax.axhline(0.0, color="white", lw=1.6)
	ax.axhline(0.0, color=c.INK, lw=0.8, ls=(0, (4, 2)))
	return vals


def row(
	fig: Any,
	gs_row: Any,
	case: str,
	t: float,
	title: str,
	kind: str,
	fmax: int,
	scales: Optional[Scales] = None,
) -> None:
	"""Draw one row: thickness-averaged top view and 3D half view of one field of one case at time ``t``.

	Args:
	    fig: Figure.
	    gs_row: Grid-spec row (one cell per panel).
	    case: Key of ``common.RUNS``.
	    t: Time (s) of the frame.
	    title: Row title.
	    kind: ``displacement*`` or ``pressure``.
	    fmax: Level (kPa).
	    scales: Shared colour scales, ``SCALE_GROUP[case]`` -> ((top, levels), z scale); else from the data.
	"""
	kind = "displacement" if kind.startswith("displacement") else kind
	r = c.Results(case, fmax)
	i = r.frame(t)
	u = r.field("displacement_si", i)
	gel = r.gel
	if kind == "displacement":
		node_val = np.linalg.norm(u, axis=1) * 1e6
		label = r"$|u_{xy}|$ ($\mu$m)"
		label3 = r"$|u|$ ($\mu$m)"
		cmap_name = "blue_red"
	else:
		node_val = r.field("pressure_si", i)
		label = "pore pressure $p$ (Pa)"
		label3 = "$p$ (Pa)"
		cmap_name = "blue_red"
	if scales:
		(top, n), zscale = scales[SCALE_GROUP[case]]
	else:
		top, n = nice_scale(max(np.nanmax(node_val[np.unique(r.cells[gel])]), 1e-9))
		zscale = None
	cmap, norm, bounds = c.discrete_scale(cmap_name, 0.0, top, n=n)

	# --- top view, thickness-averaged
	ax = fig.add_subplot(gs_row[0])
	centre = r.centre_xy
	half = 0.5 * (
		r.points[r.cells[gel]].reshape(-1, 3)[:, :2].max(axis=0)
		- r.points[r.cells[gel]].reshape(-1, 3)[:, :2].min(axis=0)
	)
	px = PIXEL if kind == "displacement" else PIXEL_P
	ex = np.arange(-half[0], half[0] + px, px)
	ey = np.arange(-half[1], half[1] + px, px)
	cx, cy = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])
	if kind == "displacement":  # nodal displacement, linear in each element, averaged through the thickness
		avg = c.column_average(r, {"ux": u[:, 0] * 1e6, "uy": u[:, 1] * 1e6}, cx + centre[0], cy + centre[1])
		img = np.hypot(avg["ux"], avg["uy"])
	else:
		avg = c.column_average(r, {"p": node_val}, cx + centre[0], cy + centre[1])
		img = avg["p"]
	ax.pcolormesh(ex * 1e6, ey * 1e6, np.clip(img, 0, top), cmap=cmap, norm=norm, shading="flat", rasterized=True)
	if kind == "displacement" and np.nanmedian(img) > 1.0:  # no arrows when the in-plane motion is below 1 um
		k = 6  # one arrow per block of 6 x 6 pixels

		def block(a: c.Array) -> c.Array:
			ny, nx = (a.shape[0] // k) * k, (a.shape[1] // k) * k
			with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
				__import__("warnings").simplefilter("ignore", RuntimeWarning)
				return np.nanmean(a[:ny, :nx].reshape(ny // k, k, nx // k, k), axis=(1, 3))

		ux, uy = block(avg["ux"]), block(avg["uy"])
		grid_x, grid_y = np.meshgrid(
			(ex[0] + (np.arange(ux.shape[1]) + 0.5) * k * px) * 1e6,
			(ey[0] + (np.arange(ux.shape[0]) + 0.5) * k * px) * 1e6,
		)
		ax.quiver(grid_x, grid_y, ux, uy, color="black", scale=None, width=0.004, headwidth=3)
	if case.startswith("pillars"):
		pil = ~gel & (r.centroids[:, 2] < 50e-6)
		pc = r.centroids[pil, :2] - centre
		ax.scatter(pc[:, 0] * 1e6, pc[:, 1] * 1e6, s=0.2, color="#9a9a9a", lw=0, rasterized=True)
	ax.set_aspect("equal")
	ax.set_xlim(-500, 500)
	ax.set_ylim(-500, 500)
	ax.set_xticks([-400, 0, 400])
	ax.set_yticks([-400, 0, 400])
	ax.tick_params(labelsize=5.5)
	ax.axhline(0.0, color="white", lw=1.6)
	ax.axhline(0.0, color=c.INK, lw=0.8, ls=(0, (4, 2)))
	ax.text(
		-490,
		8,
		"cut plane",
		fontsize=5.5,
		color=c.INK,
		va="bottom",
		bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.8),
	)
	ax.set_title(title, fontsize=7, loc="left")
	ax.set_ylabel(r"$y$ ($\mu$m)", fontsize=6)
	ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=6)

	if kind == "displacement":
		axz = fig.add_subplot(gs_row[1])
		vals = top_face_map(fig, axz, r, u[:, 2] * 1e6, "blue_red", r"$u_z$, top face ($\mu$m)", zscale)
		axz.set_title(
			f"top face: $u_z$ spread {np.percentile(vals, 99) - np.percentile(vals, 1):.1f} $\\mu$m",
			fontsize=6,
			loc="left",
		)

	# --- 3D half view with PyVista: crinkle clip at y = y_c, mesh edges, true aspect ratio, deformed configuration
	ax3 = fig.add_subplot(gs_row[-1])
	png = c.CACHE / f"render_{kind}_{case}_{int(round(t))}s.png"
	image = c.render_pyvista(r, i, node_val, cmap, bounds, png)
	rows, cols = np.nonzero(image[:, :, 3] > 0)
	ax3.imshow(image[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1])
	ax3.axis("off")
	ax3.set_title(r"3D, half $y \leq y_c$ (crinkle clip)", fontsize=6, loc="left")
	bar3 = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax3, fraction=0.04, pad=0.02)
	bar3.set_label(label3, fontsize=6)
	every3 = 2 if n > 6 else 1
	bar3.set_ticks(bounds[::every3])
	bar3.set_ticklabels([f"{b:g}" for b in np.round(bounds[::every3], 3)])
	bar3.ax.tick_params(labelsize=5.5)
	c.set_outline_width(bar3, 0.4)
	bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.046, pad=0.03)
	bar.set_label(label, fontsize=6)
	every = 2 if n > 6 else 1
	bar.set_ticks(bounds[::every])
	bar.set_ticklabels([f"{b:g}" for b in np.round(bounds[::every], 3)])
	bar.ax.tick_params(labelsize=5.5)
	c.set_outline_width(bar, 0.4)
	print(f"{kind} {case} t={r.times[i]:.1f} s: max {np.nanmax(node_val[np.unique(r.cells[gel])]):.3g}")


def main(fmax: int) -> None:
	"""Draw the appendix figures (displacement and pore pressure of every case, ``out/fig_appendix_*``).

	Args:
	    fmax: Level (kPa).
	"""
	for kind, rows in ROWS.items():
		ncol = 3 if kind.startswith("displacement") else 2
		fig = plt.figure(figsize=(7.2, 2.1 * len(rows)))
		gs = fig.add_gridspec(
			len(rows), ncol, width_ratios=[1, 1, 1.4][-ncol:] if ncol == 3 else [1, 1.4], hspace=0.5, wspace=0.35
		)
		scales = shared_scales(rows, fmax) if kind.startswith("displacement") else None
		for k, (case, t, title) in enumerate(rows):
			row(fig, tuple(gs[k, j] for j in range(ncol)), case, t, title, kind, fmax, scales)
		c.save(fig, f"fig_appendix_{kind}")
		plt.close(fig)


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	main(parser.parse_args().fmax)
