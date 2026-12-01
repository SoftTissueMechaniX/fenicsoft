#!/usr/bin/env python3
r"""Figure: top views of the current cell directions (glyphs rendered with PyVista), reference f_max.

Each segment is one element (random subsample of 8 %), a 3D line of length 22 um through the deformed position of
its centroid along its current direction f, rendered with PyVista in an orthographic top view (as ParaView glyphs):
its projection has a length proportional to the norm of (f_x, f_y), so that a cell lying in the plane gives a full
segment and a cell along the thickness a dot. The deformed gel is drawn underneath in light grey (pushed below the
segments), the pillar lids (deformed) in grey above. Colour: in-plane angle
psi = atan2(f_y, f_x) in [0, 180) deg, in 12 classes of 15 deg (cyclic Okabe-Ito map, colour-blind safe). Grey: pillar
lids (deformed). Dashed square: central ROI.
Panels: (a) microtissue at the end of stage A (48 h), (b) core patch 48 h after the release, (c) free disc and
(d) held disc at 96 h. All at the same scale; the free disc is drawn in its deformed (compacted) state.

Data: HDF5 files (renders in ``cache/render_glyphs_<case>.png``). Usage: ``xvfb-run -a python3 fig_fibre_maps.py
[--fmax 80]`` (off-screen rendering; same random sample as before, seed 0).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

PANELS = (
	("pillars_A", c.T48, "(a) pillars, end of stage A (48 h)"),
	("pillars_B", c.T48, "(b) core patch, 48 h after the release"),
	("free", 2 * c.T48, "(c) free disc, 96 h"),
	("held", 2 * c.T48, "(d) held disc, 96 h"),
)
_AXIAL = LinearSegmentedColormap.from_list("axial", ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#0072B2"])
"""Cyclic map of the axial angle (0 = 180 deg), Okabe-Ito colours (colour-blind safe)."""
N_BINS = 12
"""Discrete angle classes of 15 deg."""
CMAP = ListedColormap([_AXIAL((k + 0.5) / N_BINS) for k in range(N_BINS)])
FRACTION = 0.08
HALF = 11e-6  # half-length of a segment lying in the plane (m)


WINDOW = 1600
"""Pixels of each rendered panel (square), for a field of view of 1000 x 1000 um."""


def render(case: str, t: float, fmax: int, sample: c.Array, png: Path) -> c.Array:
	"""Orthographic top view of the glyphs of ``sample`` (element indices), deformed gel and pillar lids, PyVista."""
	import pyvista as pv

	pv.OFF_SCREEN = True
	r = c.Results(case, fmax)
	i = r.frame(t)
	pts = (r.points + r.field("displacement_si", i)) * 1e6
	grid = pv.UnstructuredGrid(
		np.hstack([np.full((len(r.cells), 1), 4), r.cells]).ravel(),
		np.full(len(r.cells), pv.CellType.TETRA, dtype=np.uint8),
		pts,
	)
	cx, cy = r.centre_xy * 1e6
	plotter = pv.Plotter(off_screen=True, window_size=(WINDOW, WINDOW))
	plotter.set_background("white")
	# deformed gel, flattened far below the glyphs so that it never hides them
	gel = grid.extract_cells(np.flatnonzero(r.gel)).extract_surface()
	gel.points[:, 2] = -2000.0
	plotter.add_mesh(gel, color="#ececec", lighting=False)
	# glyphs: one line per sampled element, through its deformed centroid, along f
	x = pts[r.cells[sample]].mean(axis=1)
	f = c.unit(r.field("fibre_current", i)[sample])
	ends = np.concatenate([x - HALF * 1e6 * f, x + HALF * 1e6 * f])
	n = len(sample)
	lines = pv.PolyData(ends, lines=np.column_stack([np.full(n, 2), np.arange(n), np.arange(n) + n]).ravel())
	lines.cell_data["psi"] = np.degrees(np.arctan2(f[:, 1], f[:, 0])) % 180.0
	plotter.add_mesh(
		lines,
		scalars="psi",
		cmap=CMAP,
		clim=(0, 180),
		n_colors=N_BINS,
		line_width=2.4,
		lighting=False,
		show_scalar_bar=False,
	)
	# pillar lids (above the gel)
	lid = np.flatnonzero(~r.gel & (r.centroids[:, 2] > 50e-6))
	if len(lid):
		plotter.add_mesh(grid.extract_cells(lid).extract_surface(), color="#9a9a9a", lighting=False)
	zt = pts[:, 2].max() + 1000.0
	plotter.camera.parallel_projection = True
	plotter.camera.position = (cx, cy, zt)
	plotter.camera.focal_point = (cx, cy, 0.0)
	plotter.camera.up = (0.0, 1.0, 0.0)
	plotter.camera.parallel_scale = 500.0
	plotter.camera.clipping_range = (1.0, zt + 5000.0)
	image = plotter.screenshot(str(png), return_img=True)
	plotter.close()
	return image


def main(fmax: int) -> None:
	"""Draw the four top views of the in-plane cell directions (``out/fig_fibre_maps``).

	Args:
	    fmax: Level (kPa).
	"""
	rng = np.random.default_rng(0)
	fig = plt.figure(figsize=(6.8, 6.4))
	gs = fig.add_gridspec(2, 2, wspace=0.08, hspace=0.14)
	norm = BoundaryNorm(np.linspace(0, 180, N_BINS + 1), N_BINS)
	for n, (case, t, title) in enumerate(PANELS):
		ax = fig.add_subplot(gs[n // 2, n % 2])
		r = c.Results(case, fmax)
		gel = np.flatnonzero(r.gel)
		sample = rng.choice(gel, int(FRACTION * len(gel)), replace=False)
		image = render(case, t, fmax, sample, c.CACHE / f"render_glyphs_{case}.png")
		ax.imshow(image, extent=(-500, 500, -500, 500), interpolation="lanczos")
		ax.add_patch(Rectangle((-65, -65), 130, 130, fc="none", ec=c.INK, lw=0.7, ls=(0, (3, 2)), zorder=4))
		ax.set_xlim(-500, 500)
		ax.set_ylim(-500, 500)
		ax.set_aspect("equal")
		ax.set_xticks([])
		ax.set_yticks([])
		for side in ("left", "bottom"):
			ax.spines[side].set_visible(False)
		ax.set_title(title, fontsize=7, loc="left")
	ax = fig.axes[len(PANELS) - 1]  # last panel: scale bar
	ax.plot([300, 400], [-470, -470], color=c.INK, lw=1.2)
	ax.text(350, -455, r"100 $\mu$m", ha="center", va="bottom", fontsize=6)
	cax = fig.add_axes((0.35, 0.06, 0.3, 0.012))
	bar = fig.colorbar(
		plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal", ticks=[0, 45, 90, 135, 180]
	)
	bar.set_label(r"in-plane angle $\psi$ (deg); segment length $\propto$ in-plane projection")
	c.set_outline_width(bar, 0.4)
	c.save(fig, "fig_fibre_maps")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
