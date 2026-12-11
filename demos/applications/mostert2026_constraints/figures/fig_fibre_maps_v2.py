#!/usr/bin/env python3
r"""Figure (version of 2026-12-11): top views of the cell directions, panels in the order free - pillars - held.

Same renders as ``fig_fibre_maps.py`` (PyVista, ``cache/render_glyphs_<case>.png``); only the layout changes after the
review of the draft: (a) free disc at 96 h, (b) pillars at the end of stage A (48 h), (c) core patch at 96 h (48 h
after the release), (d) held disc at 96 h. The renders are reused when they exist (no PyVista needed); otherwise,
or with ``--refresh``, they are rebuilt by ``fig_fibre_maps.render`` (PyVista, xvfb-run).
Usage: ``python3 fig_fibre_maps_v2.py [--fmax 80] [--refresh]``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from mostert2026_constraints.figures import common as c  # noqa: E402
from mostert2026_constraints.figures import fig_fibre_maps as fm  # noqa: E402

PANELS = (
	("free", 2 * c.T48, "(a) free disc, 96 h"),
	("pillars_A", c.T48, "(b) pillars, end of stage A (48 h)"),
	("pillars_B", c.T48, "(c) pillars, core patch, 96 h"),
	("held", 2 * c.T48, "(d) held disc, 96 h"),
)


def main(fmax: int, refresh: bool) -> None:
	"""Draw the four top views (``out/fig_fibre_maps_v2``)."""
	rng = np.random.default_rng(0)
	fig = plt.figure(figsize=(6.8, 6.4))
	gs = fig.add_gridspec(2, 2, wspace=0.08, hspace=0.14)
	norm = BoundaryNorm(np.linspace(0, 180, fm.N_BINS + 1), fm.N_BINS)
	for n, (case, t, title) in enumerate(PANELS):
		ax = fig.add_subplot(gs[n // 2, n % 2])
		png = c.CACHE / f"render_glyphs_{case}.png"
		if png.exists() and not refresh:
			image = plt.imread(str(png))
		else:
			r = c.Results(case, fmax)
			gel = np.flatnonzero(r.gel)
			sample = rng.choice(gel, int(fm.FRACTION * len(gel)), replace=False)
			image = fm.render(case, t, fmax, sample, png)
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
	ax = fig.axes[len(PANELS) - 1]
	ax.plot([300, 400], [-470, -470], color=c.INK, lw=1.2)
	ax.text(350, -455, r"100 $\mu$m", ha="center", va="bottom", fontsize=6)
	cax = fig.add_axes((0.35, 0.06, 0.3, 0.012))
	bar = fig.colorbar(
		plt.cm.ScalarMappable(norm=norm, cmap=fm.CMAP), cax=cax, orientation="horizontal", ticks=[0, 45, 90, 135, 180]
	)
	bar.set_label(r"in-plane angle $\psi$ (deg); segment length $\propto$ in-plane projection")
	c.set_outline_width(bar, 0.4)
	c.save(fig, "fig_fibre_maps_v2")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	args = parser.parse_args()
	main(args.fmax, args.refresh)
