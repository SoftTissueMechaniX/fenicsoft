#!/usr/bin/env python3
r"""Figure: in-plane anisotropy index of the cells in the central ROI of the microtissue, against Mostert et al. 2026.

* (a) AI (Eq. ``eq:ai``) of the current cell directions in the central 130 x 130 um ROI, through the whole thickness,
  vs time, for every f_max of the sweep: stage A (biaxial, 0-48 h) then the core patch after the release
  (48-96 h). Grey bands: cells of Mostert et al. (mean +- SD), biaxial tissues and 48 h after the release; dashed:
  collagen (mean).
* (b-d) Histograms of the in-plane angle of the cells to the free edges after the release (the y axis, angle
  :math:`\psi - 90^\circ` wrapped to [-90, 90)), 6 deg bins as in the experiment, volume-weighted, at the reference
  f_max: end of stage A, 24 h and 48 h after the release. Black steps: cells of the non-beating BUMTs of Mostert et
  al. (source data of Fig. 2C, mean over the tissues, error bars = SD): day 2 (just before the release) in (b), day 4
  (48 h after the release) in (d); grey steps: collagen (Fig. 2F). Dotted: isotropic distribution (1/30 per bin).

Data: ``common.time_series`` (AI) and the ``fibre_current`` of the HDF5 files (histograms, cached in
``cache/ai_hist_<fmax>.npz``). Usage: ``python3 fig_ai_mostert.py [--fmax 80] [--refresh]``.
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

H = 3600.0
SNAPSHOTS = (
	("A", c.T48, "(b) end of stage A (48 h)"),
	("B", 24 * H, "(c) 24 h after the release"),
	("B", c.T48, "(d) 48 h after the release"),
)
EDGES = np.linspace(-93.0, 87.0, 31)  # 6 deg bins centred on the experimental ones (0, 6, ..., 174 deg)


def build(fmax: int) -> Dict[str, c.Array]:
	"""Cell-direction angles in the ROI at each snapshot of ``SNAPSHOTS`` (cached).

	Args:
	    fmax: Level (kPa).

	Returns:
	    Arrays per snapshot (angles and weights), and the AI time series.
	"""
	out = {}
	for k, (stage, t, _) in enumerate(SNAPSHOTS):
		r = c.Results(f"pillars_{stage}", fmax)
		i = r.frame(t)
		f = c.unit(r.field("fibre_current", i)[r.roi])
		out[f"f_{k}"], out[f"w_{k}"], out[f"t_{k}"] = f, r.volumes[r.roi], np.array(r.times[i])
	return out


def main(fmax: int) -> None:
	"""Draw the AI history and the angle histograms against Mostert et al. (``out/fig_ai_mostert``).

	Args:
	    fmax: Level (kPa), default ``FMAX_REF``.
	"""
	blues = plt.get_cmap("Blues")
	fig = plt.figure(figsize=(7.0, 4.6))
	gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.55, wspace=0.3)
	a = fig.add_subplot(gs[0, :])
	for n, fm in enumerate(c.FMAX_KPA):
		pa, pb = c.time_series("pillars_A", fm), c.time_series("pillars_B", fm)
		col = blues(0.35 + 0.6 * n / (len(c.FMAX_KPA) - 1))
		lw = 2.0 if fm == fmax else 1.1
		a.plot(pa["t"] / H, pa["AI_roi"], color=col, lw=lw, label=f"{fm} kPa")
		a.plot(pb["t"] / H + 48, pb["AI_roi"], color=col, lw=lw)
	for stage, (x0, x1) in (("A", (0, 48)), ("B", (48, 96))):
		m, sd = c.AI_CELLS[stage]
		a.fill_between([x0, x1], m - sd, m + sd, color=c.GRID, alpha=0.6, lw=0, zorder=0)
		a.plot([x0, x1], [m, m], color=c.MUTED, lw=1.0, zorder=0)
		a.plot([x0, x1], [c.AI_COLLAGEN[stage][0]] * 2, color=c.MUTED, lw=1.0, ls=(0, (4, 2)), zorder=0)
	a.text(
		95, c.AI_CELLS["B"][0] + 0.015, "exp. cells (mean ± SD)", ha="right", va="bottom", color=c.MUTED, fontsize=6.5
	)
	a.text(95, c.AI_COLLAGEN["B"][0] - 0.015, "exp. collagen", ha="right", va="top", color=c.MUTED, fontsize=6.5)
	a.axvline(48, color=c.MUTED, lw=0.6, ls=":")
	a.text(47, 0.86, "stage A: biaxial", ha="right", fontsize=7)
	a.text(49, 0.86, "stage B: released", ha="left", fontsize=7)
	a.set_xlim(0, 96)
	a.set_xticks(range(0, 97, 12))
	a.set_ylim(0, 0.9)
	a.set_xlabel("time (h)")
	a.set_ylabel("anisotropy index AI")
	a.set_title("(a) in-plane AI of the cell directions, central ROI", loc="left")
	a.legend(title=r"$f_{\max}$", loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6.5, title_fontsize=7)

	d = c.cached(f"ai_hist_{fmax:03d}", lambda: build(fmax))
	exp_cells, exp_coll = c.mostert_histograms("Fig2_panelC"), c.mostert_histograms("Fig2_panelF")
	exp_day = {0: "Day 2", 2: "Day 4"}
	for k, (_, _, title) in enumerate(SNAPSHOTS):
		ax = fig.add_subplot(gs[1, k])
		f, w = d[f"f_{k}"], d[f"w_{k}"]
		angle = (np.degrees(np.arctan2(f[:, 1], f[:, 0])) - 90.0 + 90.0) % 180.0 - 90.0
		hist, _ = np.histogram(angle, bins=EDGES, weights=w / w.sum())
		centres = 0.5 * (EDGES[1:] + EDGES[:-1])
		ax.bar(centres, hist, width=5.4, color=blues(0.7))
		if k in exp_day:
			x, m, sd = exp_coll[exp_day[k]]
			ax.step(x, m, where="mid", color=c.MUTED, lw=0.9, label="exp. collagen")
			x, m, sd = exp_cells[exp_day[k]]
			ax.step(x, m, where="mid", color=c.INK, lw=1.0, label="exp. cells")
			ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=c.INK, elinewidth=0.4, capsize=0)
			z = np.sum(m * np.exp(2j * np.radians(x))) / np.sum(m)
			ax.text(
				0.97,
				0.95,
				f"exp. {exp_day[k].lower()}\nAI = {abs(z):.2f}",
				transform=ax.transAxes,
				ha="right",
				va="top",
				fontsize=6.5,
			)

		ax.axhline(1.0 / (len(EDGES) - 1), color=c.MUTED, lw=0.8, ls=":")
		ai, _ = c.anisotropy_index(f, w)
		ax.text(0.03, 0.95, f"AI = {ai:.2f}", transform=ax.transAxes, va="top", fontsize=7)
		ax.set_xlim(-90, 90)
		ax.set_xticks([-90, -45, 0, 45, 90])
		ax.set_ylim(0, 0.2)
		ax.set_xlabel("angle to the free edges (°)")
		if k == 0:
			ax.set_ylabel("oriented cell fraction")
		ax.set_title(title, loc="left")
		if k == 2:
			hs = [
				Rectangle((0, 0), 1, 1, color=blues(0.7)),
				Line2D([], [], color=c.INK, lw=1.0),
				Line2D([], [], color=c.MUTED, lw=0.9),
			]
			ax.legend(
				hs,
				["model", "exp. cells (mean, SD)", "exp. collagen (mean)"],
				loc="upper left",
				bbox_to_anchor=(1.03, 1.0),
				fontsize=6,
				handlelength=1.4,
				frameon=False,
			)
	fig.text(
		0.98,
		0.0,
		rf"model: $f_{{\max}}$ = {fmax} kPa; exp.: Mostert et al. 2026, Fig. 2C, F; dotted: isotropic",
		ha="right",
		fontsize=6.5,
		color=c.MUTED,
	)
	c.save(fig, "fig_ai_mostert")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
