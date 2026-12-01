#!/usr/bin/env python3
r"""Figure: organisation of the cells for every f_max of the sweep.

(a) In-plane anisotropy index AI (Mostert et al.'s measure) in the central 130 x 130 um ROI of the microtissue vs
    time: stage A (0-48 h), then core patch after the release (48-96 h); bars: Mostert et al. 2026, cells (black)
    and collagen (grey), mean +- SD, biaxial tissues and 48 h after the release.
(b) Order parameter along the thickness S_z (whole gel) vs time for the three boundary conditions (labels), one
    curve per f_max (colour). S_z = -1/2: all cells in the plane; 0: isotropic or no preference for z.
(c) End values vs f_max: AI in the ROI after the release, and S_z at 96 h for the three cases (pillars: core patch).

Data: ``common.time_series`` (HDF5, cached). Usage: ``python3 fig_anisotropy_sweep.py``.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

H = 3600.0


def main() -> None:
	"""Draw the AI in the ROI and the order parameter S_z for every level (``out/fig_anisotropy_sweep``)."""
	colors = c.fmax_colors()
	fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.45, "width_ratios": [1.2, 1.2, 1]})
	a, b, cc = axes
	ends = []
	for fm in c.FMAX_KPA:
		pa, pb = c.time_series("pillars_A", fm), c.time_series("pillars_B", fm)
		free, held = c.time_series("free", fm), c.time_series("held", fm)
		col = colors[fm]
		a.plot(pa["t"] / H, pa["AI_roi"], color=col, lw=1.0)
		a.plot(pb["t"] / H + 48, pb["AI_roi"], color=col, lw=1.0)
		for d in (free, held):
			b.plot(d["t"] / H, d["S"][:, 2], color=col, lw=1.0)
		b.plot(pa["t"] / H, pa["S"][:, 2], color=col, lw=1.0)
		b.plot(pb["t"] / H + 48, pb["S"][:, 2], color=col, lw=1.0)
		ends.append((fm, pb["AI_roi"][-1], pa["AI_roi"][-1], free["S"][-1, 2], held["S"][-1, 2], pb["S"][-1, 2]))
	for stage, t in (("A", 48.0), ("B", 96.0)):
		for src, colr, dx in ((c.AI_CELLS, c.INK, -1.2), (c.AI_COLLAGEN, c.MUTED, 1.2)):
			m, sd = src[stage]
			a.errorbar(
				[t + dx - (2.0 if stage == "B" else 0.0)],
				[m],
				yerr=[sd],
				fmt="o",
				ms=3,
				color=colr,
				mfc="white",
				capsize=2,
				lw=0.8,
				zorder=5,
			)
	a.plot([], [], "o", color=c.INK, mfc="white", ms=3, label="exp. cells")
	a.plot([], [], "o", color=c.MUTED, mfc="white", ms=3, label="exp. collagen")
	a.legend(loc="upper left", fontsize=5.8)
	a.axvline(48, color=c.MUTED, lw=0.6)
	a.set_xlim(0, 98)
	a.set_xticks([0, 24, 48, 72, 96])
	a.set_ylim(0, 0.8)
	a.set_xlabel("time (h)")
	a.set_ylabel("AI in the central ROI")
	c.panel_label(a, "a")

	b.axvline(48, color=c.MUTED, lw=0.6)
	b.axhline(0, color=c.GRID, lw=0.6, zorder=0)
	b.text(80, 0.05, "free disc", ha="center", fontsize=6, color=c.CASE_COLORS["free"])
	b.text(80, -0.40, "held disc", ha="center", va="top", fontsize=6, color=c.CASE_COLORS["held"])
	b.text(70, -0.24, "pillars", ha="center", fontsize=6, color=c.CASE_COLORS["pillars"])
	b.set_xlim(0, 96)
	b.set_xticks([0, 24, 48, 72, 96])
	b.set_ylim(-0.5, 0.1)
	b.set_xlabel("time (h)")
	b.set_ylabel(r"$S_z$ (whole gel)")
	c.panel_label(b, "b")
	c.fmax_colorbar(fig, b, fraction=0.06, pad=0.03)

	ends = np.array(ends)
	cc.plot(ends[:, 0], ends[:, 1], "o-", ms=3, color=c.CASE_COLORS["pillars"], label="AI, ROI, +48 h")
	cc.plot(ends[:, 0], ends[:, 3], "s--", ms=3, color=c.CASE_COLORS["free"], mfc="white", label=r"$S_z$ free")
	cc.plot(ends[:, 0], ends[:, 4], "s--", ms=3, color=c.CASE_COLORS["held"], mfc="white", label=r"$S_z$ held")
	cc.plot(
		ends[:, 0], ends[:, 5], "s--", ms=3, color=c.CASE_COLORS["pillars"], mfc="white", label=r"$S_z$ pillars (B)"
	)
	cc.axhspan(
		c.AI_CELLS["B"][0] - c.AI_CELLS["B"][1], c.AI_CELLS["B"][0] + c.AI_CELLS["B"][1], color=c.INK, alpha=0.08, lw=0
	)
	cc.axhline(0, color=c.GRID, lw=0.6, zorder=0)
	cc.set_xticks(c.FMAX_KPA[::2])
	cc.set_ylim(-0.55, 0.85)
	cc.set_xlabel(r"$f_{\max}$ (kPa)")
	cc.set_ylabel("value at 96 h")
	cc.legend(loc="center right", fontsize=5.5, bbox_to_anchor=(1.02, 0.62))
	c.panel_label(cc, "c")
	c.save(fig, "fig_anisotropy_sweep")
	np.savetxt(
		c.OUT / "fig_anisotropy_sweep_table.txt",
		ends,
		fmt="%.4f",
		header="fmax AI_roi_B48 AI_roi_A48 Sz_free96 Sz_held96 Sz_pillarsB48",
	)


if __name__ == "__main__":
	main()
