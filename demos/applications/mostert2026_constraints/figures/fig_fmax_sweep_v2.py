#!/usr/bin/env python3
r"""Figure (version of 2026-12-11): influence of the maximal isometric tension T_max (40-160 kPa).

Same data as ``fig_fmax_sweep.py`` (``.dat`` QOI files only), reorganised after the review of the draft: the volume
ratio is shown against time for the three configurations, always in the order free disc - pillars - held disc,
together with the pillar deflections and the wall traction of the held disc.

- (a) Deflection of the pillar lids vs time (corner/edge in stage A, core after the release) with the measurements of
  Mostert et al. 2026 (Fig. S5A, mean +- SD).
- (b) Deflection at the measurement times vs T_max; bands: experimental SD; dotted vertical: reference level.
- (c) Held disc: mean radial traction on the well wall vs time.
- (d) V/V0 at 96 h vs T_max, free disc - pillars (core patch) - held disc.
- (e,f,g) V/V0 vs time: free disc, pillars (whole gel in stage A, core patch in stage B), held disc.

Usage: ``python3 fig_fmax_sweep_v2.py`` -> ``out/fig_fmax_sweep_v2.pdf|png``.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402
from mostert2026_constraints.figures.fig_fmax_sweep import core_norm_um  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

H = 3600.0
TMAX = r"$T_{\max}$ (kPa)"


def main() -> None:
	"""Draw the sweep (``out/fig_fmax_sweep_v2``)."""
	colors = c.fmax_colors()
	fig = plt.figure(figsize=(7.4, 4.5))
	gs = fig.add_gridspec(2, 4, wspace=0.55, hspace=0.55)
	a, b_, cw, dv = (fig.add_subplot(gs[0, k]) for k in range(4))
	e, f, g = (fig.add_subplot(gs[1, k]) for k in range(3))
	cax_host = fig.add_subplot(gs[1, 3])
	cax_host.set_axis_off()
	rows = []
	for fm in c.FMAX_KPA:
		dat_a, dat_b = c.read_dat("pillars_A", fm), c.read_dat("pillars_B", fm)
		free, held = c.read_dat("free", fm), c.read_dat("held", fm)
		col = colors[fm]
		lw = 1.5 if fm == c.FMAX_REF else 0.9
		t_a, t_b = dat_a["time_si"] / H, dat_b["time_si"] / H + 48.0
		bn = core_norm_um(dat_b)
		a.plot(t_a, dat_a["deflection_corner"] * 1e6, color=col, lw=lw)
		a.plot(t_a, dat_a["deflection_center"] * 1e6, color=col, lw=0.8 * lw, ls=(0, (3, 1.5)))
		a.plot(t_b, bn, color=col, lw=lw)
		cw.plot(held["time_si"] / H, held["wall_traction_r"] / 1e3, color=col, lw=lw)
		e.plot(free["time_si"] / H, free["mean_jacobian"], color=col, lw=lw)
		f.plot(t_a, dat_a["mean_jacobian"], color=col, lw=lw)
		f.plot(t_b, dat_b["mean_jacobian"], color=col, lw=lw)
		g.plot(held["time_si"] / H, held["mean_jacobian"], color=col, lw=lw)
		rows.append(
			(
				fm,
				c.at_time(dat_a, "deflection_corner", c.T48) * 1e6,
				c.at_time(dat_a, "deflection_center", c.T48) * 1e6,
				float(bn[np.searchsorted(dat_b["time_si"], c.T48 + 1) - 1]),
				c.at_time(free, "mean_jacobian", 2 * c.T48),
				c.at_time(dat_b, "mean_jacobian", c.T48),
				c.at_time(held, "mean_jacobian", 2 * c.T48),
			)
		)
	rows = np.array(rows)

	# (a) deflections vs time
	for key, t, mk in (("A_corner", 48.0, "s"), ("A_center", 48.0, "D"), ("B_center", 96.0, "o")):
		m, lo, hi = c.DEFLECTION_TARGETS[key]
		a.errorbar(
			[t + (1.5 if key == "A_center" else 0.0)],
			[m],
			yerr=[[m - lo], [hi - m]],
			fmt=mk,
			ms=3.2,
			color=c.INK,
			mfc="white",
			capsize=2,
			lw=0.8,
			zorder=5,
		)
	a.axvline(48, color=c.MUTED, lw=0.6)
	a.text(24, 1, "A: 12 pillars", ha="center", color=c.MUTED, fontsize=5.6)
	a.text(72, 1, "B: 4 pillars", ha="center", color=c.MUTED, fontsize=5.6)
	a.plot([], [], color=c.INK, lw=1.0, label="corner (A) / core (B)")
	a.plot([], [], color=c.INK, lw=0.8, ls=(0, (3, 1.5)), label="edge (A)")
	a.legend(loc="upper left", fontsize=5.4, ncol=1, bbox_to_anchor=(0.0, 1.04))
	a.set_ylim(0, 50)
	a.set_ylabel(r"pillar deflection ($\mu$m)")

	# (b) deflections vs T_max
	for j, (key, mk, lab) in enumerate(
		(("A_corner", "s", "corner, day 2"), ("A_center", "D", "edge, day 2"), ("B_center", "o", "core, day 4"))
	):
		m, lo, hi = c.DEFLECTION_TARGETS[key]
		col = {"A_corner": c.BLUE_RED[-1], "A_center": c.BLUE_RED[0], "B_center": c.BLUE_RED[3]}[key]
		line = b_.plot(rows[:, 0], rows[:, 1 + j], marker=mk, ms=3.0, mfc="white", lw=1.0, color=col, label=lab)[0]
		b_.axhspan(lo, hi, color=line.get_color(), alpha=0.10, lw=0)
		b_.axhline(m, color=line.get_color(), lw=0.6, ls=":")
	b_.set_ylim(0, 50)
	b_.set_ylabel(r"deflection ($\mu$m)")
	b_.legend(loc="lower right", fontsize=5.4)

	# (c) wall traction of the held disc
	cw.set_ylabel("held disc: wall traction (kPa)")
	cw.set_ylim(bottom=0)

	# (d) V/V0 at 96 h, order free - pillars - held
	for j, key in ((4, "free"), (5, "pillars"), (6, "held")):
		dv.plot(
			rows[:, 0],
			rows[:, j],
			marker="o",
			ms=2.8,
			color=c.CASE_COLORS[key],
			label=c.CASE_LABELS[key] + (" (core)" if key == "pillars" else ""),
		)
	dv.set_ylabel(r"$V/V_0$ at 96 h")
	dv.set_ylim(0.6, 1.0)
	dv.legend(loc="upper right", fontsize=5.4, bbox_to_anchor=(1.0, 0.95))

	for ax in (b_, dv):
		ax.axvline(c.FMAX_REF, color=c.INK, lw=0.7, ls=(0, (1, 1.5)))
		ax.set_xlabel(TMAX)
		ax.set_xticks(c.FMAX_KPA[::2])
	for ax, yl in ((e, r"free disc: $V/V_0$"), (f, r"pillars: $V/V_0$"), (g, r"held disc: $V/V_0$")):
		ax.set_ylabel(yl)
		ax.set_ylim(0.6, 1.0)
	f.axvline(48, color=c.MUTED, lw=0.6)
	f.text(24, 0.62, "whole gel", ha="center", color=c.MUTED, fontsize=5.6)
	f.text(72, 0.62, "core patch", ha="center", color=c.MUTED, fontsize=5.6)
	for ax in (a, cw, e, f, g):
		ax.set_xlim(0, 99)
		ax.set_xticks([0, 24, 48, 72, 96])
		ax.set_xlabel("time (h)")
	for ax, lab in zip((a, b_, cw, dv, e, f, g), "abcdefg"):
		c.panel_label(ax, lab, x=-0.3)
	c.fmax_colorbar(fig, cax_host, label=TMAX, fraction=0.12, pad=0.0, aspect=18, location="left")
	c.save(fig, "fig_fmax_sweep_v2")


if __name__ == "__main__":
	main()
