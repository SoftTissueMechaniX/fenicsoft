#!/usr/bin/env python3
r"""Figure: sensitivity to the maximal isometric tension f_max (40-160 kPa) of the three configurations.

(a) Inward deflection of the pillar caps vs time: corner and edge pillars in stage A (0-48 h), core pillars after
    the release (48-96 h, norm of the in-plane displacement, averaged over the four pillars); bars: Mostert et al.
    2026, Fig. S5A (mean +- SD; day 2 = end of stage A, day 4 = 48 h after the release).
(b) The same at the measurement times vs f_max; bands: experimental SD; the f_max matching each mean is linearly
    interpolated (printed), dotted line: reference level ``FMAX_REF``.
(c) Volume ratio <J> at 96 h vs f_max for the three boundary conditions (pillars: core patch, end of stage B).
(d) Free disc: <J>(t). (e) Held disc: radial traction on the well wall, F_r / A_wall (> 0: the gel pulls the wall
    inwards). (f) Pillars: <J>(t) over the gel (stage A) then the core patch (stage B).

Data: the ``.dat`` QOI files of every case (no HDF5). Usage: ``python3 fig_fmax_sweep.py``.
"""

import re
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

H = 3600.0


def core_norm_um(b: Dict[str, c.Array]) -> c.Array:
	"""Mean in-plane deflection norm of the four core pillars, stage B (um)."""
	stems = sorted({m.group(1) for n in b if (m := re.match(r"(pillar_center_x\d+_y\d+)_ux", n))})
	return 1e6 * np.mean([np.hypot(b[f"{s}_ux"], b[f"{s}_uy"]) for s in stems], axis=0)


def main() -> None:
	"""Draw the f_max sweep, print the interpolated f_max per target (``out/fig_fmax_sweep``)."""
	colors = c.fmax_colors()
	rows = []
	fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw={"wspace": 0.42, "hspace": 0.5})
	(a, b_, cc), (d, e, f) = axes
	for fm in c.FMAX_KPA:
		dat_a, dat_b = c.read_dat("pillars_A", fm), c.read_dat("pillars_B", fm)
		free, held = c.read_dat("free", fm), c.read_dat("held", fm)
		col = colors[fm]
		t_a, t_b = dat_a["time_si"] / H, dat_b["time_si"] / H + 48.0
		bn = core_norm_um(dat_b)
		a.plot(t_a, dat_a["deflection_corner"] * 1e6, color=col, lw=1.0)
		a.plot(t_a, dat_a["deflection_center"] * 1e6, color=col, lw=0.8, ls=(0, (3, 1.5)))
		a.plot(t_b, bn, color=col, lw=1.0)
		d.plot(free["time_si"] / H, free["mean_jacobian"], color=col, lw=1.0)
		e.plot(held["time_si"] / H, held["wall_traction_r"] / 1e3, color=col, lw=1.0)
		f.plot(t_a, dat_a["mean_jacobian"], color=col, lw=1.0)
		f.plot(t_b, dat_b["mean_jacobian"], color=col, lw=1.0)
		rows.append(
			(
				fm,
				c.at_time(dat_a, "deflection_corner", c.T48) * 1e6,
				c.at_time(dat_a, "deflection_center", c.T48) * 1e6,
				float(bn[np.searchsorted(dat_b["time_si"], c.T48 + 1) - 1]),
				c.at_time(free, "mean_jacobian", 2 * c.T48),
				c.at_time(held, "mean_jacobian", 2 * c.T48),
				c.at_time(dat_b, "mean_jacobian", c.T48),
				c.at_time(dat_a, "mean_jacobian", c.T48),
				c.at_time(held, "wall_traction_r", 2 * c.T48),
			)
		)
	rows = np.array(rows)
	# experimental bars on (a)
	for key, t, mk in (("A_corner", 48.0, "s"), ("A_center", 48.0, "D"), ("B_center", 96.0, "o")):
		m, lo, hi = c.DEFLECTION_TARGETS[key]
		a.errorbar(
			[t + (1.5 if key == "A_center" else 0.0)],
			[m],
			yerr=[[m - lo], [hi - m]],
			fmt=mk,
			ms=3.5,
			color=c.INK,
			mfc="white",
			capsize=2,
			lw=0.8,
			zorder=5,
		)
	a.axvline(48, color=c.MUTED, lw=0.6)
	a.text(24, 1, "A: 12 pillars", ha="center", color=c.MUTED, fontsize=6)
	a.text(72, 1, "B: 4 core pillars", ha="center", color=c.MUTED, fontsize=6)
	a.plot([], [], color=c.INK, lw=1.0, label="corner (A) / core (B)")
	a.plot([], [], color=c.INK, lw=0.8, ls=(0, (3, 1.5)), label="edge (A)")
	a.legend(loc="upper left", fontsize=5.8)
	a.set_xlim(0, 99)
	a.set_xticks([0, 24, 48, 72, 96])
	a.set_ylim(0, 42)
	a.set_xlabel("time (h)")
	a.set_ylabel(r"pillar deflection ($\mu$m)")
	c.panel_label(a, "a")

	print("f_max matching the experimental means (linear interpolation):")
	for j, (key, mk, lab) in enumerate(
		(("A_corner", "s", "corner, day 2"), ("A_center", "D", "edge, day 2"), ("B_center", "o", "core, day 4"))
	):
		m, lo, hi = c.DEFLECTION_TARGETS[key]
		y = rows[:, 1 + j]
		col = {"A_corner": c.BLUE_RED[-1], "A_center": c.BLUE_RED[0], "B_center": c.BLUE_RED[3]}[key]
		line = b_.plot(rows[:, 0], y, marker=mk, ms=3.2, mfc="white", lw=1.0, color=col, label=lab)[0]
		b_.axhspan(lo, hi, color=line.get_color(), alpha=0.10, lw=0)
		b_.axhline(m, color=line.get_color(), lw=0.6, ls=":")
		match = np.interp(m, y, rows[:, 0]) if y.min() <= m <= y.max() else np.nan
		print(
			f"  {lab:14s}: target {m:.0f} um -> f_max = {match:.0f} kPa; model at {c.FMAX_REF} kPa: "
			f"{y[list(rows[:, 0]).index(c.FMAX_REF)]:.1f} um"
		)
	b_.axvline(c.FMAX_REF, color=c.INK, lw=0.7, ls=(0, (1, 1.5)))
	b_.set_xlabel(r"$f_{\max}$ (kPa)")
	b_.set_ylabel(r"deflection ($\mu$m)")
	b_.set_xticks(c.FMAX_KPA[::2])
	b_.set_ylim(0, 42)
	b_.legend(loc="lower right", fontsize=5.8)
	c.panel_label(b_, "b")

	for j, key in ((4, "free"), (5, "held"), (6, "pillars")):
		cc.plot(
			rows[:, 0],
			rows[:, j],
			marker="o",
			ms=3,
			color=c.CASE_COLORS[key],
			label=c.CASE_LABELS[key] + (" (core, B)" if key == "pillars" else ""),
		)
	cc.axvline(c.FMAX_REF, color=c.INK, lw=0.7, ls=(0, (1, 1.5)))
	cc.set_xlabel(r"$f_{\max}$ (kPa)")
	cc.set_ylabel(r"$V/V_0$ at 96 h")
	cc.set_xticks(c.FMAX_KPA[::2])
	cc.set_ylim(0.6, 1.0)
	cc.legend(loc="upper right", fontsize=5.8, bbox_to_anchor=(1.0, 0.93))
	c.panel_label(cc, "c")

	for ax, lab, yl in (
		(d, "d", r"free disc: $V/V_0$"),
		(e, "e", r"held disc: wall traction (kPa)"),
		(f, "f", r"pillars: $V/V_0$"),
	):
		ax.set_xlim(0, 96)
		ax.set_xticks([0, 24, 48, 72, 96])
		ax.set_xlabel("time (h)")
		ax.set_ylabel(yl)
		c.panel_label(ax, lab)
	d.set_ylim(0.6, 1.0)
	f.set_ylim(0.7, 1.0)
	f.axvline(48, color=c.MUTED, lw=0.6)
	c.fmax_colorbar(fig, axes[1, :].tolist(), fraction=0.025, pad=0.015, aspect=30)
	c.save(fig, "fig_fmax_sweep")
	np.savetxt(
		c.OUT / "fig_fmax_sweep_table.txt",
		rows,
		fmt="%.4g",
		header="fmax_kPa A_corner_um A_edge_um B_core_um J96_free J96_held J_B48_core J_A48 held_wall_traction96_Pa",
	)


if __name__ == "__main__":
	main()
