#!/usr/bin/env python3
r"""Figures (version of 2026-12-11): histories of the three configurations at the reference T_max, split in two.

``fig_history_activation``: from the activation to 48 h (end of stage A of the pillars);
``fig_history_release``: from 48 h to 96 h, i.e. from the release for the pillars (core patch); the two discs have
no event at 48 h and serve as controls.
Each figure has four panels, in the order of the text: (a) volume ratio <J> = V/V0, (b) largest pore pressure in the
gel, (c) mean tension of the series element <T_e>, (d) order parameter along the thickness S_z. The curves and the
legend follow the order free disc (red) - pillars (grey) - held disc (blue). <.> is the mean over the reference
volume of the gel (core patch after the release).

Same data as ``fig_three_cases.py`` (``.dat`` files and cached HDF5 time series). The liquid and cell fractions of
``fig_three_cases`` are no longer drawn: <Phi_l> = <J> - Phi_s0 - <Phi_c> follows from (a) and the proliferation.
Usage: ``python3 fig_three_cases_split.py [--fmax 80]``.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

T0 = 0.05  # first time shown (s)
ORDER = ("free", "pillars", "held")


def merged(case: str, fmax: int) -> Tuple[Dict[str, c.Array], Dict[str, c.Array]]:
	"""HDF5 frames (pressure) + every time step of the .dat file (J, T_e, S_z)."""
	ts, dat = c.time_series(case, fmax), c.read_dat(case, fmax)
	return ts, {"t": dat["time_si"], "J": dat["mean_jacobian"], "Te": dat["mean_tension_see"], "Sz": dat["order_z"]}


def draw(side: str, series: Dict[str, Tuple[Dict[str, c.Array], Dict[str, c.Array]]], fmax: int) -> None:
	"""One figure: ``side`` = 'activation' (0-48 h) or 'release' (48-96 h)."""
	rows = (
		("J", r"$V/V_0=\langle J\rangle$", 1.0),
		("p_max", r"max. $p$ in the gel (Pa)", 1.0),
		("Te", r"$\langle T_e\rangle$ (kPa)", 1e-3),
		("Sz", r"$S_z$ (thickness)", 1.0),
	)
	fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True, gridspec_kw={"hspace": 0.22, "wspace": 0.3})
	axes = axes.ravel()
	for key in ORDER:
		(h5, dat) = series[key]
		color = c.CASE_COLORS[key]
		for src, name in ((dat, "J"), (h5, "p_max"), (dat, "Te"), (dat, "Sz")):
			t = src["t"].copy()
			y = src[name]
			if side == "release":
				keep = t > c.T48 if key != "pillars" else t >= 0
				t, y = t[keep], y[keep]
				if key != "pillars":
					t = t - c.T48
			keep = t >= T0
			r = [n for n, _, _ in rows].index(name)
			axes[r].plot(t[keep], y[keep] * rows[r][2], color=color)
	marks = (
		{"$t_0$": 1.0, "ramp": 10.0, r"$\tau$": 3600.0}
		if side == "activation"
		else {"$t_0$": 1.0, "release": 5.0, r"$\tau$": 3600.0}
	)
	for r, (ax, (name, ylabel, _)) in enumerate(zip(axes, rows)):
		ax.set_xscale("log")
		ax.set_xlim(T0, c.T48 * (2.0 if side == "activation" else 1.0))
		ax.set_ylabel(ylabel)
		c.panel_label(ax, "abcd"[r], x=-0.2)
		for text, x in marks.items():
			ax.axvline(x, color=c.GRID, lw=0.6, zorder=0)
			if r < 2:
				ax.text(
					x,
					1.02,
					text,
					transform=ax.get_xaxis_transform(),
					ha="center",
					va="bottom",
					fontsize=6,
					color=c.MUTED,
				)
		if r >= 2:
			ax.set_xticks([0.1, 1, 10, 60, 600, 3600, 6 * 3600, 48 * 3600])
			ax.set_xticklabels(["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h", "6 h", "48 h"])
			ax.set_xlabel("time since the activation" if side == "activation" else "time since the release (48 h)")
	axes[0].set_ylim(0.6, 1.01)
	axes[3].set_ylim(-0.5, 0.1)
	axes[3].axhline(0, color=c.GRID, lw=0.6, zorder=0)
	handles = [Line2D([], [], color=c.CASE_COLORS[k], lw=1.5) for k in ORDER]
	labels = [
		"free disc",
		"pillars (whole gel)" if side == "activation" else "pillars (core patch, stage B)",
		"held disc" + (" (control)" if side == "release" else ""),
	]
	if side == "release":
		labels[0] += " (control)"
	fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.06))
	fig.text(
		0.5,
		0.975,
		rf"$T_{{\max}} = {fmax}$ kPa; $\langle\cdot\rangle$: mean over the reference volume of the gel"
		+ (" (core patch)" if side == "release" else ""),
		ha="center",
		fontsize=6.2,
		color=c.MUTED,
	)
	c.save(fig, f"fig_history_{side}")


def main(fmax: int) -> None:
	"""Draw the two history figures, activation and release (``out/fig_history_*``).

	Args:
	    fmax: Level (kPa).
	"""
	free, held = merged("free", fmax), merged("held", fmax)
	pa, pb = merged("pillars_A", fmax), merged("pillars_B", fmax)
	draw("activation", {"free": free, "pillars": pa, "held": held}, fmax)
	draw("release", {"free": free, "pillars": pb, "held": held}, fmax)


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
