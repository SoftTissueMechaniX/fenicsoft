#!/usr/bin/env python3
r"""Figure: free disc, held disc and microtissue on pillars at the reference f_max, on logarithmic time axes.

Left column: from the activation (ramp 0-10 s). Right column: from 48 h, i.e. from the release for the pillars
(stage B, averages over the core patch); the two discs have no event at 48 h and serve as controls.
Rows: (a,b) volume ratio <J> = V/V0; (c,d) liquid and cell volumes per reference volume, <Phi_l> and <Phi_c>
(left axis, solid: liquid; right axis, dashed: cells, same in the three cases; their sum with Phi_s0 = 0.25 is <J>);
(e,f) largest pore pressure in the gel; (g,h) mean tension of the series element <T_e>; (i,j) order parameter along the
thickness S_z of the current directions (whole gel).
Grey ticks on top: characteristic times (consolidation t0 ~ 1 s, activation ramp 10 s, release ramp 5 s,
reorientation tau = 1 h; proliferation 1/r = 10 days lies beyond the axis).

Data: J, T_e, S_z from the .dat files (every time step); fractions and pressure from
``common.time_series`` (HDF5 frames, cached). Usage: ``python3 fig_three_cases.py [--fmax 80]``.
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


def main(fmax: int) -> None:
	"""Draw the histories of the three constraints (``out/fig_three_cases``).

	Args:
	    fmax: Level (kPa).
	"""

	def merged(case: str) -> Tuple[Dict[str, c.Array], Dict[str, c.Array]]:
		"""HDF5 frames (fractions, pressure) + every time step of the .dat file (J, T_e, S_z)."""
		ts, dat = c.time_series(case, fmax), c.read_dat(case, fmax)
		return ts, {"t": dat["time_si"], "J": dat["mean_jacobian"], "Te": dat["mean_tension_see"], "Sz": dat["order_z"]}

	free, held = merged("free"), merged("held")
	pa, pb = merged("pillars_A"), merged("pillars_B")
	series = {
		"left": {"free": free, "held": held, "pillars": pa},
		"right": {"free": free, "held": held, "pillars": pb},
	}
	rows = (
		("J", r"$V/V_0=\langle J\rangle$", None),
		("frac", "liquid volume\n" + r"$\langle\Phi_\ell\rangle$ (solid)", None),
		("p_max", r"max. $p$ in the gel (Pa)", None),
		("Te", r"$\langle T_e\rangle$ (kPa)", 1e-3),
		("Sz", r"$S_z$ (thickness)", None),
	)
	fig, axes = plt.subplots(
		len(rows), 2, figsize=(6.6, 8.4), sharex="col", gridspec_kw={"hspace": 0.18, "wspace": 0.28}
	)
	twins = []
	for col in (0, 1):
		tw = axes[1, col].twinx()
		tw.set_ylim(0.04, 0.065)
		tw.spines["right"].set_visible(True)
		tw.spines["right"].set_color(c.MUTED)
		tw.tick_params(axis="y", colors=c.MUTED, labelsize=6)
		if col == 1:
			tw.set_ylabel("cell volume\n" + r"$\langle\Phi_c\rangle$ (dashed)", color=c.MUTED)
		twins.append(tw)
	for col, side in enumerate(("left", "right")):
		for key, pair in series[side].items():
			color = c.CASE_COLORS[key]
			lab = c.CASE_LABELS[key] + (" (core patch, stage B)" if side == "right" and key == "pillars" else "")
			shifted = []
			for data in pair:
				t = data["t"].copy()
				if side == "right" and key != "pillars":
					keep = t > c.T48
					t, data = t[keep] - c.T48, {k: v[keep] for k, v in data.items()}
				keep = t >= T0
				shifted.append((t[keep], {k: v[keep] for k, v in data.items()}))
			(th, h5), (td, dat) = shifted
			for r, (name, _, scale) in enumerate(rows):
				ax = axes[r, col]
				if name == "frac":
					ax.plot(th, h5["Phi_l"], color=color)
					twins[col].plot(th, h5["Phi_c"], color=color, ls=(0, (3, 1.5)), lw=1.0)
				elif name == "p_max":
					ax.plot(th, h5["p_max"], color=color)
				elif name == "Sz":
					ax.plot(td, dat["Sz"], color=color, label=lab)
				else:
					ax.plot(td, dat[name] * (scale or 1.0), color=color)
		for r, (name, ylabel, _) in enumerate(rows):
			ax = axes[r, col]
			ax.set_xscale("log")
			ax.set_xlim(T0, c.T48 * (2.0 if side == "left" else 1.0))
			if col == 0:
				ax.set_ylabel(ylabel)
			c.panel_label(ax, "abcdefghij"[2 * r + col], x=-0.2)
		ax = axes[-1, col]
		ax.set_xticks([0.1, 1, 10, 60, 600, 3600, 6 * 3600, 48 * 3600])
		ax.set_xticklabels(["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h", "6 h", "48 h"], rotation=0)
		ax.set_xlabel("time since the activation" if side == "left" else "time since 48 h (release of the pillars)")
		# characteristic times
		top = axes[0, col]
		marks = (
			{"$t_0$": 1.0, "ramp": 10.0, r"$\tau$": 3600.0}
			if side == "left"
			else {"$t_0$": 1.0, "release": 5.0, r"$\tau$": 3600.0}
		)
		for text, x in marks.items():
			for ax in axes[:, col]:
				ax.axvline(x, color=c.GRID, lw=0.6, zorder=0)
			top.text(
				x, 1.02, text, transform=top.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, color=c.MUTED
			)
	axes[0, 0].set_ylim(0.6, 1.01)
	axes[0, 1].set_ylim(0.6, 1.01)
	for col in (0, 1):
		axes[1, col].set_ylim(0.3, 0.75)
		axes[4, col].set_ylim(-0.5, 0.1)
		axes[4, col].axhline(0, color=c.GRID, lw=0.6, zorder=0)
	axes[1, 0].text(
		0.02,
		0.04,
		r"$\langle\cdot\rangle$: mean over the gel, per unit reference volume",
		transform=axes[1, 0].transAxes,
		fontsize=5.8,
		color=c.MUTED,
	)
	fig.suptitle(rf"$f_{{\max}} = {fmax}$ kPa", y=0.955, fontsize=8)
	handles = [Line2D([], [], color=c.CASE_COLORS[k], lw=1.5) for k in ("free", "held", "pillars")]
	fig.legend(
		handles,
		["free disc", "held disc", "pillars (whole microtissue in stage A, core patch in stage B)"],
		loc="upper center",
		ncol=3,
		fontsize=6.5,
		frameon=False,
		bbox_to_anchor=(0.5, 0.94),
	)
	c.save(fig, "fig_three_cases")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
