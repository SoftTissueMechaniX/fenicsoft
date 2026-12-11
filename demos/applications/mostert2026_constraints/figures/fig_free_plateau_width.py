#!/usr/bin/env python3
r"""Figure (version of 2026-12-11): what sets the plateau of the free gel -- width w of the force--length relation.

Panel (b) of ``fig_free_equilibrium.py`` alone, moved to the discussion of the article after the review of the
draft (panel (a), a check of the simulation against the homogeneous model, and panel (c), permeability and
stiffness, are no longer shown; their numbers are printed by ``fig_free_equilibrium.py``).
Homogeneous, isotropic, drained gel (p = 0) at T_max = 80 kPa: mean stress pulled by the cells, Phi_c T_e(J)/(3J),
for w = 0.15, 0.3, 0.5, against the volumetric stress of the skeleton with the compaction energy (black) and with a
quadratic energy (dashed grey, no barrier); squares: crossings (plateau), diamonds: crossings with the quadratic
energy. Usage: ``python3 fig_free_plateau_width.py`` -> ``out/fig_free_plateau_width.pdf|png``.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
import matplotlib.pyplot as plt  # noqa: E402
from mostert2026_constraints.figures import common as c  # noqa: E402
from mostert2026_constraints.figures import fig_free_equilibrium as fe  # noqa: E402


def quad(j: Any) -> Any:
	"""Volumetric stress of the quadratic energy kappa (J - 1)^2 / 2 (Pa, > 0 in compression)."""
	return fe.KAPPA * (1 - j)


def main() -> None:
	"""Draw the plateau of the homogeneous drained gel for three widths w (``out/fig_free_plateau_width``)."""
	case = json.loads((c.case_dir("free", c.FMAX_REF) / "case.json").read_text())
	fig, b = plt.subplots(figsize=(3.4, 2.6))
	jac = np.linspace(0.33, 1.0, 400)
	jac_grid = np.linspace(0.42, 0.999, 120)
	sk = fe.sigma_vol(jac) / 1e3
	(hs_,) = b.plot(jac, np.where(sk <= 2.7, sk, np.nan), color=c.INK, lw=1.8)
	(hq,) = b.plot(jac, quad(jac) / 1e3, color=c.MUTED, lw=1.2, ls=(0, (3, 1.5)))
	wcol = dict(zip((0.5, 0.3, 0.15), c.blue_red(3)[::-1]))
	handles, labels = [hs_], ["skeleton (resists), compaction energy"]
	for w, col in wcol.items():
		cw = dict(case, width_fl=w)
		(h,) = b.plot(jac_grid, fe.cells(jac_grid, c.FMAX_REF * 1e3, cw) / 1e3, color=col, lw=1.3)
		jx = fe.crossing(c.FMAX_REF * 1e3, cw, fe.sigma_vol)
		b.plot(jx, fe.sigma_vol(jx) / 1e3, "s", ms=3.8, color=col, mec=c.INK, mew=0.6, zorder=5)
		jq = fe.crossing(c.FMAX_REF * 1e3, cw, quad)
		if not np.isnan(jq) and jq >= 0.28:
			b.plot(jq, quad(jq) / 1e3, "D", ms=3.5, color=col, mec=c.MUTED, mew=0.6, zorder=5)
		handles.append(h)
		labels.append(rf"cells (pull), $w={w}$: plateau $J={jx:.2f}$")
		print(f"w = {w}: J compaction {jx:.3f}, quadratic {jq:.3f}")
	handles.append(hq)
	labels.append("skeleton, quadratic energy")
	b.legend(
		handles, labels, loc="upper right", bbox_to_anchor=(1.03, 1.05), fontsize=5.6, handlelength=1.8, frameon=False
	)
	b.axvline(fe.JC0, color=c.GRID, lw=0.8, ymax=2.7 / 4.3)
	b.text(fe.JC0 + 0.005, 0.03, r"$J_c$", color=c.MUTED, fontsize=6.5, transform=b.get_xaxis_transform())
	b.set_xlim(0.28, 1.0)
	b.set_ylim(0, 4.3)
	b.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
	b.spines["left"].set_bounds(0, 2.7)
	b.set_xlabel(r"volume ratio $J$")
	b.set_ylabel("mean stress (kPa)")
	b.set_title(rf"homogeneous drained gel, $T_{{\max}}={c.FMAX_REF}$ kPa", fontsize=6.8)
	c.save(fig, "fig_free_plateau_width")


if __name__ == "__main__":
	main()
