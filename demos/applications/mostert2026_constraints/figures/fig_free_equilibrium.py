#!/usr/bin/env python3
r"""Figure: why the compaction of the free disc reaches a plateau, and what sets its level.

Drained, homogeneous and isotropic free gel (p = 0): the mean stress pulled by the cells must be resisted by the
skeleton alone,

    skeleton (resists):  sigma_S(J) = kappa (1 - J_c)(1 - J)/(J - J_c),  J_c = Phi_s0 + Phi_c = 0.30,
    cells (pull):        sigma_c(J) = Phi_c T_e(J) / (3 J),  Phi_c = 0.05,

with T_e(J) from the isometric equilibrium of the Hill chain when every cell is stretched by lambda = J^(1/3)
(isotropic shrinkage, cells not reoriented). The gel stops compacting where the two curves cross.

(a) Effect of f_max (w = 0.15): skeleton (black) and cells for the seven levels of the sweep (colour bar). Filled
    squares: crossings of this homogeneous model. Open circles: the finite element simulation of the free disc 2 min
    after the activation, at (<J>, <Phi_c><T_e>/(3<J>)), joined to the crossing of the same f_max. The simulated points
    lie
    on the skeleton curve (drained equilibrium) but at a lower stress than the crossings: the cells compress the gel
    along themselves, shorten more than J^(1/3) and pull less than in the homogeneous model.
    (b) is computed with the homogeneous model only (no simulation with w = 0.3, 0.5).
(b) Effect of the width w of the force-length relation (f_max = 80 kPa): cells for w = 0.15, 0.3, 0.5; skeleton with
    the compaction energy (black) and with a quadratic energy kappa (J - 1)^2 / 2 (grey, no barrier). Dots: crossings,
    labelled with J.
(c) Free disc at f_max = 80 kPa vs time: permeability ratio <k/k0> (Holmes-Mow, m = 2), tangent bulk stiffness of the
    skeleton relative to kappa, ((1 - J_c)/(J - J_c))^2, and their product (relative consolidation coefficient).

Data: .dat files and ``common.time_series`` (cached). Usage: ``python3 fig_free_equilibrium.py``.
"""

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, cast

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

KAPPA = 1417.0
JC0 = 0.30
PHI_C0 = 0.05


def sigma_vol(jac: Any, jac_c: Any = JC0) -> Any:
	"""Volumetric stress of the skeleton (compaction energy), > 0 in compression (Pa)."""
	return KAPPA * (1 - jac_c) * (1 - jac) / (jac - jac_c)


def see_tension(lam_e: Any, k_e: float) -> Any:
	r"""Mooney SEE tension :math:`\tfrac{k_e}{4}(\lambda_e^2 - \lambda_e^{-2})` (Pa)."""
	i = lam_e**2
	return 0.25 * k_e * (i - 1 / i)


def isometric_te(lam: float, fmax: float, case: Dict[str, Any]) -> float:
	"""T_e of the Hill chain in isometric equilibrium at the tissue stretch lam (< 1: tension-only PEE slack)."""
	w, lopt, ke = case["width_fl"], case["lmbda_opt"], case["k_e"]

	def g(la: float) -> float:
		return fmax * np.exp(-(((la - lopt) / w) ** 2)) - see_tension(lam / la, ke)

	return float(see_tension(lam / cast(float, brentq(g, 0.3 * lam, lam)), ke))


def cells(jac: Any, fmax: float, case: Dict[str, Any]) -> c.Array:
	"""Mean active stress of the cells (Pa)."""
	return np.array([PHI_C0 * isometric_te(j ** (1 / 3), fmax, case) / (3 * j) for j in np.atleast_1d(jac)])


def crossing(fmax: float, case: Dict[str, Any], skeleton: Callable[[Any], Any] = sigma_vol) -> float:
	"""J where the skeleton balances the cells (NaN if no crossing above J = 0.1)."""

	def f(j: float) -> float:
		return float(skeleton(j) - cells(j, fmax, case)[0])

	lo = JC0 + 0.005 if skeleton is sigma_vol else 0.1
	return cast(float, brentq(f, lo, 0.999)) if f(lo) * f(0.999) < 0 else float("nan")


def main() -> None:
	"""Draw the homogeneous drained equilibrium and the free-disc histories (``out/fig_free_equilibrium``)."""
	case = json.loads((c.case_dir("free", c.FMAX_REF) / "case.json").read_text())
	colors = c.fmax_colors()
	fig, (a, b, cc) = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.75, "width_ratios": [1, 1, 1]})
	jac = np.linspace(0.33, 1.0, 400)
	jac_grid = np.linspace(0.42, 0.999, 120)

	# (a) f_max
	a.plot(jac, sigma_vol(jac) / 1e3, color=c.INK, lw=1.8)
	a.text(0.56, 2.15, "skeleton\n(resists)", fontsize=6.5, ha="left")
	for fm in c.FMAX_KPA:
		a.plot(jac_grid, cells(jac_grid, fm * 1e3, case) / 1e3, color=colors[fm], lw=1.0)
		d, ts = c.read_dat("free", fm), c.time_series("free", fm)
		jac_mean, t_e = c.at_time(d, "mean_jacobian", 120.0), c.at_time(d, "mean_tension_see", 120.0)
		phic = ts["Phi_c"][np.argmin(np.abs(ts["t"] - 120.0))]
		a.plot(
			jac_mean, phic * t_e / (3 * jac_mean) / 1e3, "o", ms=3.8, mfc="white", color=colors[fm], mew=1.1, zorder=6
		)
		jx = crossing(fm * 1e3, case)
		a.plot(jx, sigma_vol(jx) / 1e3, "s", ms=3.8, color=colors[fm], mec=c.INK, mew=0.5, zorder=5)
		a.annotate(
			"",
			xy=(jac_mean, phic * t_e / (3 * jac_mean) / 1e3),
			xytext=(jx, sigma_vol(jx) / 1e3),
			arrowprops=dict(arrowstyle="-", color=colors[fm], lw=0.6, ls=":"),
			zorder=4,
		)
	a.text(0.75, 1.85, "cells (pull)", fontsize=6.5, ha="center", va="bottom")
	a.plot([], [], "s", ms=3.8, color=c.MUTED, mec=c.INK, mew=0.5, label="model crossing")
	a.plot([], [], "o", ms=3.8, mfc="white", color=c.MUTED, mew=1.1, label="simulation, 2 min")
	a.legend(loc="upper right", fontsize=5.4, borderaxespad=0.1, handletextpad=0.3)
	a.axvline(JC0, color=c.GRID, lw=0.8)
	a.text(JC0 + 0.005, 0.03, r"$J_c$", color=c.MUTED, fontsize=6.5, transform=a.get_xaxis_transform())
	a.set_xlim(0.28, 1.0)
	a.set_ylim(0, 3.0)
	a.set_xlabel(r"volume ratio $J$")
	a.set_ylabel("mean stress (kPa)")
	a.set_title("effect of $f_{\\max}$ ($w=0.15$)\nhomogeneous model vs simulation", fontsize=6.6)
	cax = a.inset_axes([1.03, 0.05, 0.035, 0.6])
	bar = c.fmax_colorbar(fig, a, cax=cax, label="")
	bar.ax.tick_params(labelsize=5.5)
	cax.set_title("$f_{\\max}$\n(kPa)", fontsize=6)
	c.panel_label(a, "a", y=1.13)

	# (b) width w
	sk = sigma_vol(jac) / 1e3
	(hs_,) = b.plot(jac, np.where(sk <= 2.7, sk, np.nan), color=c.INK, lw=1.8)  # cut below the legend

	def quad(j: Any) -> Any:
		return KAPPA * (1 - j)

	(hq,) = b.plot(jac, quad(jac) / 1e3, color=c.MUTED, lw=1.2, ls=(0, (3, 1.5)))
	wcol = dict(zip((0.5, 0.3, 0.15), c.blue_red(3)[::-1]))
	handles, labels = [hs_], ["skeleton, compaction energy"]
	for w, col in wcol.items():
		cw = dict(case, width_fl=w)
		cw_curve = cells(jac_grid, c.FMAX_REF * 1e3, cw) / 1e3
		(h,) = b.plot(jac_grid, cw_curve, color=col, lw=1.3, marker="s", ms=3.5, mec=c.INK, mew=0.6, markevery=[])
		jx = crossing(c.FMAX_REF * 1e3, cw, sigma_vol)
		b.plot(jx, sigma_vol(jx) / 1e3, "s", ms=3.5, color=col, mec=c.INK, mew=0.6, zorder=5)
		handles.append(h)
		labels.append(rf"$w={w}$: $J={jx:.2f}$")
		jq = crossing(c.FMAX_REF * 1e3, cw, quad)
		if not np.isnan(jq) and jq >= 0.28:
			b.plot(jq, quad(jq) / 1e3, "D", ms=3.5, color=col, mec=c.MUTED, mew=0.6, zorder=5)
	handles.append(hq)
	labels.append("quadratic energy")
	b.legend(
		handles,
		labels,
		loc="upper right",
		bbox_to_anchor=(1.03, 1.03),
		fontsize=5.8,
		handlelength=1.8,
		borderaxespad=0.2,
		frameon=False,
	)
	b.axvline(JC0, color=c.GRID, lw=0.8, ymax=2.7 / 4.3)
	b.set_xlim(0.28, 1.0)
	b.set_ylim(0, 4.3)  # headroom for the legend
	b.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
	b.spines["left"].set_bounds(0, 2.7)
	b.set_xlabel(r"volume ratio $J$")
	b.set_title(rf"effect of $w$ ($f_{{\max}}={c.FMAX_REF}$ kPa)" + "\nhomogeneous model only", fontsize=6.6)
	b.set_ylabel("mean stress (kPa)")
	c.panel_label(b, "b", y=1.13)

	# (c) permeability and stiffness, free disc
	d, ts = c.read_dat("free", c.FMAX_REF), c.time_series("free", c.FMAX_REF)
	t = d["time_si"]
	jac_c = c.PHI_S0 + np.interp(t, ts["t"], ts["Phi_c"])
	stiff = ((1 - jac_c) / (d["mean_jacobian"] - jac_c)) ** 2
	k = d["mean_permeability_ratio"]
	tt = np.maximum(t, 0.05)
	cc.plot(tt, stiff, color=c.BLUE_RED[-1], lw=1.3)
	cc.plot(tt, k, color=c.BLUE_RED[0], lw=1.3)
	cc.plot(tt, k * stiff, color=c.INK, lw=1.0, ls=(0, (3, 1.5)))
	cc.text(0.12, 2.7, "bulk stiffness / $\\kappa$", color=c.BLUE_RED[-1], fontsize=6.3, va="bottom")
	cc.text(3e3, k[-1] + 0.15, r"permeability $k/k_0$", color=c.BLUE_RED[0], fontsize=6.3, va="bottom")
	cc.text(3e3, 1.12, "product (consolidation)", color=c.INK, fontsize=6.3, va="bottom")
	cc.set_xscale("log")
	cc.set_xlim(0.1, 2 * c.T48)
	cc.set_xticks([1, 60, 3600, 86400])
	cc.set_xticklabels(["1 s", "1 min", "1 h", "1 day"])
	cc.set_ylim(0, 4)
	cc.axhline(1, color=c.GRID, lw=0.6, zorder=0)
	cc.set_xlabel("time since the activation")
	cc.set_ylabel("ratio to the initial value")
	cc.set_title(rf"free disc, $f_{{\max}}={c.FMAX_REF}$ kPa" + "\nsimulation", fontsize=6.6)
	c.panel_label(cc, "c", y=1.13)
	c.save(fig, "fig_free_equilibrium")
	for w in (0.15, 0.3, 0.5):
		cw = dict(case, width_fl=w)
		print(
			"w",
			w,
			"J compaction",
			round(crossing(c.FMAX_REF * 1e3, cw), 3),
			"J quadratic",
			round(crossing(c.FMAX_REF * 1e3, cw, quad), 3),
		)
	for cs in ("held", "pillars_A", "pillars_B"):
		dd, tss = c.read_dat(cs, c.FMAX_REF), c.time_series(cs, c.FMAX_REF)
		jc = c.PHI_S0 + np.interp(dd["time_si"], tss["t"], tss["Phi_c"])
		prod = dd["mean_permeability_ratio"] * ((1 - jc) / (dd["mean_jacobian"] - jc)) ** 2
		print(cs, "product min/max", round(prod.min(), 3), round(prod.max(), 3))
	print("free product min/max", round((k * stiff).min(), 3), round((k * stiff).max(), 3))


if __name__ == "__main__":
	main()
