#!/usr/bin/env python3
r"""Figure: isometric law of the Hill chain used in the sweep (tension-only PEE), against Mostert et al. 2026.

(a) Tension of the contractile branch at full activation and zero rate vs the stretch of the contractile element:
    :math:`f_{\max} f_{FL}(\lambda_a)` (CE), :math:`T_p(\lambda_a)` (PEE, tension only) and their sum, for
    ``FMAX_REF``; dashed: the fibre law of Mostert et al. (Table S2),
    :math:`\sigma_{\max}[e^{-(\varepsilon/\varepsilon_0)^2}+\langle\varepsilon\rangle_+^2/\varepsilon_1^2]`,
    :math:`\varepsilon=\lambda-1`, drawn with :math:`\sigma_{\max}=f_{\max}` (shape comparison).
(b) Series element :math:`T_e(\lambda_e)`; dots: :math:`\lambda_e` at which :math:`T_e=f_{\max}` for every level of
    the sweep (how far the SEE departs from Mostert's rigid link).

Parameters read from ``case.json`` of the reference pillar case. Usage: ``python3 fig_cell_law.py``.
"""

import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

EPS0, EPS1 = 0.12, 0.17  # Mostert et al. 2026, Table S2


def mooney(stretch: c.Array | float, k: float) -> Any:
	r"""Mooney SEE tension :math:`\tfrac{k}{4}(\lambda^2 - \lambda^{-2})` (Pa)."""
	i = stretch**2
	return 0.25 * k * (i - 1.0 / i)


def tension_only(stretch: c.Array | float, k: float) -> Any:
	r"""Tension-only PEE :math:`\tfrac{k}{2}\lambda^2\langle\lambda^2 - 1\rangle_+` (Pa)."""
	i = stretch**2
	return 0.5 * k * i * np.clip(i - 1.0, 0.0, None)


def main() -> None:
	"""Draw the cell law of the reference case and the SEE stretch at every level (``out/fig_cell_law``)."""
	case = json.loads((c.case_dir("pillars_A", c.FMAX_REF) / "case.json").read_text())
	fmax, lopt, w, ke, kp = (case[k] for k in ("f_max", "lmbda_opt", "width_fl", "k_e", "k_p"))
	lam = np.linspace(0.6, 1.3, 600)
	ce = fmax * np.exp(-(((lam - lopt) / w) ** 2))
	pee = tension_only(lam, kp)
	eps = lam - 1.0
	ref = fmax * (np.exp(-((eps / EPS0) ** 2)) + np.clip(eps, 0, None) ** 2 / EPS1**2)

	fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw={"wspace": 0.35})
	ax = axes[0]
	ax.plot(lam, ce / 1e3, color="#1f4e9c", label=r"CE: $f_{\max} f_{FL}(\lambda_a)$")
	ax.plot(lam, pee / 1e3, color="#7a3f98", label=r"PEE: $T_p$ (tension only)")
	ax.plot(lam, (ce + pee) / 1e3, color=c.INK, lw=1.6, label="CE + PEE")
	ax.plot(lam, ref / 1e3, color="#d9622b", ls=(0, (4, 2)), label="Mostert et al. (shape)")
	ax.axvline(1.0, color=c.GRID, lw=0.6, zorder=0)
	ax.set_xlim(0.6, 1.3)
	ax.set_ylim(0, 3.2 * fmax / 1e3)
	ax.set_xlabel(r"stretch of the contractile element $\lambda_a$")
	ax.set_ylabel("tension (kPa)")
	ax.set_title(
		rf"$f_{{\max}}={fmax / 1e3:.0f}$ kPa, $\lambda_{{opt}}={lopt:g}$, $w={w:g}$, $k_p={kp / 1e6:g}$ MPa",
		fontsize=6.5,
	)
	ax.legend(loc="upper left")
	c.panel_label(ax, "a")

	ax = axes[1]
	le = np.linspace(0.9, 1.3, 400)
	ax.plot(le, mooney(le, ke) / 1e3, color=c.INK, label=rf"SEE, $k_e={ke / 1e6:g}$ MPa")
	colors = c.fmax_colors()
	from scipy.optimize import brentq

	for f in c.FMAX_KPA:

		def excess(s: float, level: float = f * 1e3) -> float:
			return float(mooney(s, ke)) - level

		x = cast(float, brentq(excess, 1.0, 2.0))
		ax.plot([x], [f], "o", ms=3.5, color=colors[f])
		ax.plot([0.9, x], [f, f], color=colors[f], lw=0.5)
	ax.set_xlim(0.95, 1.3)
	ax.set_ylim(0, 200)
	ax.set_xlabel(r"stretch of the series element $\lambda_e$")
	ax.set_ylabel(r"$T_e$ (kPa)")
	ax.legend(loc="upper left")
	c.fmax_colorbar(fig, ax, fraction=0.05, pad=0.02)
	c.panel_label(ax, "b")
	c.save(fig, "fig_cell_law")


if __name__ == "__main__":
	main()
