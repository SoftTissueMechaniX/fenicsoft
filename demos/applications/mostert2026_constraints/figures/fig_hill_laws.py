#!/usr/bin/env python3
r"""Figure (new, 2026-12-11): the two functions of the contractile element, eq. (ce-law) and (hill-h) of the article.

(a) Force--length relation :math:`f_{FL}(\lambda_a)=\exp[-((\lambda_a-\lambda_{opt})/w)^2]` for the width of the
    simulations, w = 0.15 (thick), and the wider relations discussed in the article, w = 0.3 and 0.5 (thin).
(b) Force--velocity relation :math:`h(D_a)`: Hill's hyperbola in shortening (D_a < 0), down to h = 0 at the
    maximal shortening rate -b/A, and the saturating eccentric branch in lengthening (D_a > 0), towards f_ecc.

Parameters: lambda_opt and w from ``case.json`` of the reference pillar case; A, b, f_ecc of Table 1 of the article
(they are not stored in ``case.json``). Usage: ``python3 fig_hill_laws.py`` -> ``out/fig_hill_laws.pdf|png``.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

A, B, F_ECC = 0.25, 0.05, 1.8  # Hill constants (b in 1/s) and eccentric saturation, Table 1


def h(da: np.ndarray) -> np.ndarray:
	"""Force--velocity function of the article, eq. (hill-h)."""
	be = (F_ECC - 1.0) * B / (1.0 + A)
	short = (1.0 + A) * B / (B - np.minimum(da, 0.0)) - A
	length = F_ECC - (F_ECC - 1.0) * be / (be + np.maximum(da, 0.0))
	return np.where(da <= 0.0, short, length)


def main() -> None:
	"""Draw f_FL(lambda_a) and h(D_a) (``out/fig_hill_laws``)."""
	case = json.loads((c.case_dir("pillars_A", c.FMAX_REF) / "case.json").read_text())
	lopt, w_ref = case["lmbda_opt"], case["width_fl"]
	fig, (a, b) = plt.subplots(1, 2, figsize=(6.0, 2.3), gridspec_kw={"wspace": 0.35})
	lam = np.linspace(0.4, 1.6, 600)
	for w, lw, col in ((0.5, 0.9, c.BLUE_RED[1]), (0.3, 0.9, c.BLUE_RED[2]), (w_ref, 1.6, c.INK)):
		a.plot(lam, np.exp(-(((lam - lopt) / w) ** 2)), color=col, lw=lw, label=rf"$w={w:g}$")
	a.axvline(lopt, color=c.GRID, lw=0.6, zorder=0)
	a.text(lopt + 0.01, 1.03, r"$\lambda_{\mathrm{opt}}$", fontsize=6.5, color=c.MUTED)
	a.set_xlabel(r"stretch of the contractile element $\lambda_a$")
	a.set_ylabel(r"$f_{FL}(\lambda_a)$")
	a.set_ylim(0, 1.12)
	a.legend(loc="upper left", fontsize=6)
	c.panel_label(a, "a")

	vmax = B / A
	da = np.linspace(-vmax, 2 * vmax, 800)
	b.plot(da, h(da), color=c.INK, lw=1.6)
	b.axhline(1.0, color=c.GRID, lw=0.6, zorder=0)
	b.axhline(F_ECC, color=c.MUTED, lw=0.6, ls=":")
	b.axvline(0.0, color=c.GRID, lw=0.6, zorder=0)
	b.text(2 * vmax, F_ECC + 0.03, r"$f_{\mathrm{ecc}}$", ha="right", va="bottom", fontsize=6.5, color=c.MUTED)
	b.text(-vmax, 0.05, r"$-b/A$", ha="left", va="bottom", fontsize=6.5, color=c.MUTED)
	b.text(-0.5 * vmax, 1.45, "shortening", ha="center", fontsize=6.5, color=c.MUTED)
	b.text(1.0 * vmax, 0.55, "lengthening", ha="center", fontsize=6.5, color=c.MUTED)
	b.set_xlabel(r"stretching rate $D_a$ (s$^{-1}$)")
	b.set_ylabel(r"$h(D_a)$")
	b.set_xlim(-vmax, 2 * vmax)
	b.set_ylim(0, 2.0)
	c.panel_label(b, "b")
	c.save(fig, "fig_hill_laws")


if __name__ == "__main__":
	main()
