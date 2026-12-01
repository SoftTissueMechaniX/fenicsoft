r"""Cell law of a sweep case: isometric tension of the Hill chain and its components vs the stretches.

With :math:`\alpha = 1` and no rate (:math:`h = 1`, :math:`\eta_0 = 0`), the contractile branch carries

.. math::
	T(\lambda_a) = \underbrace{f_{max} f_{FL}(\lambda_a)}_{\text{CE}}
	+ \underbrace{T_p(\lambda_a)}_{\text{PEE}}, \qquad f_{FL} = e^{-((\lambda_a - \lambda_{opt})/W)^2},

balanced by the SEE, :math:`T_e(\lambda_e) = T`, :math:`\lambda_e = \lambda_{fibre}/\lambda_a`. PEE and SEE laws
(``pee_variant``, Mooney SEE), with :math:`I = \lambda^2`:

.. math::
	T^{mooney} = \tfrac{k}{4}(I - I^{-1}), \quad
	T^{tension\_only} = \tfrac{k}{2} I \langle I - 1\rangle_+, \quad
	T^{exponential} = \tfrac{k}{2} I \langle I - 1\rangle_+ e^{k_2 \langle I - 1\rangle_+^2}.

Reference: Mostert et al. 2026 (Table S2), :math:`\sigma = \sigma_{max}\,[e^{-(\varepsilon/\varepsilon_0)^2}
+ \langle\varepsilon\rangle_+^2/\varepsilon_1^2]`, :math:`\varepsilon = \lambda - 1`, :math:`\varepsilon_0 = 0.12`,
:math:`\varepsilon_1 = 0.17`, drawn with :math:`\sigma_{max} = f_{max}` (shape comparison only).

Run serially, never inside the MPI solve: a figure drawn on rank 0 after the solve (``finally`` + barrier) deadlocked
the runs (the other ranks wait in the barrier while rank 0's allocations trigger the garbage collection of the
PETSc/MUMPS solver, whose destruction is collective). ``python3 cell_law_plot.py`` (in a case folder) reads
``case.json`` and draws into every ``outputs_*/images/`` folder.

Output: ``<folder>/cell_law.png``: (A) :math:`T` and its components vs :math:`\lambda_a`; (B) SEE :math:`T_e` vs
:math:`\lambda_e`, with :math:`f_{max}` marked. Pure numpy/matplotlib (no dolfin): callable on rank 0 only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

MOSTERT_EPS0 = 0.12
MOSTERT_EPS1 = 0.17


def fibre_law(stretch: ArrayLike, stiffness: float, variant: str, k_2: float = 0.0) -> NDArray[np.float64]:
	r"""SEE/PEE tension :math:`T(\lambda)` (Pa) of ``variant`` (module docstring).

	Args:
	    stretch: :math:`\lambda`.
	    stiffness: :math:`k` (Pa).
	    variant: ``"mooney"``, ``"tension_only"`` or ``"exponential"``.
	    k_2: Exponent of ``"exponential"``.

	Returns:
	    Tension (Pa).

	Raises:
	    ValueError: Unknown variant.
	"""
	inv = np.asarray(stretch, dtype=np.float64) ** 2
	if variant == "mooney":
		return 0.25 * stiffness * (inv - 1.0 / inv)
	excess = np.clip(inv - 1.0, 0.0, None)
	if variant == "tension_only":
		return 0.5 * stiffness * inv * excess
	if variant == "exponential":
		return 0.5 * stiffness * inv * excess * np.exp(k_2 * excess**2)
	raise ValueError(f"Unknown variant '{variant}'.")


def plot_cell_law(case: Mapping[str, Any], folder: Path, see_variant: str = "mooney") -> Path:
	r"""Draw the cell law of ``case`` into ``folder/cell_law.png``.

	Args:
	    case: ``f_max``, ``lmbda_opt``, ``width_fl``, ``k_e``, ``k_p``, ``pee_variant``, ``k_2p`` (SI).
	    folder: Output folder (created if missing).
	    see_variant: SEE law of the run.

	Returns:
	    Path of the figure.
	"""
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	f_max, lmbda_opt, width = case["f_max"], case["lmbda_opt"], case["width_fl"]
	lam = np.linspace(0.6, 1.5, 1801)
	active = f_max * np.exp(-(((lam - lmbda_opt) / width) ** 2))
	pee = fibre_law(lam, case["k_p"], case["pee_variant"], case["k_2p"])
	eps = lam - 1.0
	mostert = f_max * (np.exp(-((eps / MOSTERT_EPS0) ** 2)) + (np.clip(eps, 0.0, None) / MOSTERT_EPS1) ** 2)
	kpa = 1e-3

	ink, muted, grid = "#0b0b0b", "#52514e", "#e6e5e0"
	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="#fcfcfb")
	for ax in (ax1, ax2):
		ax.set_facecolor("#fcfcfb")
		ax.grid(color=grid, lw=0.8)
		ax.set_axisbelow(True)
		ax.spines[["top", "right"]].set_visible(False)
		ax.axhline(0.0, color=ink, lw=0.8)

	ax1.plot(lam, active * kpa, color="#2a78d6", lw=2, label=r"active CE $f_{max} f_{FL}$")
	ax1.plot(lam, pee * kpa, color="#eb6834", lw=2, ls="--", label=f"PEE ({case['pee_variant']})")
	ax1.plot(lam, (active + pee) * kpa, color="#1baf7a", lw=2.5, label="total CE + PEE")
	ax1.plot(lam, mostert * kpa, color="#eda100", lw=2, ls=":", label=r"Mostert, $\sigma_{max} = f_{max}$")
	ax1.axvline(lmbda_opt, color=muted, lw=0.8, ls="--")
	ax1.text(lmbda_opt + 0.01, 0.03, r"$\lambda_{opt}$", color=muted, transform=ax1.get_xaxis_transform())
	ax1.set_xlim(lam[0], lam[-1])
	ax1.set_ylim(-0.2 * f_max * kpa, 2.5 * f_max * kpa)
	ax1.set_xlabel(r"$\lambda_a$ (contractile element)")
	ax1.set_ylabel("isometric tension per cell (kPa)")
	ax1.set_title("A. Contractile branch (α = 1, isometric)", loc="left", color=ink, fontweight="bold")
	ax1.legend(frameon=False, fontsize=8, loc="upper left")

	lam_e = np.linspace(0.9, 1.5, 1201)
	see = fibre_law(lam_e, case["k_e"], see_variant)
	ax2.plot(lam_e, see * kpa, color="#6250d6", lw=2, label=f"SEE ({see_variant}), $k_e$ = {case['k_e'] * kpa:.0f} kPa")
	ax2.axhline(f_max * kpa, color=muted, lw=0.8, ls=":")
	lam_e_fmax = lam_e[np.argmin(np.abs(see - f_max))]
	ax2.axvline(lam_e_fmax, color=muted, lw=0.8, ls=":")
	ax2.text(0.91, f_max * kpa, r" $f_{max}$", color=muted, va="bottom")
	ax2.text(lam_e_fmax + 0.005, 0.03, f"λ_e = {lam_e_fmax:.3f}", color=muted, transform=ax2.get_xaxis_transform())
	ax2.set_xlim(lam_e[0], lam_e[-1])
	ax2.set_ylim(-0.5 * f_max * kpa, 2.5 * f_max * kpa)
	ax2.set_xlabel(r"$\lambda_e$ (series element)")
	ax2.set_ylabel("tension (kPa)")
	ax2.set_title("B. Series element (equilibrium: T_e = T)", loc="left", color=ink, fontweight="bold")
	ax2.legend(frameon=False, fontsize=8, loc="upper left")

	fig.text(
		0.01,
		0.01,
		f"f_max = {f_max * kpa:.0f} kPa, λ_opt = {lmbda_opt}, W = {width}, k_p = {case['k_p'] * kpa:.0f} kPa "
		f"({case['pee_variant']}, k_2p = {case['k_2p']}), k_e = {case['k_e'] * kpa:.0f} kPa. "
		f"Tension per unit cell volume (× Φ_c for the tissue). Mostert: ε₀ = {MOSTERT_EPS0}, "
		f"ε₁ = {MOSTERT_EPS1}.",
		fontsize=8,
		color=muted,
	)
	fig.tight_layout(rect=(0, 0.04, 1, 1))
	folder.mkdir(parents=True, exist_ok=True)
	path = folder / "cell_law.png"
	fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
	plt.close(fig)
	return path


def main(case_file: Path = Path("./case.json")) -> None:
	"""Draw the cell law of the case into every ``outputs_*/images/`` folder next to ``case_file``.

	Args:
	    case_file: ``case.json`` of the case.
	"""
	case = json.loads(case_file.read_text())
	for images in sorted(case_file.parent.glob("outputs_*/images")):
		print(plot_cell_law(case, images))


if __name__ == "__main__":
	main()
