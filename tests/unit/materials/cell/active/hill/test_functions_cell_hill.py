"""Unit tests of the Hill-chain UFL functions: invariants, SEE, PEE, force--length and force--velocity laws.

Each UFL expression is evaluated on constants (or a homogeneous deformation) and compared with the scalar formula.
"""

import math
from typing import Any, Callable

import dolfin
import numpy as np
import pytest

from fenicsoft.materials.cell.active.hill import functions as hill

K_E, K_P = 200e3, 5e3
A, B, F_ECC = 0.25, 0.05, 1.8
GRAD_DEF = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1


@pytest.mark.parametrize("angle", [0.0, math.pi / 6, math.pi / 2])
def test_fibre_invariant_is_squared_fibre_stretch(
	angle: float, deform: Callable[..., tuple[Any, Any]], mean: Callable[..., float]
) -> None:
	r""":math:`I_4 = \mathbf f_0\cdot\mathbf C\mathbf f_0 = |\mathbf F\mathbf f_0|^2` (in-plane f0)."""
	kin, mesh = deform(GRAD_DEF)
	f0 = np.array([math.cos(angle), math.sin(angle), 0.0])
	inv4 = hill.fibre_invariant(kin, dolfin.Constant(tuple(f0)))
	expected = float(np.sum((np.asarray(GRAD_DEF) @ f0) ** 2))
	assert mean(inv4, mesh) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_fibre_invariant_floor(deform: Callable[..., tuple[Any, Any]], mean: Callable[..., float]) -> None:
	r"""Below the floor :math:`I_{4,f}`, :math:`I_4 = I_{4,f}` (here :math:`I_4 = 1.21 < I_{4,f} = 2`)."""
	kin, mesh = deform(np.diag([1.1, 1.0, 1.0]))
	inv4 = hill.fibre_invariant(kin, dolfin.Constant((1.0, 0.0, 0.0)), floor=2.0)
	assert mean(inv4, mesh) == pytest.approx(2.0, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(("inv4", "eps_a"), [(1.21, math.log(1.1)), (1.0, -0.2), (0.8, 0.0)])
def test_elastic_invariant(inv4: float, eps_a: float, mean: Callable[..., float]) -> None:
	r""":math:`I_{4e} = I_4 e^{-2\varepsilon_a}` (:math:`I_4 = 1.21`, :math:`e^{\varepsilon_a} = 1.1` give 1)."""
	inv4e = hill.elastic_invariant(dolfin.Constant(inv4), dolfin.Constant(eps_a))
	assert mean(inv4e) == pytest.approx(inv4 * math.exp(-2.0 * eps_a), rel=1e-14, abs=0.0)


@pytest.mark.parametrize("variant", hill.SEE_VARIANTS)
def test_see_natural_state(variant: str, mean: Callable[..., float]) -> None:
	"""T_e = Psi_e = 0 at I4e = 1, for every variant."""
	k_2e = 1.0 if variant == "exponential" else 0.0
	one = dolfin.Constant(1.0)
	assert mean(hill.tension_see(one, K_E, variant, k_2e)) == pytest.approx(0.0, rel=0.0, abs=1e-9)
	assert mean(hill.energy_see(one, K_E, variant, k_2e)) == pytest.approx(0.0, rel=0.0, abs=1e-9)


@pytest.mark.parametrize("variant", hill.SEE_VARIANTS)
def test_tension_see_is_energy_derivative(variant: str, mean: Callable[..., float]) -> None:
	"""T_e = 2 I4e dPsi_e/dI4e, checked by UFL differentiation at I4e = 1.2."""
	k_2e = 0.5 if variant == "exponential" else 0.0
	inv4e = dolfin.variable(dolfin.Constant(1.2))
	derivative = 2.0 * inv4e * dolfin.diff(hill.energy_see(inv4e, K_E, variant, k_2e), inv4e)
	assert mean(derivative) == pytest.approx(mean(hill.tension_see(inv4e, K_E, variant, k_2e)), rel=1e-10, abs=0.0)


def test_see_slack_in_compression(mean: Callable[..., float]) -> None:
	"""Tension-only SEE: T_e = 0 for I4e < 1."""
	assert mean(hill.tension_see(dolfin.Constant(0.8), K_E, "tension_only")) == pytest.approx(0.0, rel=0.0, abs=1e-9)


def _k_2p(variant: str) -> float:
	"""Stiffening exponent of the PEE: 0.5 for ``"exponential"``, unused (0) otherwise."""
	return 0.5 if variant == "exponential" else 0.0


@pytest.mark.parametrize("eps_a", [-0.1, 0.0, 0.1])
def test_pee_mooney_is_default_law(eps_a: float, mean: Callable[..., float]) -> None:
	r"""The default PEE is the Mooney law (behaviour unchanged).

	:math:`T_p = \tfrac{k_p}{4}(\lambda_a^2 - \lambda_a^{-2})`,
	:math:`\Psi_p = \tfrac{k_p}{8}(\lambda_a^2 + \lambda_a^{-2} - 2)`.
	"""
	eps = dolfin.Constant(eps_a)
	stretch_sq = math.exp(2.0 * eps_a)
	assert mean(hill.tension_pee(eps, K_P)) == pytest.approx(
		K_P / 4.0 * (stretch_sq - 1.0 / stretch_sq), rel=0.0, abs=1e-9
	)
	assert mean(hill.tension_pee(eps, K_P, "mooney")) == pytest.approx(
		mean(hill.tension_pee(eps, K_P)), rel=1e-14, abs=0.0
	)
	expected_energy = K_P / 8.0 * (stretch_sq + 1.0 / stretch_sq - 2.0)
	assert mean(hill.energy_pee(eps, K_P)) == pytest.approx(expected_energy, rel=0.0, abs=1e-9)


@pytest.mark.parametrize("variant", ["tension_only", "exponential"])
@pytest.mark.parametrize("eps_a", [-0.3, -0.05, 0.0])
def test_pee_slack_in_compression(variant: str, eps_a: float, mean: Callable[..., float]) -> None:
	r"""Non-Mooney PEE: :math:`T_p = \Psi_p = 0` for :math:`\lambda_a \le 1`."""
	eps = dolfin.Constant(eps_a)
	assert mean(hill.tension_pee(eps, K_P, variant, _k_2p(variant))) == pytest.approx(0.0, rel=0.0, abs=1e-9)
	assert mean(hill.energy_pee(eps, K_P, variant, _k_2p(variant))) == pytest.approx(0.0, rel=0.0, abs=1e-9)


@pytest.mark.parametrize("variant", ["tension_only", "exponential"])
def test_pee_tension_values(variant: str, mean: Callable[..., float]) -> None:
	r"""Taut non-Mooney PEE at :math:`\lambda_a = 1.1`.

	:math:`T_p = \tfrac{k_p}{2} I \langle I-1\rangle_+ e^{k_{2p}\langle I-1\rangle_+^2}`, :math:`I = \lambda_a^2`
	(:math:`k_{2p} = 0` for ``"tension_only"``).
	"""
	stretch_sq = 1.1**2
	k_2p = _k_2p(variant)
	expected = K_P / 2.0 * stretch_sq * (stretch_sq - 1.0) * math.exp(k_2p * (stretch_sq - 1.0) ** 2)
	tension = hill.tension_pee(dolfin.Constant(math.log(1.1)), K_P, variant, k_2p)
	assert mean(tension) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("variant", hill.PEE_VARIANTS)
def test_pee_initial_stiffness(variant: str, mean: Callable[..., float]) -> None:
	r""":math:`\mathrm dT_p/\mathrm d\varepsilon_a = k_p` just above :math:`\lambda_a = 1` (every variant)."""
	eps_a = dolfin.variable(dolfin.Constant(1e-9))
	slope = dolfin.diff(hill.tension_pee(eps_a, K_P, variant, _k_2p(variant)), eps_a)
	assert mean(slope) == pytest.approx(K_P, rel=1e-6, abs=0.0)


@pytest.mark.parametrize("variant", hill.PEE_VARIANTS)
@pytest.mark.parametrize("eps_a", [-0.1, 0.1])
def test_tension_pee_is_energy_derivative(variant: str, eps_a: float, mean: Callable[..., float]) -> None:
	r""":math:`T_p = \lambda_a\,\mathrm d\Psi_p/\mathrm d\lambda_a = \mathrm d\Psi_p/\mathrm d\varepsilon_a`."""
	eps = dolfin.variable(dolfin.Constant(eps_a))
	k_2p = _k_2p(variant)
	derivative = mean(dolfin.diff(hill.energy_pee(eps, K_P, variant, k_2p), eps))
	assert derivative == pytest.approx(mean(hill.tension_pee(eps, K_P, variant, k_2p)), rel=1e-10, abs=1e-9)


def test_force_length_peak(mean: Callable[..., float]) -> None:
	"""f_FL(lambda_opt) = 1."""
	assert mean(hill.force_length(dolfin.Constant(math.log(1.05)), 1.05, 0.3)) == pytest.approx(1.0, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
	("rate", "expected"),
	[
		(0.0, 1.0),  # isometric
		(-B / A, 0.0),  # v_max = b/A
		(-0.02, (1 + A) * B / (B + 0.02) - A),  # hyperbola
		(1e6, F_ECC),  # eccentric saturation
	],
)
def test_force_velocity_values(rate: float, expected: float, mean: Callable[..., float]) -> None:
	"""h(0) = 1, h(-b/A) = 0, hyperbola for D_a < 0, h -> f_ecc."""
	assert mean(hill.force_velocity(dolfin.Constant(rate), A, B, F_ECC)) == pytest.approx(expected, rel=0.0, abs=1e-5)


def test_force_velocity_c1_at_zero(mean: Callable[..., float]) -> None:
	"""h'(0-) = h'(0+) = (1 + A)/b (C1 junction of the concentric and eccentric branches)."""
	slope = (1 + A) / B
	step = 1e-7

	def h(rate: float) -> float:
		return mean(hill.force_velocity(dolfin.Constant(rate), A, B, F_ECC))

	assert (h(0.0) - h(-step)) / step == pytest.approx(slope, rel=1e-4, abs=0.0)
	assert (h(step) - h(0.0)) / step == pytest.approx(slope, rel=1e-4, abs=0.0)


def test_force_velocity_tangent_at_zero(mean: Callable[..., float]) -> None:
	"""UFL tangent at D_a = 0 exactly (first Newton iterate of a step): h'(0) = (1 + A)/b, not 0."""
	rate = dolfin.Constant(0.0)
	tangent = dolfin.diff(hill.force_velocity(rate, A, B, F_ECC), rate)
	assert mean(tangent) == pytest.approx((1 + A) / B, rel=1e-12, abs=0.0)


def test_unknown_variant() -> None:
	"""Unknown SEE or PEE variant raises, for the tension and the energy."""
	with pytest.raises(ValueError):
		hill.tension_see(dolfin.Constant(1.0), K_E, "nope")
	with pytest.raises(ValueError):
		hill.energy_see(dolfin.Constant(1.0), K_E, "nope")
	with pytest.raises(ValueError):
		hill.tension_pee(dolfin.Constant(0.0), K_P, "nope")
	with pytest.raises(ValueError):
		hill.energy_pee(dolfin.Constant(0.0), K_P, "nope")
