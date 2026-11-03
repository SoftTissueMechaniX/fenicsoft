r"""Unit tests for the isotropic exponential (Demiray) law: parameters, closed-form values. Requires ``dolfin``."""

from typing import Any, Callable

import dolfin
import numpy as np
import pytest

from fenicsoft.materials.iso.exponential import (
	Constitutive,
	Parameters,
)

# =============================================================================
# Tests: Parameters
# =============================================================================


def test_parameters_initialization() -> None:
	r"""Parameters stores ``k1`` and ``k2``, floats as ``dolfin.Constant``."""
	params = Parameters(k1=15.0, k2=5.0)

	assert isinstance(params.k1, dolfin.Constant) and isinstance(params.k2, dolfin.Constant)
	assert float(params.k1) == 15.0
	assert float(params.k2) == 5.0


@pytest.mark.parametrize("k2", [0.0, -1.0, 0])
def test_parameters_reject_non_positive_k2(k2: float) -> None:
	r"""A number :math:`k_2 \le 0` raises ``ValueError`` (:math:`\Psi` divides by :math:`k_2`)."""
	with pytest.raises(ValueError, match="k2 > 0"):
		Parameters(k1=1.0, k2=k2)


def test_parameters_reject_non_positive_k2_constant() -> None:
	r"""A scalar ``dolfin.Constant`` with :math:`k_2 \le 0` raises ``ValueError``."""
	with pytest.raises(ValueError, match="k2 > 0"):
		Parameters(k1=1.0, k2=dolfin.Constant(-2.0))


def test_parameters_accept_positive_k2_constant() -> None:
	r"""A scalar ``dolfin.Constant`` with :math:`k_2 > 0` is accepted."""
	params = Parameters(k1=1.0, k2=dolfin.Constant(2.0))
	assert float(params.k2) == 2.0


def test_parameters_do_not_check_spatial_k2() -> None:
	r"""A spatial ``k2`` (``dolfin.Function``) is not checked at construction, even with values :math:`\le 0`."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	k2_field = dolfin.interpolate(dolfin.Constant(-1.0), dolfin.FunctionSpace(mesh, "DG", 0))

	params = Parameters(k1=1.0, k2=k2_field)

	assert params.k2 is k2_field


# =============================================================================
# Tests: Constitutive Law on a homogeneous deformation
# =============================================================================

K1, K2 = 10.0, 2.0
GRAD_DEF = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1


@pytest.fixture
def demiray(deform: Callable[..., tuple[Any, Any]]) -> tuple[Constitutive, Any]:
	r"""Exponential law (:math:`k_1 = 10`, :math:`k_2 = 2`) on :data:`GRAD_DEF`, and its mesh."""
	kin, mesh = deform(GRAD_DEF)
	return Constitutive(kinematics=kin, parameters=Parameters(k1=K1, k2=K2)), mesh


def test_constitutive_values(
	demiray: tuple[Constitutive, Any], ref_kin: Callable[..., Any], mean: Callable[..., float], tensor_mean: Callable
) -> None:
	r"""Closed forms on :data:`GRAD_DEF` (:math:`d = 3`).

	.. math::
		\Psi = \frac{k_1}{2k_2}\left(e^{k_2(\bar I_C - 3)} - 1\right), \quad
		\mathbf S = k_1 e^{k_2(\bar I_C - 3)} J^{-2/3}\left(\mathbf I - \tfrac13 I_C\mathbf C^{-1}\right), \quad
		\mathbf P = \mathbf F\mathbf S, \quad \boldsymbol\sigma = \mathbf P\mathbf F^T/J
	"""
	law, mesh = demiray
	ref = ref_kin(GRAD_DEF)
	stiffening = np.exp(K2 * (ref.IC_bar - 3.0))
	ener = K1 / (2.0 * K2) * (stiffening - 1.0)
	pk2 = K1 * stiffening * ref.J ** (-2.0 / 3.0) * (ref.I - ref.IC / 3.0 * ref.C_inv)
	pk1 = ref.F @ pk2

	assert mean(law.ener, mesh) == pytest.approx(ener, rel=1e-12, abs=0.0)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), pk1, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), pk1 @ ref.F.T / ref.J, rtol=1e-12, atol=1e-12)


def test_isochoric_dilatation_is_stress_free(
	dilate: Callable[[float], tuple[Any, Any]], mean: Callable[..., float], tensor_mean: Callable
) -> None:
	r"""Pure dilatation (:math:`\bar I_C = 3`): :math:`\Psi = 0` and :math:`\mathbf S = \mathbf 0` for any :math:`J`."""
	kin, mesh = dilate(1.3)
	law = Constitutive(kinematics=kin, parameters=Parameters(k1=K1, k2=K2))
	assert mean(law.ener, mesh) == pytest.approx(0.0, rel=0.0, abs=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), np.zeros((3, 3)), rtol=0.0, atol=1e-12)


def test_small_k2_tends_to_neo_hooke(
	deform: Callable[..., tuple[Any, Any]], ref_kin: Callable[..., Any], mean: Callable[..., float]
) -> None:
	r""":math:`k_2 \to 0`: :math:`\Psi \to \tfrac{k_1}{2}(\bar I_C - 3)` (neo-Hooke, :math:`\mu = k_1`)."""
	kin, mesh = deform(GRAD_DEF)
	law = Constitutive(kinematics=kin, parameters=Parameters(k1=K1, k2=1e-6))
	ref = ref_kin(GRAD_DEF)
	assert mean(law.ener, mesh) == pytest.approx(0.5 * K1 * (ref.IC_bar - 3.0), rel=1e-6, abs=0.0)


def test_pk1_derives_from_energy(demiray: tuple[Constitutive, Any], virtual_work: Callable) -> None:
	r""":math:`D\Psi[\mathbf u](\delta\mathbf u) = \int \mathbf P : \nabla\delta\mathbf u` (UFL derivative)."""
	energy_derivative, work = virtual_work(*demiray)
	assert energy_derivative == pytest.approx(work, rel=1e-12, abs=1e-12)
