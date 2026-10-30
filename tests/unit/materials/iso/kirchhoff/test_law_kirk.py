r"""Unit tests for the Saint Venant-Kirchhoff law: parameters, closed-form values on a homogeneous deformation."""

from typing import Any, Callable
from unittest.mock import MagicMock, patch

import dolfin
import numpy as np
import pytest

from fenicsoft.materials.iso.kirchhoff import (
	Constitutive,
	Parameters,
)

# =============================================================================
# Tests: Parameters and Factories
# =============================================================================


@patch("fenicsoft.materials.iso.kirchhoff.law.young_from_lame")
def test_parameters_young_property(mock_young_from_lame: MagicMock) -> None:
	r"""``young`` is ``young_from_lame(lame_lambda, lame_mu)``."""
	mock_young_from_lame.return_value = 210e9

	params = Parameters(lame_lambda=100.0, lame_mu=50.0)
	young_val = params.young

	assert young_val == 210e9
	mock_young_from_lame.assert_called_once_with(params.lame_lambda, params.lame_mu)


@patch("fenicsoft.materials.iso.kirchhoff.law.poisson_from_lame")
def test_parameters_poisson_property(mock_poisson_from_lame: MagicMock) -> None:
	r"""``poisson`` is ``poisson_from_lame(lame_lambda, lame_mu)``."""
	mock_poisson_from_lame.return_value = 0.3

	params = Parameters(lame_lambda=100.0, lame_mu=50.0)
	poisson_val = params.poisson

	assert poisson_val == 0.3
	mock_poisson_from_lame.assert_called_once_with(params.lame_lambda, params.lame_mu)


@patch("fenicsoft.materials.iso.kirchhoff.law.lame_lambda_from_young_poisson")
@patch("fenicsoft.materials.iso.kirchhoff.law.lame_mu_from_young_poisson")
def test_parameters_from_young_poisson(mock_mu_from_young: MagicMock, mock_lambda_from_young: MagicMock) -> None:
	r"""from_young_poisson stores the converted Lame coefficients as dolfin.Constant."""
	mock_mu_from_young.return_value = 80e9
	mock_lambda_from_young.return_value = 110e9

	params = Parameters.from_young_poisson(young=210e9, poisson=0.3)

	assert isinstance(params, Parameters)
	assert isinstance(params.lame_mu, dolfin.Constant)
	assert isinstance(params.lame_lambda, dolfin.Constant)
	assert float(params.lame_mu) == 80e9
	assert float(params.lame_lambda) == 110e9

	# Verify the conversion functions were called with the correct arguments
	mock_mu_from_young.assert_called_once_with(210e9, 0.3)
	mock_lambda_from_young.assert_called_once_with(210e9, 0.3)


# =============================================================================
# Tests: Constitutive Law on a homogeneous deformation
# =============================================================================

LAME_LAMBDA, LAME_MU = 10.0, 5.0
GRAD_DEF = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1


@pytest.fixture
def svk(deform: Callable[..., tuple[Any, Any]]) -> tuple[Constitutive, Any]:
	r"""Kirchhoff law (:math:`\lambda = 10`, :math:`\mu = 5`) on :data:`GRAD_DEF`, and its mesh."""
	kin, mesh = deform(GRAD_DEF)
	return Constitutive(kinematics=kin, parameters=Parameters(lame_lambda=LAME_LAMBDA, lame_mu=LAME_MU)), mesh


def test_constitutive_values(
	svk: tuple[Constitutive, Any], ref_kin: Callable[..., Any], mean: Callable[..., float], tensor_mean: Callable
) -> None:
	r"""Closed forms on :data:`GRAD_DEF`.

	.. math::
		\Psi = \tfrac{\lambda}{2}(\operatorname{tr}\mathbf E)^2 + \mu\,\mathbf E:\mathbf E, \quad
		\mathbf S = \lambda\operatorname{tr}(\mathbf E)\mathbf I + 2\mu\mathbf E, \quad
		\mathbf P = \mathbf F\mathbf S, \quad \boldsymbol\sigma = \mathbf P\mathbf F^T/J
	"""
	law, mesh = svk
	ref = ref_kin(GRAD_DEF)
	tr_e = np.trace(ref.E)
	ener = 0.5 * LAME_LAMBDA * tr_e**2 + LAME_MU * np.sum(ref.E * ref.E)
	pk2 = LAME_LAMBDA * tr_e * ref.I + 2.0 * LAME_MU * ref.E
	pk1 = ref.F @ pk2

	assert mean(law.ener, mesh) == pytest.approx(ener, rel=1e-12, abs=0.0)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), pk1, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), pk1 @ ref.F.T / ref.J, rtol=1e-12, atol=1e-12)


def test_constitutive_stress_free_reference(deform: Callable[..., tuple[Any, Any]], tensor_mean: Callable) -> None:
	r""":math:`\mathbf F = \mathbf I`: :math:`\mathbf S = \mathbf 0`."""
	kin, mesh = deform(np.eye(3))
	law = Constitutive(kinematics=kin, parameters=Parameters(lame_lambda=LAME_LAMBDA, lame_mu=LAME_MU))
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), np.zeros((3, 3)), rtol=0.0, atol=1e-12)


def test_pk1_derives_from_energy(svk: tuple[Constitutive, Any], virtual_work: Callable) -> None:
	r""":math:`D\Psi[\mathbf u](\delta\mathbf u) = \int \mathbf P : \nabla\delta\mathbf u` (UFL derivative)."""
	energy_derivative, work = virtual_work(*svk)
	assert energy_derivative == pytest.approx(work, rel=1e-12, abs=1e-12)


def test_parameters_float_conversion() -> None:
	r"""Float Lame coefficients become dolfin.Constant."""
	params = Parameters(lame_lambda=100.0, lame_mu=50.0)

	assert isinstance(params.lame_lambda, dolfin.Constant)
	assert isinstance(params.lame_mu, dolfin.Constant)

	assert float(params.lame_lambda) == 100.0
	assert float(params.lame_mu) == 50.0


def test_parameters_keep_fenics_objects() -> None:
	r"""Dolfin Function and Constant coefficients are kept as given."""
	mock_func = MagicMock(spec=dolfin.Function)
	const = dolfin.Constant(42.0)

	params = Parameters(lame_lambda=mock_func, lame_mu=const)

	assert params.lame_lambda is mock_func
	assert params.lame_mu is const
