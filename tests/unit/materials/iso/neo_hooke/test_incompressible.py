r"""Unit tests for the incompressible Neo-Hookean law: parameters, closed-form values (2D, 3D). Requires ``dolfin``."""

from typing import Any, Callable
from unittest.mock import MagicMock

import dolfin
import numpy as np
import pytest

from fenicsoft.materials.iso.neo_hooke import (
	Incompressible,
	IncompressibleParameters,
)

# =============================================================================
# Tests: Parameters and Factories
# =============================================================================


def test_parameters_float_conversion() -> None:
	r"""A float ``c1`` becomes a dolfin.Constant; ``p`` is kept as given."""
	mock_p = MagicMock()
	params = IncompressibleParameters(c1=100.0, p=mock_p)

	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 100.0
	assert params.p is mock_p  # pressure should not be altered.


def test_parameters_keep_fenics_objects() -> None:
	r"""A dolfin.Function ``c1`` and ``p`` are kept as given."""
	mock_c1_func = MagicMock(spec=dolfin.Function)
	mock_p = MagicMock()

	params = IncompressibleParameters(c1=mock_c1_func, p=mock_p)

	assert params.c1 is mock_c1_func
	assert params.p is mock_p


def test_incompressible_parameters_property_mu() -> None:
	r""":math:`\mu = 2 C_1`: ``c1 = 50`` gives ``mu = 100``."""
	mock_p = MagicMock()
	params = IncompressibleParameters(c1=50.0, p=mock_p)

	assert float(params.mu) == 100.0


def test_incompressible_parameters_from_shear_modulus() -> None:
	r"""from_shear_modulus(mu=84) gives ``c1 = 42`` as a dolfin.Constant."""
	mock_p = MagicMock()
	params = IncompressibleParameters.from_shear_modulus(mu=84.0, p=mock_p)

	# C1 is mathematically defined as mu / 2
	assert isinstance(params, IncompressibleParameters)
	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 42.0
	assert params.p is mock_p


def test_incompressible_parameters_from_young_poisson() -> None:
	r"""from_young_poisson(E=1000, nu=0.5) gives :math:`C_1 = E/(4(1+\nu)) \approx 166.7`."""
	mock_p = MagicMock()
	params = IncompressibleParameters.from_young_poisson(young=1000.0, poisson=0.5, p=mock_p)

	# mu = E / (2 * (1 + nu)) = 1000 / (2 * 1.5) = 333.333...
	# c1 = mu / 2 = 166.666...
	assert isinstance(params, IncompressibleParameters)
	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == pytest.approx(166.66, rel=1e-2)
	assert params.p is mock_p


# =============================================================================
# Tests: Constitutive Law on homogeneous deformations
# =============================================================================

C1, PRESSURE = 2.0, 0.7
GRAD_DEF_3D = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1
GRAD_DEF_2D = ((1.1, 0.05), (0.02, 0.9))


def _law(grad_def: tuple, deform: Callable[..., tuple[Any, Any]]) -> tuple[Incompressible, Any]:
	r"""Incompressible law (:math:`C_1 = 2`, :math:`p = 0.7`) on ``grad_def``, and its mesh."""
	kin, mesh = deform(grad_def)
	parameters = IncompressibleParameters(c1=C1, p=dolfin.Constant(PRESSURE))
	return Incompressible(kinematics=kin, parameters=parameters), mesh


@pytest.mark.parametrize("grad_def", [GRAD_DEF_3D, GRAD_DEF_2D], ids=["3d", "2d"])
def test_incompressible_values(
	grad_def: tuple,
	deform: Callable[..., tuple[Any, Any]],
	ref_kin: Callable[..., Any],
	mean: Callable[..., float],
	tensor_mean: Callable,
) -> None:
	r"""Closed forms in dimension :math:`d`.

	.. math::
		\Psi = C_1(I_C - d) - p(J - 1), \quad \mathbf S = 2C_1\mathbf I - pJ\mathbf C^{-1}, \quad
		\mathbf P = \mathbf F\mathbf S, \quad \boldsymbol\sigma = \mathbf P\mathbf F^T/J
	"""
	law, mesh = _law(grad_def, deform)
	ref = ref_kin(grad_def)
	ener = C1 * (ref.IC - ref.dim) - PRESSURE * (ref.J - 1.0)
	pk2 = 2.0 * C1 * ref.I - PRESSURE * ref.J * ref.C_inv
	pk1 = ref.F @ pk2

	assert mean(law.ener, mesh) == pytest.approx(ener, rel=1e-12, abs=0.0)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), pk1, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), pk1 @ ref.F.T / ref.J, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("grad_def", [GRAD_DEF_3D, GRAD_DEF_2D], ids=["3d", "2d"])
def test_incompressible_pk1_derives_from_energy(
	grad_def: tuple, deform: Callable[..., tuple[Any, Any]], virtual_work: Callable
) -> None:
	r""":math:`D\Psi[\mathbf u](\delta\mathbf u) = \int \mathbf P : \nabla\delta\mathbf u` at fixed :math:`p`."""
	energy_derivative, work = virtual_work(*_law(grad_def, deform))
	assert energy_derivative == pytest.approx(work, rel=1e-12, abs=1e-12)


def test_incompressible_pk2_zz_3d_is_zero(deform: Callable[..., tuple[Any, Any]], mean: Callable[..., float]) -> None:
	r"""In 3D ``pk2_zz`` is 0."""
	law, mesh = _law(GRAD_DEF_3D, deform)
	assert mean(law.pk2_zz, mesh) == pytest.approx(0.0, rel=0.0, abs=0.0)


def test_incompressible_pk2_zz_2d_value(
	deform: Callable[..., tuple[Any, Any]], ref_kin: Callable[..., Any], mean: Callable[..., float]
) -> None:
	r"""2D plane strain (:math:`C_{zz} = 1`): :math:`S_{zz} = 2C_1 - pJ`."""
	law, mesh = _law(GRAD_DEF_2D, deform)
	expected = 2.0 * C1 - PRESSURE * ref_kin(GRAD_DEF_2D).J
	assert mean(law.pk2_zz, mesh) == pytest.approx(expected, rel=1e-12, abs=0.0)
