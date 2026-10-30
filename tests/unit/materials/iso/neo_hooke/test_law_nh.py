r"""Unit tests for the isochoric Neo-Hookean law: parameters, closed-form values (2D, 3D). Requires ``dolfin``."""

from typing import Any, Callable
from unittest.mock import MagicMock, patch

import dolfin
import numpy as np
import pytest

from fenicsoft.materials.iso.neo_hooke import (
	Constitutive,
	Parameters,
)


# =============================================================================
# Tests: Parameters and Factories
# =============================================================================
def test_parameters_float_conversion() -> None:
	r"""A float ``c1`` becomes a dolfin.Constant."""
	params = Parameters(c1=50.0)

	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 50.0


def test_parameters_keep_fenics_objects() -> None:
	r"""A dolfin.Function ``c1`` is kept as given."""
	mock_func = MagicMock(spec=dolfin.Function)
	params = Parameters(c1=mock_func)

	assert params.c1 is mock_func


@patch("fenicsoft.materials.iso.neo_hooke.law.shear_modulus_from_c1")
def test_parameters_property_mu(mock_shear_from_c1: MagicMock) -> None:
	r"""``mu`` is ``shear_modulus_from_c1(c1)``."""
	mock_shear_from_c1.return_value = 100.0

	params = Parameters(c1=50.0)
	mu_val = params.mu

	assert mu_val == 100.0
	mock_shear_from_c1.assert_called_once_with(params.c1)


@patch("fenicsoft.materials.iso.neo_hooke.law.c1_from_shear_modulus")
def test_parameters_from_shear_modulus(mock_c1_from_shear: MagicMock) -> None:
	r"""from_shear_modulus stores ``c1_from_shear_modulus(mu)`` as a dolfin.Constant."""
	mock_c1_from_shear.return_value = 42.0

	params = Parameters.from_shear_modulus(mu=84.0)

	assert isinstance(params, Parameters)
	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 42.0
	mock_c1_from_shear.assert_called_once_with(84.0)


@patch("fenicsoft.materials.iso.neo_hooke.law.c1_from_shear_modulus")
@patch("fenicsoft.materials.iso.neo_hooke.law.lame_mu_from_young_poisson")
def test_parameters_from_young_poisson(mock_mu_from_young_poisson: MagicMock, mock_c1_from_shear: MagicMock) -> None:
	r"""from_young_poisson chains ``lame_mu_from_young_poisson`` and ``c1_from_shear_modulus``."""
	mock_mu_from_young_poisson.return_value = 84.0
	mock_c1_from_shear.return_value = 42.0

	params = Parameters.from_young_poisson(young=1000.0, poisson=0.3)

	assert isinstance(params, Parameters)
	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 42.0
	mock_mu_from_young_poisson.assert_called_once_with(1000.0, 0.3)
	mock_c1_from_shear.assert_called_once_with(84.0)


# =============================================================================
# Tests: Constitutive Law on homogeneous deformations
# =============================================================================

C1 = 2.0
GRAD_DEF_3D = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1
GRAD_DEF_2D = ((1.1, 0.05), (0.02, 0.9))


@pytest.mark.parametrize("grad_def", [GRAD_DEF_3D, GRAD_DEF_2D], ids=["3d", "2d"])
def test_constitutive_values(
	grad_def: tuple,
	deform: Callable[..., tuple[Any, Any]],
	ref_kin: Callable[..., Any],
	mean: Callable[..., float],
	tensor_mean: Callable,
) -> None:
	r"""Closed forms in dimension :math:`d`.

	.. math::
		\Psi = C_1(\bar I_C - d), \quad
		\mathbf S = 2C_1 J^{-2/d}\left(\mathbf I - \tfrac1d I_C\mathbf C^{-1}\right), \quad
		\mathbf P = \mathbf F\mathbf S, \quad \boldsymbol\sigma = \mathbf P\mathbf F^T/J
	"""
	kin, mesh = deform(grad_def)
	law = Constitutive(kinematics=kin, parameters=Parameters(c1=C1))
	ref = ref_kin(grad_def)
	pk2 = 2.0 * C1 * ref.J ** (-2.0 / ref.dim) * (ref.I - ref.IC / ref.dim * ref.C_inv)
	pk1 = ref.F @ pk2

	assert mean(law.ener, mesh) == pytest.approx(C1 * (ref.IC_bar - ref.dim), rel=1e-12, abs=0.0)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), pk1, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), pk1 @ ref.F.T / ref.J, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("grad_def", [GRAD_DEF_3D, GRAD_DEF_2D], ids=["3d", "2d"])
def test_pk1_derives_from_energy(
	grad_def: tuple, deform: Callable[..., tuple[Any, Any]], virtual_work: Callable
) -> None:
	r""":math:`D\Psi[\mathbf u](\delta\mathbf u) = \int \mathbf P : \nabla\delta\mathbf u` (UFL derivative)."""
	kin, mesh = deform(grad_def)
	law = Constitutive(kinematics=kin, parameters=Parameters(c1=C1))
	energy_derivative, work = virtual_work(law, mesh)
	assert energy_derivative == pytest.approx(work, rel=1e-12, abs=1e-12)


def test_pk2_zz_3d_is_zero(deform: Callable[..., tuple[Any, Any]], mean: Callable[..., float]) -> None:
	r"""In 3D :math:`S_{zz}` is not an extra output: ``pk2_zz`` is 0."""
	kin, mesh = deform(GRAD_DEF_3D)
	law = Constitutive(kinematics=kin, parameters=Parameters(c1=C1))
	assert mean(law.pk2_zz, mesh) == pytest.approx(0.0, rel=0.0, abs=0.0)


def test_pk2_zz_2d_on_kinematics(
	deform: Callable[..., tuple[Any, Any]], ref_kin: Callable[..., Any], mean: Callable[..., float]
) -> None:
	r"""2D plane strain, real kinematics: :math:`S_{zz} = 2 C_1 J^{-2/3}(1 - (I_C + 1)/3)`."""
	kin, mesh = deform(GRAD_DEF_2D)
	law = Constitutive(kinematics=kin, parameters=Parameters(c1=C1))
	ref = ref_kin(GRAD_DEF_2D)
	expected = 2.0 * C1 * ref.J ** (-2.0 / 3.0) * (1.0 - (ref.IC + 1.0) / 3.0)
	assert mean(law.pk2_zz, mesh) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_pk2_zz_2d_value() -> None:
	r"""2D plane strain: :math:`S_{zz} = 2 C_1 J^{-2/3}(1 - (I_C + 1)/3)` (3D law at :math:`C_{zz} = 1`).

	Plain floats (``c1 = 1.5``, ``J = 0.8``, ``I_C = 2.5``) are used so that the value is checked exactly; the
	former :math:`J^{-2/d} = J^{-1}` exponent would differ by about 7 %.
	"""
	from types import SimpleNamespace

	c1, j, ic = 1.5, 0.8, 2.5
	kinematics = SimpleNamespace(dim=2, J=j, IC=ic)
	law = Constitutive(kinematics=kinematics, parameters=SimpleNamespace(c1=c1))  # type: ignore[arg-type]

	expected = 2 * c1 * j ** (-2.0 / 3.0) * (1 - (ic + 1) / 3)

	assert law.pk2_zz == pytest.approx(expected, rel=1e-14, abs=0.0)
	assert law.pk2_zz != pytest.approx(2 * c1 * j ** (-1.0) * (1 - (ic + 1) / 3), rel=1e-3, abs=0.0)
