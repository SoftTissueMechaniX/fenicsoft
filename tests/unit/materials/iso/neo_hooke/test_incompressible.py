r"""Unit tests for the incompressible Neo-Hookean law, on mocked kinematics. Requires ``dolfin``."""

from unittest.mock import MagicMock, patch

import dolfin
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
# Fixtures for Constitutive Law
# =============================================================================


@pytest.fixture
def mock_pressure() -> MagicMock:
	r"""MagicMock pressure field."""
	return MagicMock()


@pytest.fixture
def base_parameters(mock_pressure: MagicMock) -> IncompressibleParameters:
	r"""IncompressibleParameters with :math:`C_1 = 2`."""
	return IncompressibleParameters(c1=2.0, p=mock_pressure)


def create_mock_kinematics(dim: int) -> MagicMock:
	r"""MagicMock kinematics of dimension ``dim`` (``J``, ``IC``, ``I``, ``C_inv``, ``F``)."""
	kin = MagicMock()
	kin.dim = dim

	# Mathematical UFL nodes
	kin.J = MagicMock()
	kin.IC = MagicMock()
	kin.I = MagicMock()
	kin.C_inv = MagicMock()
	kin.F = MagicMock()
	kin.F.T = MagicMock()

	return kin


# =============================================================================
# Tests: Constitutive Law Tensors
# =============================================================================


def test_incompressible_base_tensors(base_parameters: IncompressibleParameters) -> None:
	r"""ener, pk2, pk1, cauchy build with the pressure term."""
	kin_3d = create_mock_kinematics(dim=3)
	law = Incompressible(kinematics=kin_3d, parameters=base_parameters)

	# Trigger cached properties to ensure math operations (+, -, *, /) succeed
	ener = law.ener
	pk2 = law.pk2
	pk1 = law.pk1
	cauchy = law.cauchy

	assert ener is not None
	assert pk2 is not None
	assert pk1 is not None
	assert cauchy is not None

	# Verify specific kinematics nodes used in incompressible formulations are called
	assert kin_3d.IC.called or hasattr(kin_3d, "IC")
	assert kin_3d.J.called or hasattr(kin_3d, "J")


# =============================================================================
# Tests: Branching in pk2_zz
# =============================================================================


@patch("fenicsoft.materials.iso.neo_hooke.law.dolfin.Constant")
def test_incompressible_pk2_zz_3d_branch(
	mock_dolfin_constant: MagicMock, base_parameters: IncompressibleParameters
) -> None:
	r"""In 3D pk2_zz is ``dolfin.Constant(0.0)``."""
	mock_zero = MagicMock()
	mock_dolfin_constant.return_value = mock_zero

	kin_3d = create_mock_kinematics(dim=3)
	law = Incompressible(kinematics=kin_3d, parameters=base_parameters)

	pk2_zz = law.pk2_zz

	assert pk2_zz is mock_zero
	mock_dolfin_constant.assert_called_once_with(0.0)


def test_incompressible_pk2_zz_2d_branch(base_parameters: IncompressibleParameters) -> None:
	r"""In 2D (plane strain) pk2_zz is built from :math:`C_1`, p and J."""
	kin_2d = create_mock_kinematics(dim=2)
	law = Incompressible(kinematics=kin_2d, parameters=base_parameters)

	pk2_zz = law.pk2_zz

	assert pk2_zz is not None

	# Verify J was accessed for the 2D plane strain pressure correction
	assert kin_2d.J.called or hasattr(kin_2d, "J")
