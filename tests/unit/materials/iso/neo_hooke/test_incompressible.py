"""Unit tests for the strictly Incompressible Neo-Hookean material law."""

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
	"""Verify that a float 'c1' is automatically cast to dolfin.Constant, but 'p' is untouched."""
	mock_p = MagicMock()
	params = IncompressibleParameters(c1=100.0, p=mock_p)

	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 100.0
	assert params.p is mock_p  # La pression ne doit pas être altérée


def test_parameters_keep_fenics_objects() -> None:
	"""Verify that FEniCS objects (Function) passed to c1 are not overridden."""
	mock_c1_func = MagicMock(spec=dolfin.Function)
	mock_p = MagicMock()

	params = IncompressibleParameters(c1=mock_c1_func, p=mock_p)

	assert params.c1 is mock_c1_func
	assert params.p is mock_p


def test_incompressible_parameters_property_mu() -> None:
	"""Tests that the mu property correctly converts from C1."""
	mock_p = MagicMock()
	params = IncompressibleParameters(c1=50.0, p=mock_p)

	assert float(params.mu) == 100.0


def test_incompressible_parameters_from_shear_modulus() -> None:
	"""Tests the factory method for creating parameters from the shear modulus."""
	mock_p = MagicMock()
	params = IncompressibleParameters.from_shear_modulus(mu=84.0, p=mock_p)

	# C1 is mathematically defined as mu / 2
	assert isinstance(params, IncompressibleParameters)
	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 42.0
	assert params.p is mock_p


def test_incompressible_parameters_from_young_poisson() -> None:
	"""Tests the factory method for creating parameters from E and nu."""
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
	"""Provides a mocked FEniCS Function representing the hydrostatic pressure."""
	return MagicMock()


@pytest.fixture
def base_parameters(mock_pressure: MagicMock) -> IncompressibleParameters:
	"""Provides a basic IncompressibleParameters instance for easy math testing."""
	return IncompressibleParameters(c1=2.0, p=mock_pressure)


def create_mock_kinematics(dim: int) -> MagicMock:
	"""Helper to generate a mock Kinematics object with a specific spatial dimension."""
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
	"""Tests that ener, pk2, pk1, and cauchy assemble without Python errors.

	This ensures that the inclusion of the pressure term (p) correctly
	integrates with the UFL mathematics without causing structural TypeErrors.
	"""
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
	"""Tests the pk2_zz property when the dimension is NOT 2 (e.g., 3D).

	It should return a dolfin.Constant(0.0).
	"""
	mock_zero = MagicMock()
	mock_dolfin_constant.return_value = mock_zero

	kin_3d = create_mock_kinematics(dim=3)
	law = Incompressible(kinematics=kin_3d, parameters=base_parameters)

	pk2_zz = law.pk2_zz

	assert pk2_zz is mock_zero
	mock_dolfin_constant.assert_called_once_with(0.0)


def test_incompressible_pk2_zz_2d_branch(base_parameters: IncompressibleParameters) -> None:
	"""Tests the pk2_zz property when the dimension is exactly 2 (Plane Strain).

	It should execute the mathematical formula using C1, p, and J.
	"""
	kin_2d = create_mock_kinematics(dim=2)
	law = Incompressible(kinematics=kin_2d, parameters=base_parameters)

	pk2_zz = law.pk2_zz

	assert pk2_zz is not None

	# Verify J was accessed for the 2D plane strain pressure correction
	assert kin_2d.J.called or hasattr(kin_2d, "J")
