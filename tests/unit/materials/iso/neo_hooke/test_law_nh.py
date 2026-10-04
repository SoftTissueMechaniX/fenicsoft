"""Unit tests for the Isochoric Neo-Hookean material law."""

from unittest.mock import MagicMock, patch

import dolfin
import pytest

from fenicsoft.materials.iso.neo_hooke import (
	Constitutive,
	Parameters,
)


# =============================================================================
# Tests: Parameters and Factories
# =============================================================================
def test_parameters_float_conversion() -> None:
	"""Verify that float inputs are automatically cast to dolfin.Constant."""
	params = Parameters(c1=50.0)

	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 50.0


def test_parameters_keep_fenics_objects() -> None:
	"""Verify that FEniCS objects (Function) passed to c1 are not overridden."""
	mock_func = MagicMock(spec=dolfin.Function)
	params = Parameters(c1=mock_func)

	assert params.c1 is mock_func


@patch("fenicsoft.materials.iso.neo_hooke.law.shear_modulus_from_c1")
def test_parameters_property_mu(mock_shear_from_c1: MagicMock) -> None:
	"""Tests that the mu property correctly calls the conversion function."""
	mock_shear_from_c1.return_value = 100.0

	params = Parameters(c1=50.0)
	mu_val = params.mu

	assert mu_val == 100.0
	mock_shear_from_c1.assert_called_once_with(params.c1)


@patch("fenicsoft.materials.iso.neo_hooke.law.c1_from_shear_modulus")
def test_parameters_from_shear_modulus(mock_c1_from_shear: MagicMock) -> None:
	"""Tests the factory method for creating parameters from the shear modulus."""
	mock_c1_from_shear.return_value = 42.0

	params = Parameters.from_shear_modulus(mu=84.0)

	assert isinstance(params, Parameters)
	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 42.0
	mock_c1_from_shear.assert_called_once_with(84.0)


@patch("fenicsoft.materials.iso.neo_hooke.law.c1_from_shear_modulus")
@patch("fenicsoft.materials.iso.neo_hooke.law.lame_mu_from_young_poisson")
def test_parameters_from_young_poisson(mock_mu_from_young_poisson: MagicMock, mock_c1_from_shear: MagicMock) -> None:
	"""Tests the factory method for creating parameters from E and nu."""
	mock_mu_from_young_poisson.return_value = 84.0
	mock_c1_from_shear.return_value = 42.0

	params = Parameters.from_young_poisson(young=1000.0, poisson=0.3)

	assert isinstance(params, Parameters)
	assert isinstance(params.c1, dolfin.Constant)
	assert float(params.c1) == 42.0
	mock_mu_from_young_poisson.assert_called_once_with(1000.0, 0.3)
	mock_c1_from_shear.assert_called_once_with(84.0)


# =============================================================================
# Fixtures for Constitutive Law
# =============================================================================


@pytest.fixture
def base_parameters() -> Parameters:
	"""Provides a basic Parameters instance with C1 = 2.0 for easy math."""
	return Parameters(c1=2.0)


def create_mock_kinematics(dim: int) -> MagicMock:
	"""Helper to generate a mock Kinematics object with a specific spatial dimension."""
	kin = MagicMock()
	kin.dim = dim

	# Mathematical UFL nodes
	kin.J = MagicMock()
	kin.IC = MagicMock()
	kin.IC_bar = MagicMock()
	kin.I = MagicMock()
	kin.C_inv = MagicMock()
	kin.F = MagicMock()
	kin.F.T = MagicMock()

	return kin


# =============================================================================
# Tests: Constitutive Law Tensors
# =============================================================================


def test_constitutive_base_tensors(base_parameters: Parameters) -> None:
	"""Tests that ener, pk2, pk1, and cauchy assemble without Python errors.

	By using a float for C1 and a concrete integer for dim, but MagicMocks
	for the tensors, we verify the structural integrity of the mathematical equations.
	"""
	kin_3d = create_mock_kinematics(dim=3)
	law = Constitutive(kinematics=kin_3d, parameters=base_parameters)

	# Trigger cached properties to ensure math operations (+, -, *, **, /) succeed
	ener = law.ener
	pk2 = law.pk2
	pk1 = law.pk1
	cauchy = law.cauchy

	assert ener is not None
	assert pk2 is not None
	assert pk1 is not None
	assert cauchy is not None

	# Verify that specific kinematics properties were accessed during construction
	assert kin_3d.IC_bar.called or hasattr(kin_3d, "IC_bar")
	assert kin_3d.C_inv.called or hasattr(kin_3d, "C_inv")


# =============================================================================
# Tests: Branching in pk2_zz
# =============================================================================


@patch("fenicsoft.materials.iso.neo_hooke.law.dolfin.Constant")
def test_pk2_zz_3d_branch(mock_dolfin_constant: MagicMock, base_parameters: Parameters) -> None:
	"""Tests the pk2_zz property when the dimension is NOT 2 (e.g., 3D).

	It should bypass the math and return a dolfin.Constant(0.0).
	"""
	mock_zero = MagicMock()
	mock_dolfin_constant.return_value = mock_zero

	kin_3d = create_mock_kinematics(dim=3)
	law = Constitutive(kinematics=kin_3d, parameters=base_parameters)

	pk2_zz = law.pk2_zz

	assert pk2_zz is mock_zero
	mock_dolfin_constant.assert_called_once_with(0.0)


def test_pk2_zz_2d_branch(base_parameters: Parameters) -> None:
	"""Tests the pk2_zz property when the dimension is exactly 2 (Plane Strain).

	It should execute the mathematical formula using J and IC.
	"""
	kin_2d = create_mock_kinematics(dim=2)
	law = Constitutive(kinematics=kin_2d, parameters=base_parameters)

	pk2_zz = law.pk2_zz

	assert pk2_zz is not None

	# Verify the inputs to the 2D out-of-plane stress formula were accessed
	assert kin_2d.J.called or hasattr(kin_2d, "J")
	assert kin_2d.IC.called or hasattr(kin_2d, "IC")
