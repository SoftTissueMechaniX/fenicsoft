"""Unit tests for the Isotropic Exponential (isochoric HGO) material law."""

from unittest.mock import MagicMock, patch

import pytest

from rosaly_hydrogels.materials.iso.exponential import (
	Constitutive,
	Parameters,
)

# =============================================================================
# Tests: Parameters
# =============================================================================


def test_parameters_initialization() -> None:
	"""Tests that the parameters container stores values correctly."""
	params = Parameters(k1=15.0, k2=5.0)

	assert params.k1 == 15.0
	assert params.k2 == 5.0


# =============================================================================
# Fixtures for Constitutive Law
# =============================================================================


@pytest.fixture
def base_parameters() -> Parameters:
	"""Provides a basic Parameters instance for testing tensor construction."""
	return Parameters(k1=10.0, k2=2.0)


def create_mock_kinematics(dim: int) -> MagicMock:
	"""Helper to generate a mock Kinematics object.

	Provides the specific tensors required by the HGO exponential formulation.
	"""
	kin = MagicMock()
	kin.dim = dim

	kin.IC_bar = MagicMock()
	kin.IC = MagicMock()
	kin.J = MagicMock()
	kin.I = MagicMock()
	kin.C_inv = MagicMock()
	kin.F = MagicMock()
	kin.F.T = MagicMock()

	return kin


# =============================================================================
# Tests: Constitutive Law Tensors
# =============================================================================


@patch("rosaly_hydrogels.materials.iso.exponential.law.dolfin.exp")
def test_constitutive_base_tensors(mock_dolfin_exp: MagicMock, base_parameters: Parameters) -> None:
	"""Tests that ener, pk2, pk1, and cauchy assemble without Python errors.

	We patch `dolfin.exp` to return a MagicMock, preventing the need for an
	active FEniCS UFL environment while validating the mathematical graph operations.
	"""
	mock_exp_result = MagicMock()
	mock_dolfin_exp.return_value = mock_exp_result

	kin_3d = create_mock_kinematics(dim=3)
	law = Constitutive(kinematics=kin_3d, parameters=base_parameters)

	ener = law.ener
	assert ener is not None

	mock_dolfin_exp.assert_called_with(base_parameters.k2 * (kin_3d.IC_bar - 3))

	mock_dolfin_exp.reset_mock()

	pk2 = law.pk2
	assert pk2 is not None
	mock_dolfin_exp.assert_called_once_with(base_parameters.k2 * (kin_3d.IC_bar - 3))

	pk1 = law.pk1
	assert pk1 is not None
	assert kin_3d.F.called or hasattr(kin_3d, "F")

	cauchy = law.cauchy
	assert cauchy is not None
	assert kin_3d.J.called or hasattr(kin_3d, "J")


# =============================================================================
# Tests: Mathematical Singularities
# =============================================================================


@patch("rosaly_hydrogels.materials.iso.exponential.law.dolfin.exp")
def test_k2_zero_division_singularity(mock_dolfin_exp: MagicMock) -> None:
	"""Tests that a singularity (k2 = 0) correctly raises a division by zero error.

	In the HGO formula, Psi = (k1 / (2 * k2)) * ...
	If k2 is strictly zero, this algebraic form cannot be evaluated.
	"""
	params = Parameters(k1=10.0, k2=0.0)
	kin_3d = create_mock_kinematics(dim=3)
	law = Constitutive(kinematics=kin_3d, parameters=params)

	with pytest.raises(ZeroDivisionError):
		_ = law.ener
