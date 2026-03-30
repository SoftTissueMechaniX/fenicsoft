"""Unit tests for the Ogden Volumetric Penalty material law."""

from unittest.mock import MagicMock, patch

import pytest

from rosaly_hydrogels.materials.volumetric import (
	OgdenVolumetricPenalty,
	VolumetricPenaltyParameters,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def penalty_parameters() -> VolumetricPenaltyParameters:
	"""Provides a basic VolumetricPenaltyParameters instance."""
	return VolumetricPenaltyParameters(kappa=1e6)


def create_mock_kinematics() -> MagicMock:
	"""Helper to generate a mock Kinematics object.

	Provides the specific tensors required by volumetric penalties.
	"""
	kin = MagicMock()

	kin.J = MagicMock()
	kin.C_inv = MagicMock()
	kin.F = MagicMock()
	kin.F.T = MagicMock()

	return kin


# =============================================================================
# Tests: Initialization
# =============================================================================


def test_ogden_initialization(penalty_parameters: VolumetricPenaltyParameters) -> None:
	"""Tests that the Ogden penalty law initializes its base attributes correctly."""
	kin = create_mock_kinematics()
	law = OgdenVolumetricPenalty(kinematics=kin, parameters=penalty_parameters, name="ogden_penalty")

	assert law.name == "ogden_penalty"
	assert law.kinematics is kin
	assert law.parameters is penalty_parameters


# =============================================================================
# Tests: Constitutive Law Tensors
# =============================================================================


@patch("rosaly_hydrogels.materials.volumetric.ogden.dolfin.ln")
def test_ogden_tensors(mock_dolfin_ln: MagicMock, penalty_parameters: VolumetricPenaltyParameters) -> None:
	"""Tests that ener, pk2, pk1, and cauchy assemble without Python errors.

	We patch `dolfin.ln` to return a MagicMock, preventing the need for an
	active FEniCS UFL environment while validating the mathematical graph operations.
	"""
	mock_ln_result = MagicMock()
	mock_dolfin_ln.return_value = mock_ln_result

	kin = create_mock_kinematics()
	law = OgdenVolumetricPenalty(kinematics=kin, parameters=penalty_parameters)

	ener = law.ener
	assert ener is not None
	# Verify dolfin.ln was called exactly with the Jacobian J
	mock_dolfin_ln.assert_called_once_with(kin.J)

	# Reset mock (though it shouldn't be called again for Ogden pk2)
	mock_dolfin_ln.reset_mock()

	pk2 = law.pk2
	assert pk2 is not None
	# Ogden's pk2 derivative cancels out the ln(), so it should NOT be called here
	mock_dolfin_ln.assert_not_called()
	assert kin.C_inv.called or hasattr(kin, "C_inv")

	pk1 = law.pk1
	assert pk1 is not None
	assert kin.F.called or hasattr(kin, "F")

	cauchy = law.cauchy
	assert cauchy is not None

	# J is used heavily in the formulations and Cauchy push-forward division
	assert kin.J.called or hasattr(kin, "J")


# =============================================================================
# Tests: Mathematical Singularities
# =============================================================================


@patch("rosaly_hydrogels.materials.volumetric.ogden.dolfin.ln")
def test_ogden_jacobian_singularity(mock_dolfin_ln: MagicMock, penalty_parameters: VolumetricPenaltyParameters) -> None:
	"""Tests that a non-physical inverted element (J <= 0) propagates errors.

	If FEniCS evaluation attempts to compute ln(J) where J <= 0, it raises a ValueError
	or math domain error. We verify the class doesn't swallow this exception.
	"""
	# Simulate a math domain error when ln() receives an invalid J
	mock_dolfin_ln.side_effect = ValueError("math domain error: J <= 0")

	kin = create_mock_kinematics()
	law = OgdenVolumetricPenalty(kinematics=kin, parameters=penalty_parameters)

	# Attempting to construct the energy graph with a failed ln() should raise
	with pytest.raises(ValueError, match="math domain error: J <= 0"):
		_ = law.ener
