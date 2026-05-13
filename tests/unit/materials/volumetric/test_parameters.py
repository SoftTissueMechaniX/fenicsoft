"""Unit tests for the volumetric penalty material parameters."""

import dataclasses
from unittest.mock import MagicMock, patch

import pytest

from rosaly_hydrogels.materials.volumetric import VolumetricPenaltyParameters

# =============================================================================
# Tests: Initialization and Immutability
# =============================================================================


def test_volumetric_penalty_initialization() -> None:
	"""Tests the direct initialization of the volumetric penalty parameters."""
	params = VolumetricPenaltyParameters(kappa=1e6)
	assert params.kappa == 1e6


def test_volumetric_penalty_frozen() -> None:
	"""Tests that the parameter container is strictly immutable.

	Attempting to modify the bulk modulus after instantiation should raise
	a FrozenInstanceError to prevent accidental simulation inconsistencies.
	"""
	params = VolumetricPenaltyParameters(kappa=1e6)

	with pytest.raises(dataclasses.FrozenInstanceError):
		params.kappa = 2e6  # type: ignore[misc]


# =============================================================================
# Tests: Factory Methods
# =============================================================================


@patch("rosaly_hydrogels.materials.volumetric.parameters.bulk_modulus_from_young_poisson")
def test_from_young_poisson(mock_bulk_from_young: MagicMock) -> None:
	"""Tests the factory method for creating parameters from E and nu.

	Ensures the conversion function is called correctly and the resulting
	dataclass contains the computed bulk modulus.
	"""
	mock_bulk_from_young.return_value = 8.33e8

	young = 1e9
	poisson = 0.3
	params = VolumetricPenaltyParameters.from_young_poisson(young=young, poisson=poisson)

	assert isinstance(params, VolumetricPenaltyParameters)
	assert params.kappa == 8.33e8
	mock_bulk_from_young.assert_called_once_with(young, poisson)


@patch("rosaly_hydrogels.materials.volumetric.parameters.bulk_modulus_from_lame")
def test_from_lame(mock_bulk_from_lame: MagicMock) -> None:
	"""Tests the factory method for creating parameters from Lamé parameters.

	Ensures the conversion function is called correctly and the resulting
	dataclass contains the computed bulk modulus.
	"""
	mock_bulk_from_lame.return_value = 5e6

	lmbda = 2e6
	mu = 1e6
	params = VolumetricPenaltyParameters.from_lame(lame_lambda=lmbda, lame_mu=mu)

	assert isinstance(params, VolumetricPenaltyParameters)
	assert params.kappa == 5e6
	mock_bulk_from_lame.assert_called_once_with(lmbda, mu)
