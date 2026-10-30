r"""Unit tests for :class:`VolumetricPenaltyParameters`."""

import dataclasses
from unittest.mock import MagicMock, patch

import dolfin
import pytest

from fenicsoft.materials.volumetric import VolumetricPenaltyParameters

# =============================================================================
# Tests: Initialization and Immutability
# =============================================================================


def test_volumetric_penalty_initialization() -> None:
	r"""``kappa`` is stored, a float as ``dolfin.Constant``."""
	params = VolumetricPenaltyParameters(kappa=1e6)
	assert isinstance(params.kappa, dolfin.Constant)
	assert float(params.kappa) == 1e6


def test_volumetric_penalty_frozen() -> None:
	r"""The dataclass is frozen: reassigning ``kappa`` raises FrozenInstanceError."""
	params = VolumetricPenaltyParameters(kappa=1e6)

	with pytest.raises(dataclasses.FrozenInstanceError):
		params.kappa = 2e6  # type: ignore[misc]


# =============================================================================
# Tests: Factory Methods
# =============================================================================


@patch("fenicsoft.materials.volumetric.parameters.bulk_modulus_from_young_poisson")
def test_from_young_poisson(mock_bulk_from_young: MagicMock) -> None:
	r"""from_young_poisson stores ``bulk_modulus_from_young_poisson(E, nu)``."""
	mock_bulk_from_young.return_value = 8.33e8

	young = 1e9
	poisson = 0.3
	params = VolumetricPenaltyParameters.from_young_poisson(young=young, poisson=poisson)

	assert isinstance(params, VolumetricPenaltyParameters)
	assert float(params.kappa) == 8.33e8
	mock_bulk_from_young.assert_called_once_with(young, poisson)


@patch("fenicsoft.materials.volumetric.parameters.bulk_modulus_from_lame")
def test_from_lame(mock_bulk_from_lame: MagicMock) -> None:
	r"""from_lame stores ``bulk_modulus_from_lame(lambda, mu)``."""
	mock_bulk_from_lame.return_value = 5e6

	lmbda = 2e6
	mu = 1e6
	params = VolumetricPenaltyParameters.from_lame(lame_lambda=lmbda, lame_mu=mu)

	assert isinstance(params, VolumetricPenaltyParameters)
	assert float(params.kappa) == 5e6
	mock_bulk_from_lame.assert_called_once_with(lmbda, mu)
