"""Unit tests for the St. Venant-Kirchhoff elastic material law."""

from unittest.mock import MagicMock, patch

import pytest

from rosaly_hydrogels.materials.iso.kirchhoff import (
	Constitutive,
	Parameters,
)

# =============================================================================
# Tests: Parameters and Factories
# =============================================================================


@patch("rosaly_hydrogels.materials.iso.kirchhoff.law.young_from_lame")
def test_parameters_young_property(mock_young_from_lame: MagicMock) -> None:
	"""Tests that the young property correctly calls the conversion function."""
	mock_young_from_lame.return_value = 210e9

	params = Parameters(lame_lambda=100.0, lame_mu=50.0)
	young_val = params.young

	assert young_val == 210e9
	mock_young_from_lame.assert_called_once_with(100.0, 50.0)


@patch("rosaly_hydrogels.materials.iso.kirchhoff.law.poisson_from_lame")
def test_parameters_poisson_property(mock_poisson_from_lame: MagicMock) -> None:
	"""Tests that the poisson property correctly calls the conversion function."""
	mock_poisson_from_lame.return_value = 0.3

	params = Parameters(lame_lambda=100.0, lame_mu=50.0)
	poisson_val = params.poisson

	assert poisson_val == 0.3
	mock_poisson_from_lame.assert_called_once_with(100.0, 50.0)


@patch("rosaly_hydrogels.materials.iso.kirchhoff.law.lame_lambda_from_young_poisson")
@patch("rosaly_hydrogels.materials.iso.kirchhoff.law.lame_mu_from_young_poisson")
def test_parameters_from_young_poisson(mock_mu_from_young: MagicMock, mock_lambda_from_young: MagicMock) -> None:
	"""Tests the factory method for creating parameters from E and nu."""
	mock_mu_from_young.return_value = 80e9
	mock_lambda_from_young.return_value = 110e9

	params = Parameters.from_young_poisson(young=210e9, poisson=0.3)

	assert isinstance(params, Parameters)
	assert params.lame_mu == 80e9
	assert params.lame_lambda == 110e9

	# Verify the conversion functions were called with the correct arguments
	mock_mu_from_young.assert_called_once_with(210e9, 0.3)
	mock_lambda_from_young.assert_called_once_with(210e9, 0.3)


# =============================================================================
# Fixtures for Constitutive Law
# =============================================================================


@pytest.fixture
def base_parameters() -> Parameters:
	"""Provides a basic Parameters instance for testing tensor construction."""
	return Parameters(lame_lambda=10.0, lame_mu=5.0)


def create_mock_kinematics() -> MagicMock:
	"""Helper to generate a mock Kinematics object.

	Provides the specific tensors required by the Kirchhoff formulation.
	"""
	kin = MagicMock()

	# Tensors required for St. Venant-Kirchhoff
	kin.E = MagicMock()  # Green-Lagrange strain tensor
	kin.I = MagicMock()  # Identity tensor
	kin.F = MagicMock()  # Deformation gradient
	kin.F.T = MagicMock()
	kin.J = MagicMock()  # Jacobian

	return kin


# =============================================================================
# Tests: Constitutive Law Tensors
# =============================================================================


@patch("rosaly_hydrogels.materials.iso.kirchhoff.law.dolfin.inner")
@patch("rosaly_hydrogels.materials.iso.kirchhoff.law.dolfin.tr")
def test_constitutive_base_tensors(
	mock_dolfin_tr: MagicMock, mock_dolfin_inner: MagicMock, base_parameters: Parameters
) -> None:
	"""Tests that ener, pk2, pk1, and cauchy assemble without Python errors.

	We patch `dolfin.tr` and `dolfin.inner` to return MagicMocks so that the
	subsequent mathematical operations (+, *, **) succeed without requiring
	an actual FEniCS UFL expression.
	"""
	mock_trace_result = MagicMock()
	mock_inner_result = MagicMock()
	mock_dolfin_tr.return_value = mock_trace_result
	mock_dolfin_inner.return_value = mock_inner_result

	kin = create_mock_kinematics()
	law = Constitutive(kinematics=kin, parameters=base_parameters)

	ener = law.ener
	assert ener is not None
	# Verify dolfin FEniCS functions were applied to the Green-Lagrange strain E
	mock_dolfin_tr.assert_called_with(kin.E)
	mock_dolfin_inner.assert_called_once_with(kin.E, kin.E)

	mock_dolfin_tr.reset_mock()
	pk2 = law.pk2
	assert pk2 is not None
	mock_dolfin_tr.assert_called_once_with(kin.E)

	pk1 = law.pk1
	assert pk1 is not None
	assert kin.F.called or hasattr(kin, "F")

	cauchy = law.cauchy
	assert cauchy is not None
	assert kin.J.called or hasattr(kin, "J")
