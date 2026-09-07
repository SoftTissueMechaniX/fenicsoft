"""Unit tests for the HyperElasticity operator."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from fenicsoft.operators.hyper_elasticity.ener import HyperElasticity

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_dependencies() -> dict[str, MagicMock]:
	"""Provides standard mocked dependencies for the HyperElasticity operator."""
	material = MagicMock()
	material.ener = MagicMock()

	return {
		"disp": MagicMock(),
		"disp_test": MagicMock(),
		"material": material,
		"measure": MagicMock(),
		"k_step": 2,
	}


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


@patch("fenicsoft.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_hyperelasticity_construction(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""Tests the structural UFL assembly of the hyperelasticity operator.

	Verifies that the Fréchet derivative of the strain energy is computed
	with respect to the displacement in the direction of the test function.
	"""
	mock_derivative_result = MagicMock()
	mock_dolfin_derivative.return_value = mock_derivative_result

	op = HyperElasticity(
		disp=mock_dependencies["disp"],
		disp_test=mock_dependencies["disp_test"],
		material=mock_dependencies["material"],
		measure=mock_dependencies["measure"],
		k_step=mock_dependencies["k_step"],
	)

	assert op.measure is mock_dependencies["measure"]
	assert op.k_step == 2
	assert op.res_form is not None

	# Verify dolfin.derivative was called with (Psi, u, delta_u)
	mock_dolfin_derivative.assert_called_once_with(
		mock_dependencies["material"].ener,
		mock_dependencies["disp"],
		mock_dependencies["disp_test"],
	)


# =============================================================================
# Tests: Time and Step Updates
# =============================================================================


@patch("fenicsoft.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_set_value_at_t_step_active_material(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""Tests the update logic for a single active material (has set_k_step)."""
	mock_mat = mock_dependencies["material"]
	mock_mat.set_k_step = MagicMock()
	mock_mat.update_time = MagicMock()

	op = HyperElasticity(**mock_dependencies)

	op.set_value_at_t_step(0.75)

	# Verify the step ID and time were properly delegated to the material
	mock_mat.set_k_step.assert_called_once_with(2)
	mock_mat.update_time.assert_called_once_with(0.75)


@patch("fenicsoft.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_set_dt_with_attribute(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""Tests set_dt when the material possesses the set_dt method."""
	mock_mat = mock_dependencies["material"]

	# Explicitly mock the set_dt method
	mock_mat.set_dt = MagicMock()

	op = HyperElasticity(**mock_dependencies)
	op.set_dt(0.05)

	# Verify the dt value was correctly delegated
	mock_mat.set_dt.assert_called_once_with(0.05)


@patch("fenicsoft.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_set_dt_without_attribute(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""Tests set_dt safely skips execution when the material lacks the set_dt method."""

	# We use a standard object (not a MagicMock) to guarantee it does not expose a
	# `set_dt` attribute by default, unlike a MagicMock which would auto-create one.
	class BasicMaterial:
		def __init__(self) -> None:
			self.ener = MagicMock()

	mock_dependencies["material"] = BasicMaterial()

	op = HyperElasticity(**mock_dependencies)

	# No assertion needed: if the `hasattr` guard in `set_dt` were missing or broken,
	# this call would itself raise AttributeError and fail the test.
	op.set_dt(0.05)


@patch("fenicsoft.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_hyperelasticity_default_scale_factor_is_backward_compatible(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual."""
	mock_dolfin_derivative.return_value = MagicMock()

	op = HyperElasticity(
		disp=mock_dependencies["disp"],
		disp_test=mock_dependencies["disp_test"],
		material=mock_dependencies["material"],
		measure=mock_dependencies["measure"],
		k_step=mock_dependencies["k_step"],
	)

	assert op.scale_factor == pytest.approx(1.0)


@patch("fenicsoft.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_hyperelasticity_scale_factor_is_stored(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""A custom scale_factor is stored as given, for later inspection or assertion."""
	mock_dolfin_derivative.return_value = MagicMock()
	k = 5.0e-3

	op = HyperElasticity(
		disp=mock_dependencies["disp"],
		disp_test=mock_dependencies["disp_test"],
		material=mock_dependencies["material"],
		measure=mock_dependencies["measure"],
		k_step=mock_dependencies["k_step"],
		scale_factor=k,
	)

	assert op.scale_factor == pytest.approx(k)
