"""Unit tests for the HyperElasticity operator."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from rosaly_hydrogels.operators.hyper_elasticity.ener import HyperElasticity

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


@patch("rosaly_hydrogels.operators.hyper_elasticity.ener.residual.dolfin.derivative")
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
# Tests: Time and Step Updates (Duck Typing Logic)
# =============================================================================


@patch("rosaly_hydrogels.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_set_value_at_t_step_active_material(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""Tests the update logic for a single active material (has set_k_step)."""
	# Setup the mock material to explicitly have the set_k_step method
	mock_mat = mock_dependencies["material"]
	mock_mat.set_k_step = MagicMock()
	mock_mat.update_time = MagicMock()

	op = HyperElasticity(**mock_dependencies)

	op.set_value_at_t_step(0.75)

	# Verify the step ID and time were properly delegated to the material
	mock_mat.set_k_step.assert_called_once_with(2)
	mock_mat.update_time.assert_called_once_with(0.75)


@patch("rosaly_hydrogels.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_set_value_at_t_step_composite_material(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""Tests the update logic for a composite material.

	Ensures that if the main material doesn't have set_k_step, it iterates
	through its components and updates those that do.
	"""
	mock_mat = mock_dependencies["material"]

	# 1. Ensure the main material does NOT have set_k_step to hit the `elif` branch
	del mock_mat.set_k_step

	# 2. Create sub-components (one active, one passive)
	active_comp = MagicMock()
	active_comp.set_k_step = MagicMock()

	passive_comp = MagicMock()
	del passive_comp.set_k_step  # This one should just be skipped safely

	mock_mat.components = [active_comp, passive_comp]
	mock_mat.update_time = MagicMock()

	op = HyperElasticity(**mock_dependencies)
	op.set_value_at_t_step(0.5)

	# Verify the active component received the step ID
	active_comp.set_k_step.assert_called_once_with(2)

	# Verify the main composite material still received the time update
	mock_mat.update_time.assert_called_once_with(0.5)


@patch("rosaly_hydrogels.operators.hyper_elasticity.ener.residual.dolfin.derivative")
def test_set_value_at_t_step_standard_material(
	mock_dolfin_derivative: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""Tests the update logic for a standard passive material.

	Ensures that calling the update method doesn't crash if the material
	has neither `set_k_step` nor `components`.
	"""
	mock_mat = mock_dependencies["material"]

	# Strip both attributes to simulate a plain hyperelastic material (e.g., Neo-Hookean)
	del mock_mat.set_k_step
	del mock_mat.components
	mock_mat.update_time = MagicMock()

	op = HyperElasticity(**mock_dependencies)

	try:
		op.set_value_at_t_step(1.0)
	except Exception as e:
		pytest.fail(f"Standard material update failed with: {e}")

	# The time update should still be propagated
	mock_mat.update_time.assert_called_once_with(1.0)
