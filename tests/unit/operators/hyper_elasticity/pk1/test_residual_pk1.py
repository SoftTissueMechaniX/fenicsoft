"""Unit tests for the HyperElasticity operator using PK1 formulation."""

from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.operators.hyper_elasticity.pk1 import HyperElasticity

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_dependencies() -> dict[str, MagicMock]:
	"""Provides a dictionary of mocked FEniCS objects and material properties.

	This fixture creates a hierarchical mock for the material, including its
	kinematics and PK1 stress tensor, to satisfy the HyperElasticity
	constructor without requiring a live dolfin environment.
	"""
	material = MagicMock()
	kin = MagicMock()
	kin.F = MagicMock()
	material.kinematics = kin
	material.pk1 = MagicMock()

	return {
		"disp": MagicMock(),
		"disp_test": MagicMock(),
		"material": material,
		"measure": MagicMock(),
		"k_step": 2,
	}


# =============================================================================
# Tests: UFL Graph Construction
# =============================================================================


@patch("rosaly_hydrogels.operators.hyper_elasticity.pk1.residual.dolfin.inner")
@patch("rosaly_hydrogels.operators.hyper_elasticity.pk1.residual.dolfin.derivative")
def test_hyperelasticity_pk1_construction(
	mock_derivative: MagicMock,
	mock_inner: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	"""Tests the structural UFL assembly with mocks."""
	mock_df_test = MagicMock()
	mock_derivative.return_value = mock_df_test
	mock_inner.return_value = MagicMock()

	op = HyperElasticity(**mock_dependencies)

	assert op.res_form is not None
	mock_derivative.assert_called_once()
	mock_inner.assert_called_once()


# =============================================================================
# Tests: Time and Step Updates (Logic Only)
# =============================================================================


@patch.object(HyperElasticity, "__init__", return_value=None)
def test_set_value_at_t_step_active_material(mock_init: MagicMock, mock_dependencies: dict[str, Any]) -> None:
	"""Tests logic without triggering UFL shape validation."""
	op = HyperElasticity(**mock_dependencies)
	op.material = mock_dependencies["material"]
	op.k_step = mock_dependencies["k_step"]

	op.set_value_at_t_step(0.75)

	op.material.set_k_step.assert_called_once_with(2)
	op.material.update_time.assert_called_once_with(0.75)


@patch.object(HyperElasticity, "__init__", return_value=None)
def test_set_value_at_t_step_composite_material(mock_init: MagicMock, mock_dependencies: dict[str, Any]) -> None:
	"""Test time update logic for a composite material with sub-components.

	Verifies that if the main material lacks `set_k_step` but has a `components`
	attribute, the operator correctly propagates the step ID to each sub-component.
	"""
	op = HyperElasticity(**mock_dependencies)
	mock_mat = mock_dependencies["material"]
	del mock_mat.set_k_step

	active_comp = MagicMock()
	active_comp.set_k_step = MagicMock()
	mock_mat.components = [active_comp]

	op.material = mock_mat
	op.k_step = mock_dependencies["k_step"]

	op.set_value_at_t_step(0.5)
	active_comp.set_k_step.assert_called_once_with(2)


@patch.object(HyperElasticity, "__init__", return_value=None)
def test_set_value_at_t_step_standard_material(mock_init: MagicMock, mock_dependencies: dict[str, Any]) -> None:
	"""Test time update logic for a standard material without step-specific methods.

	Ensures that even if `set_k_step` or `components` are missing, the
	foundational `update_time` method is still called on the material.
	"""
	op = HyperElasticity(**mock_dependencies)
	mock_mat = mock_dependencies["material"]
	del mock_mat.set_k_step
	del mock_mat.components

	op.material = mock_mat
	op.k_step = mock_dependencies["k_step"]

	op.set_value_at_t_step(1.0)
	op.material.update_time.assert_called_once_with(1.0)


@patch.object(HyperElasticity, "__init__", return_value=None)
def test_set_value_at_t_step_composite_no_k_step_method(
	mock_init: MagicMock, mock_dependencies: dict[str, Any]
) -> None:
	"""Closes the gap: material has components, but components lack set_k_step."""
	op = HyperElasticity(**mock_dependencies)
	mock_mat = mock_dependencies["material"]
	del mock_mat.set_k_step

	# Component exists but has no set_k_step method
	passive_comp = MagicMock(spec=[])
	mock_mat.components = [passive_comp]

	op.material = mock_mat
	op.k_step = mock_dependencies["k_step"]

	# This should run without AttributeError and call update_time
	op.set_value_at_t_step(0.5)

	mock_mat.update_time.assert_called_once_with(0.5)


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


class MockMaterialPK1:
	"""A dummy material class to test FEniCS assembly without instantiating a full complex constitutive law."""

	def __init__(self, kinematics: Kinematics) -> None:
		"""Initialise mock dummy."""
		self.kinematics = kinematics
		# Mock PK1 stress as a constant 10.0 * Identity matrix
		self.pk1 = dolfin.Constant(((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0)))

	def update_time(self, t_step: float) -> None:
		"""update_time method."""
		pass


def test_hyperelasticity_pk1_assembly_value() -> None:
	"""Verify that the PK1 residual evaluates to the exact analytical value.

	Controlled inputs on a unit cube (Volume = 1.0):
	- Displacement u = 0, so F = I.
	- Material P (PK1) = 10.0 * I.
	- Test action delta_u = [x, y, z]^T => dF = grad(delta_u) = I.

	Residual Integrand = P : dF
	                   = (10.0 * I) : I
	                   = 10.0 * tr(I)
	                   = 30.0

	Total integral over the unit cube = 30.0.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	kin = Kinematics(u)
	dummy_material = MockMaterialPK1(kin)

	op = HyperElasticity(
		disp=u,
		disp_test=test_u,
		material=dummy_material,  # type: ignore
		measure=dx,
	)

	# Apply a controlled test field (delta_u = [x, y, z])
	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)

	# action() resolves the weak form into a computable scalar
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(30.0)
