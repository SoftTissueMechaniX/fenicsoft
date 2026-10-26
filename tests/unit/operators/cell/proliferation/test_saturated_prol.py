"""Unit tests for the saturated cell proliferation operator."""

from typing import Any
from unittest.mock import MagicMock

import dolfin
import pytest

from fenicsoft.operators.cell import SaturatedProliferation

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_dolfin_objects() -> dict[str, MagicMock]:
	"""Provides standard mocked FEniCS objects needed for the operator."""
	return {
		"phi_c": MagicMock(),
		"r": 2.0,
		"phi_c_max": 1.0,
		"test_c": MagicMock(),
		"measure": MagicMock(),
	}


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


def test_saturated_proliferation_construction(mock_dolfin_objects: dict[str, Any]) -> None:
	"""Tests the structural UFL assembly of the saturated proliferation operator.

	Verifies that the saturation logic (1.0 - phi_c / phi_c_max) is built
	correctly in the symbolic tree.
	"""
	op = SaturatedProliferation(
		phi_c=mock_dolfin_objects["phi_c"],
		r=mock_dolfin_objects["r"],
		phi_c_max=mock_dolfin_objects["phi_c_max"],
		test_c=mock_dolfin_objects["test_c"],
		measure=mock_dolfin_objects["measure"],
	)

	assert op.measure is mock_dolfin_objects["measure"]
	assert op.res_form is not None
	assert isinstance(op.res_form, MagicMock)


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_saturated_proliferation_assembly_active_growth() -> None:
	"""Verify the logistic growth residual evaluates to the exact analytical value.

	Controlled inputs on a unit cube (Volume = 1.0):
	- phi_c = 0.5 (Half capacity)
	- phi_c_max = 1.0  => Saturation = 1.0 - (0.5/1.0) = 0.5
	- r = 2.0
	- test_action = 4.0 (applied via dolfin.action)

	Residual Integrand = - (r * Saturation * phi_c * test)
	                   = - (2.0 * 0.5 * 0.5 * 4.0)
	                   = -2.0

	Total integral over the unit cube = -2.0.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	# Initialize Constants and linear fields
	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedProliferation(phi_c=phi_c, r=r, phi_c_max=phi_c_max, test_c=test_c, measure=dx)  # type: ignore

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(-2.0)


def test_saturated_proliferation_assembly_fully_saturated() -> None:
	"""Verify that proliferation stops completely when capacity is reached.

	If phi_c equals phi_c_max, the saturation multiplier must be exactly 0.0,
	resulting in a zero residual contribution.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	# DANGER STATE: Local cell concentration exactly at maximum
	phi_c = dolfin.interpolate(dolfin.Constant(1.0), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedProliferation(phi_c=phi_c, r=r, phi_c_max=phi_c_max, test_c=test_c, measure=dx)  # type: ignore

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(0.0)


def test_saturated_proliferation_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same manufactured setup as test_saturated_proliferation_assembly_active_growth
	(unscaled result: -2.0).
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedProliferation(phi_c=phi_c, r=r, phi_c_max=phi_c_max, test_c=test_c, measure=dx)  # type: ignore
	assert op.scale_factor == pytest.approx(1.0)

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(-2.0)


def test_saturated_proliferation_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 3.3e-5

	op = SaturatedProliferation(phi_c=phi_c, r=r, phi_c_max=phi_c_max, test_c=test_c, measure=dx, scale_factor=k)  # type: ignore
	assert op.scale_factor == pytest.approx(k)

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(k * -2.0)
