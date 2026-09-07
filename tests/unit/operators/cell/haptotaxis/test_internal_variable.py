"""Unit tests for the substrate projection operator."""

from typing import Any
from unittest.mock import MagicMock

import dolfin
import pytest

from fenicsoft.operators.cell import SubstrateProjection

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_dolfin_objects() -> dict[str, Any]:
	"""Provides standard mocked FEniCS objects needed for the projection operator."""
	return {
		"phi_s_func": MagicMock(),  # Continuous trial function
		"test_phi_s": MagicMock(),  # Test function
		"kin_j": MagicMock(),  # Jacobian
		"phi_s0": 0.5,  # Reference volume fraction (float or Constant)
		"measure": MagicMock(),  # dx measure
	}


# =============================================================================
# Tests: Initialization and UFL Graph Construction
# =============================================================================


def test_substrate_projection_construction(mock_dolfin_objects: dict[str, Any]) -> None:
	r"""Tests that the residual form for the L2 projection assembles correctly.

	By passing MagicMocks for the FEniCS objects, we ensure that the mathematical
	operations (-, /, \*) execute successfully to build the symbolic UFL tree
	without requiring the C++ backend.
	"""
	operator = SubstrateProjection(
		phi_s_func=mock_dolfin_objects["phi_s_func"],
		test_phi_s=mock_dolfin_objects["test_phi_s"],
		kin_j=mock_dolfin_objects["kin_j"],
		phi_s0=mock_dolfin_objects["phi_s0"],
		measure=mock_dolfin_objects["measure"],
	)

	# Verify attributes
	assert operator.measure is mock_dolfin_objects["measure"]
	assert operator.res_form is not None

	# Since res_form is built via MagicMock operator overloading, it evaluates
	# to a new Mock object if the syntax (phi_s_func - (phi_s0 / kin_j)) * test * dx is valid.
	assert isinstance(operator.res_form, MagicMock)


# =============================================================================
# Tests: Singularities / Edge Cases
# =============================================================================


def test_substrate_projection_jacobian_singularity(mock_dolfin_objects: dict[str, Any]) -> None:
	"""Tests that an inverted or collapsed element (J = 0) propagates errors.

	The target concentration (cible = phi_s0 / J) is undefined if J becomes
	exactly 0.0. We verify that this division by zero is caught.
	"""
	# Force the mocked Jacobian to raise a ZeroDivisionError when it is
	# placed in the denominator (using the right-side division dunder method).
	mock_kin_j = mock_dolfin_objects["kin_j"]
	mock_kin_j.__rtruediv__.side_effect = ZeroDivisionError("Jacobian J cannot be zero")

	with pytest.raises(ZeroDivisionError, match="Jacobian J cannot be zero"):
		SubstrateProjection(
			phi_s_func=mock_dolfin_objects["phi_s_func"],
			test_phi_s=mock_dolfin_objects["test_phi_s"],
			kin_j=mock_kin_j,
			phi_s0=mock_dolfin_objects["phi_s0"],
			measure=mock_dolfin_objects["measure"],
		)


def test_substrate_projection_assembly_value() -> None:
	"""Verify that the projection residual evaluates to the exact analytical value.

	We control all inputs on a unit cube (Volume = 1.0):
	- phi_s_func = 5.0
	- phi_s0 = 1.5
	- J = 0.5
	- test_phi_s = 2.0 (applied via dolfin.action)

	Integrand = (5.0 - 1.5 / 0.5) * 2.0 = (5.0 - 3.0) * 2.0 = 4.0.
	Total integral over the unit cube = 4.0.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_s_func = dolfin.interpolate(dolfin.Constant(5.0), fs)
	phi_s0 = dolfin.Constant(1.5)
	kin_j = dolfin.Constant(0.5)

	test_phi_s = dolfin.TestFunction(fs)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SubstrateProjection(phi_s_func=phi_s_func, test_phi_s=test_phi_s, kin_j=kin_j, phi_s0=phi_s0, measure=dx)  # type:ignore

	delta_phi_s = dolfin.interpolate(dolfin.Constant(2.0), fs)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi_s))

	# 5. Assert the assembled math matches our manual calculation exactly
	assert scalar_residual == pytest.approx(4.0)


def test_substrate_projection_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same manufactured setup as test_substrate_projection_assembly_value
	(unscaled result: 4.0).
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_s_func = dolfin.interpolate(dolfin.Constant(5.0), fs)
	phi_s0 = dolfin.Constant(1.5)
	kin_j = dolfin.Constant(0.5)

	test_phi_s = dolfin.TestFunction(fs)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SubstrateProjection(phi_s_func=phi_s_func, test_phi_s=test_phi_s, kin_j=kin_j, phi_s0=phi_s0, measure=dx)  # type:ignore
	assert op.scale_factor == pytest.approx(1.0)

	delta_phi_s = dolfin.interpolate(dolfin.Constant(2.0), fs)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi_s))

	assert scalar_residual == pytest.approx(4.0)


def test_substrate_projection_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_s_func = dolfin.interpolate(dolfin.Constant(5.0), fs)
	phi_s0 = dolfin.Constant(1.5)
	kin_j = dolfin.Constant(0.5)

	test_phi_s = dolfin.TestFunction(fs)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 9.4e-2

	op = SubstrateProjection(
		phi_s_func=phi_s_func, test_phi_s=test_phi_s, kin_j=kin_j, phi_s0=phi_s0, measure=dx, scale_factor=k
	)  # type:ignore
	assert op.scale_factor == pytest.approx(k)

	delta_phi_s = dolfin.interpolate(dolfin.Constant(2.0), fs)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi_s))

	assert scalar_residual == pytest.approx(k * 4.0)
