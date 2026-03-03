"""Unit tests for the DarcyGradient operator.

This module validates the construction of the Darcy flux residual form
and ensures dependency on the conductivity tensor and measure.
"""

import dolfin
import pytest

from rosaly_hydrogels.operators.darcy_gradient import DarcyGradient


@pytest.fixture
def darcy_setup() -> tuple:  # type:ignore
	"""Provide a minimal FEniCS setup for Darcy operator testing.

	Returns:
	    tuple: (pressure, test_pressure, conductivity, measure)
	"""
	mesh = dolfin.UnitSquareMesh(1, 1)
	vec = dolfin.FunctionSpace(mesh, "CG", 1)
	p = dolfin.Function(vec)
	q = dolfin.TestFunction(vec)
	k_val = 1e-3
	perm = dolfin.Constant(((k_val, 0), (0, k_val)))
	dx = dolfin.Measure("dx", domain=mesh)
	return p, q, perm, dx


def test_darcy_gradient_initialization(darcy_setup: tuple) -> None:  # type:ignore
	"""Verify that the residual form is a valid dolfin Form.

	Args:
	    darcy_setup: Fixture providing FEniCS objects.
	"""
	p, q, perm, dx = darcy_setup
	op = DarcyGradient(p, q, perm, dx=dx)

	assert hasattr(op.res_form, "integrals")
	assert op.measure == dx


def test_darcy_gradient_missing_dx(darcy_setup: tuple) -> None:  # type:ignore
	"""Verify that an assertion error is raised if dx is not provided."""
	p, q, perm, _ = darcy_setup
	with pytest.raises(AssertionError, match="You must provide a global measure dx"):
		DarcyGradient(p, q, perm, dx=None)


def test_darcy_flux_assembly_value() -> None:
	"""Verify the assembled flux for a linear pressure gradient.

	Formula: Action of R(p, q) on a weight function w where R = Integral( grad(q) . (K . grad(p)) * dx )
	Given:

	    - p = x (so grad(p) = [1, 0])
	    - K = [[2, 0], [0, 2]]
	    - w = x (so grad(w) = [1, 0])

	Result: Area(1.0) * [1, 0] . (2.0 * [1, 0]) = 2.0
	"""
	mesh = dolfin.UnitSquareMesh(10, 10)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	p = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	perm = dolfin.Constant(((2.0, 0.0), (0.0, 2.0)))

	op = DarcyGradient(p, q, perm, dx=dx)

	# action(L, w) replaces the TestFunction in L with the Function w
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert assembled_val == pytest.approx(2.0, rel=1e-12)


def test_darcy_anisotropy_integration() -> None:
	"""Verify that the operator respects conductivity anisotropy."""
	mesh = dolfin.UnitSquareMesh(5, 5)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	p = dolfin.interpolate(dolfin.Expression("x[1]", degree=1), press)
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[1]", degree=1), press)

	perm = dolfin.Constant(((100.0, 0.0), (0.0, 0.0)))

	op = DarcyGradient(p, q, perm, dx=dx)
	val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert pytest.approx(val, abs=1e-12) == 0.0
