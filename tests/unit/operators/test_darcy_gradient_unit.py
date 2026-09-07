"""Unit tests for the DarcyGradient operator.

This module validates the construction of the Darcy flux residual form
and ensures dependency on the conductivity tensor and measure.
"""

import dolfin
import pytest

from fenicsoft.operators.darcy_gradient import DarcyGradient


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


def test_darcy_gradient_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same setup as test_darcy_flux_assembly_value (unscaled result: 2.0).
	"""
	mesh = dolfin.UnitSquareMesh(10, 10)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	p = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	perm = dolfin.Constant(((2.0, 0.0), (0.0, 2.0)))

	op = DarcyGradient(p, q, perm, dx=dx)

	assert op.scale_factor == pytest.approx(1.0)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(2.0, rel=1e-12)


def test_darcy_gradient_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitSquareMesh(10, 10)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	p = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	perm = dolfin.Constant(((2.0, 0.0), (0.0, 2.0)))
	k = 0.37

	op = DarcyGradient(p, q, perm, dx=dx, scale_factor=k)

	assert op.scale_factor == pytest.approx(k)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(k * 2.0, rel=1e-12)
