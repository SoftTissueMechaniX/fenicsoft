"""Integration tests for the DarcyGradient operator assembly.

Validates the numerical accuracy of the diffusion term by comparing
the assembled flux against analytical solutions for linear gradients.
"""

import dolfin
import pytest

from rosaly_hydrogels.operators.darcy_gradient import DarcyGradient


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

	p = dolfin.interpolate(dolfin.Expression("x[1]", degree=1), press)  # grad_p in y
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[1]", degree=1), press)  # grad_w in y

	# High conductivity in X, zero in Y
	perm = dolfin.Constant(((100.0, 0.0), (0.0, 0.0)))

	op = DarcyGradient(p, q, perm, dx=dx)
	val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert pytest.approx(val, abs=1e-12) == 0.0
