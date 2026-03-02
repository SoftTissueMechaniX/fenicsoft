"""Integration tests for the ChangeRate operator.

Validates the numerical assembly of the discrete time-derivative term.
"""

import dolfin
import pytest

from rosaly_hydrogels.operators.change_rate import ChangeRate


def test_change_rate_assembly_value() -> None:
	"""Verify the assembled residual for a constant field change.

	Formula: Action of R(f, q) on w where R = Integral( q * (f - f_n)/dt * dx )
	Given: f=2.0, f_n=1.0, dt=0.5, w=1.0, Area=1.0
	Result: 1.0 * (2.0 - 1.0)/0.5 * 1.0 = 2.0
	"""
	mesh = dolfin.UnitSquareMesh(5, 5)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	f = dolfin.interpolate(dolfin.Constant(2.0), fs)
	f_old = dolfin.interpolate(dolfin.Constant(1.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)

	op = ChangeRate(f, f_old, q, dx=dx)
	op.set_dt(0.5)

	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert assembled_val == pytest.approx(2.0, rel=1e-12)


def test_change_rate_zero_residual() -> None:
	"""Verify that the residual is zero when there is no change in the field."""
	mesh = dolfin.UnitSquareMesh(4, 4)
	dx = dolfin.Measure("dx", domain=mesh)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	f = dolfin.interpolate(dolfin.Constant(5.0), fs)
	f_old = dolfin.interpolate(dolfin.Constant(5.0), fs)
	q = dolfin.TestFunction(fs)

	op = ChangeRate(f, f_old, q, dx=dx)
	op.set_dt(0.1)

	res_vector = dolfin.assemble(op.res_form)

	assert res_vector.norm("l2") == pytest.approx(0.0, abs=1e-15)
