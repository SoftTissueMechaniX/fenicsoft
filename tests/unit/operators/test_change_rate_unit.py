"""Unit tests for the ChangeRate operator.

This module validates the construction of the time-derivative residual form
and ensures that the time-step update mechanism functions correctly.
"""

import dolfin
import pytest
from dolfin_mech import core

from fenicsoft.operators.change_rate import ChangeRate


@pytest.fixture
def basic_setup() -> tuple:  # type: ignore
	"""Provide a minimal FEniCS setup for operator testing.

	Returns:
	    tuple: (function, function_old, test_function, measure)
	"""
	mesh = dolfin.UnitSquareMesh(1, 1)
	vec = dolfin.FunctionSpace(mesh, "CG", 1)
	f = dolfin.Function(vec)
	f_old = dolfin.Function(vec)
	q = dolfin.TestFunction(vec)
	dx = dolfin.Measure("dx", domain=mesh)
	return f, f_old, q, dx


def test_change_rate_initialization(basic_setup: tuple) -> None:  # type: ignore
	"""Verify that the residual form is created with a TimeVaryingConstant.

	Args:
	    basic_setup: Fixture providing FEniCS objects.
	"""
	f, f_old, q, dx = basic_setup
	op = ChangeRate(f, f_old, q, dx=dx)

	assert hasattr(op.res_form, "integrals")
	assert isinstance(op.tv_dt, core.TimeVaryingConstant)
	assert float(op.tv_dt.val) == pytest.approx(0.0, abs=1e-12)


def test_change_rate_set_dt(basic_setup: tuple) -> None:  # type: ignore
	"""Verify that updating dt correctly updates the underlying constant.

	Args:
	    basic_setup: Fixture providing FEniCS objects.
	"""
	f, f_old, q, dx = basic_setup
	op = ChangeRate(f, f_old, q, dx=dx)

	new_dt = 0.5
	op.set_dt(new_dt)

	assert float(op.tv_dt.val) == pytest.approx(new_dt, abs=1e-12)


def test_change_rate_missing_dx(basic_setup: tuple) -> None:  # type: ignore
	"""Verify that an assertion error is raised if dx is not provided."""
	f, f_old, q, _ = basic_setup
	with pytest.raises(AssertionError, match="You must provide a global measure dx"):
		ChangeRate(f, f_old, q, dx=None)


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


def test_change_rate_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual."""
	mesh = dolfin.UnitSquareMesh(5, 5)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	f = dolfin.interpolate(dolfin.Constant(2.0), fs)
	f_old = dolfin.interpolate(dolfin.Constant(1.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)

	op = ChangeRate(f, f_old, q, dx=dx)
	op.set_dt(0.5)

	assert op.scale_factor == pytest.approx(1.0)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(2.0, rel=1e-12)


def test_change_rate_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual.

	Reuses the same setup as test_change_rate_assembly_value (unscaled result: 2.0).
	"""
	mesh = dolfin.UnitSquareMesh(5, 5)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	f = dolfin.interpolate(dolfin.Constant(2.0), fs)
	f_old = dolfin.interpolate(dolfin.Constant(1.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)
	k = 4.2

	op = ChangeRate(f, f_old, q, dx=dx, scale_factor=k)
	op.set_dt(0.5)

	assert op.scale_factor == pytest.approx(k)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(k * 2.0, rel=1e-12)
