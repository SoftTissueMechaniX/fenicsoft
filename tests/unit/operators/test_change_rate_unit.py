"""Unit tests for the ChangeRate operator.

This module validates the construction of the time-derivative residual form
and ensures that the time-step update mechanism functions correctly.
"""

import dolfin
import pytest
from dolfin_mech import core

from rosaly_hydrogels.operators.change_rate import ChangeRate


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
	# Default value in __init__ is 0.0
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
