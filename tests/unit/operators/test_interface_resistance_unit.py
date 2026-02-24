"""Unit tests for the InterfaceResistance operator.

This module validates the initialization of the hydraulic resistance term,
ensuring robust handling of input types and strictly positive parameters.
"""

from unittest.mock import MagicMock

import dolfin
import pytest

from rosaly_hydrogels.operators.interface_resistance import InterfaceResistance


@pytest.fixture
def setup_basics() -> tuple:  # type:ignore
	"""Provide minimal FEniCS objects for interface testing."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	p = dolfin.Function(press)
	q = dolfin.TestFunction(press)
	ds = dolfin.Measure("ds", domain=mesh)
	return p, q, ds


def test_interface_initialization_types(setup_basics: tuple) -> None:  # type:ignore
	"""Verify that p_lumen is correctly handled as float or Constant.

	Args:
	    setup_basics: Fixture providing FEniCS objects.
	"""
	p, q, ds = setup_basics

	# Test with float
	op_float = InterfaceResistance(p, q, 10.0, resistance=1.0, measure=ds)
	assert hasattr(op_float.res_form, "integrals")

	# Test with Constant
	op_const = InterfaceResistance(p, q, dolfin.Constant(5.0), resistance=1.0, measure=ds)
	assert hasattr(op_const.res_form, "integrals")


def test_interface_resistance_validation(setup_basics: tuple) -> None:  # type:ignore
	"""Ensure that non-positive resistance raises an AssertionError."""
	p, q, ds = setup_basics
	with pytest.raises(AssertionError, match="Resistance must be strictly positive"):
		InterfaceResistance(p, q, 10.0, resistance=0.0, measure=ds)


def test_interface_missing_measure(setup_basics: tuple) -> None:  # type:ignore
	"""Ensure that missing measure raises an AssertionError."""
	p, q, _ = setup_basics
	with pytest.raises(AssertionError, match="provide an interface measure"):
		InterfaceResistance(p, q, 10.0, resistance=1.0, measure=None)


def test_interface_initialization_expression(setup_basics: tuple) -> None:  # type:ignore
	"""Verify that p_lumen is correctly handled when passed as an Expression."""
	p, q, ds = setup_basics

	# Create a spatial expression for lumen pressure
	p_expr = dolfin.Expression("10.0 * x[0]", degree=1)

	# This will trigger the 'else' branch because it's not a float/int
	# and doesn't have a '.val' attribute.
	op = InterfaceResistance(p, q, p_expr, resistance=1.0, measure=ds)

	assert hasattr(op.res_form, "integrals")


def test_interface_initialization_with_val_attribute(setup_basics: tuple) -> None:  # type: ignore
	"""Trigger the 'p_lum_const = p_lumen.val' branch (Line 66)."""
	p, q, ds = setup_basics

	# 1. Create a mock object that mimics a TimeVaryingConstant
	mock_lumen_pressure = MagicMock()
	# Assign a real dolfin Constant to the .val attribute so the UFL form is valid
	mock_lumen_pressure.val = dolfin.Constant(5.0)

	# 2. Instantiate the operator
	# This will trigger: elif hasattr(p_lumen, "val"): p_lum_const = p_lumen.val
	op = InterfaceResistance(p, q, mock_lumen_pressure, resistance=1.0, measure=ds)

	# 3. Verify the form was created
	assert hasattr(op.res_form, "integrals")
