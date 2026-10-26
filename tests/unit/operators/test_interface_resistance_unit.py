"""Unit tests for the InterfaceResistance operator.

This module validates the initialization of the hydraulic resistance term,
ensuring robust handling of input types and strictly positive parameters.
"""

from unittest.mock import MagicMock

import dolfin
import pytest

from fenicsoft.operators.interface_resistance import InterfaceResistance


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

	op_float = InterfaceResistance(p, q, 10.0, resistance=1.0, measure=ds)
	assert hasattr(op_float.res_form, "integrals")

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

	p_expr = dolfin.Expression("10.0 * x[0]", degree=1)

	op = InterfaceResistance(p, q, p_expr, resistance=1.0, measure=ds)

	assert hasattr(op.res_form, "integrals")


def test_interface_initialization_with_val_attribute(setup_basics: tuple) -> None:  # type: ignore
	"""Trigger the 'p_lum_const = p_lumen.val' branch."""
	p, q, ds = setup_basics

	mock_lumen_pressure = MagicMock()
	mock_lumen_pressure.val = dolfin.Constant(5.0)

	op = InterfaceResistance(p, q, mock_lumen_pressure, resistance=1.0, measure=ds)

	assert hasattr(op.res_form, "integrals")


def test_interface_flux_assembly_value() -> None:
	"""Verify the assembled flux for a constant pressure difference.

	Formula: Action of R(p, q) on w where R = Integral_ds( q * (p - p_lum)/R_cell * ds )
	Given: p=10.0, p_lum=5.0, R_cell=2.5, w=1.0, Boundary_Length=4.0
	Result: 1.0 * (10.0 - 5.0)/2.5 * 4.0 = 8.0
	"""
	mesh = dolfin.UnitSquareMesh(4, 4)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	ds = dolfin.Measure("ds", domain=mesh)

	p_pore = dolfin.interpolate(dolfin.Constant(10.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)

	op = InterfaceResistance(p_pore, q, p_lumen=5.0, resistance=2.5, measure=ds)

	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert assembled_val == pytest.approx(8.0, rel=1e-3)


def test_zero_pressure_difference() -> None:
	"""Verify that flux is zero when pore and lumen pressures are equal."""
	mesh = dolfin.UnitSquareMesh(2, 2)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	ds = dolfin.Measure("ds", domain=mesh)

	pressure_val = 7.0
	p = dolfin.interpolate(dolfin.Constant(pressure_val), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)

	op = InterfaceResistance(p, q, p_lumen=pressure_val, resistance=1.0, measure=ds)

	val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert val == pytest.approx(0.0, abs=1e-12)


def test_interface_resistance_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same setup as test_interface_flux_assembly_value (unscaled result: 8.0).
	"""
	mesh = dolfin.UnitSquareMesh(4, 4)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	ds = dolfin.Measure("ds", domain=mesh)

	p_pore = dolfin.interpolate(dolfin.Constant(10.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)

	op = InterfaceResistance(p_pore, q, p_lumen=5.0, resistance=2.5, measure=ds)

	assert op.scale_factor == pytest.approx(1.0)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(8.0, rel=1e-3)


def test_interface_resistance_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitSquareMesh(4, 4)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	ds = dolfin.Measure("ds", domain=mesh)

	p_pore = dolfin.interpolate(dolfin.Constant(10.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)
	k = 1.5e-3

	op = InterfaceResistance(p_pore, q, p_lumen=5.0, resistance=2.5, measure=ds, scale_factor=k)

	assert op.scale_factor == pytest.approx(k)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(k * 8.0, rel=1e-3)
