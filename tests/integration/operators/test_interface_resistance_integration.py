"""Integration tests for the InterfaceResistance operator.

Validates the pressure-dependent flux assembly at an interface boundary.
"""

import dolfin
import pytest

from rosaly_hydrogels.operators.interface_resistance import InterfaceResistance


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

	# (10.0 - 5.0) / 2.5 = 2.0 units of flux per unit length
	op = InterfaceResistance(p_pore, q, p_lumen=5.0, resistance=2.5, measure=ds)

	# UnitSquareMesh ds covers 4 sides of length 1.0 each
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert assembled_val == pytest.approx(8.0, rel=1e-3)


def test_zero_pressure_difference() -> None:
	"""Verify that flux is zero when pore and lumen pressures are equal."""
	# 1. Setup
	mesh = dolfin.UnitSquareMesh(2, 2)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	ds = dolfin.Measure("ds", domain=mesh)

	# Set pore pressure equal to lumen pressure
	pressure_val = 7.0
	p = dolfin.interpolate(dolfin.Constant(pressure_val), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)

	# 2. Instantiate Operator
	op = InterfaceResistance(p, q, p_lumen=pressure_val, resistance=1.0, measure=ds)

	# 3. Assemble the action of the form on weight w
	# R = Integral( q * (7.0 - 7.0)/1.0 * ds ) -> should be 0.0
	val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert val == pytest.approx(0.0, abs=1e-12)
