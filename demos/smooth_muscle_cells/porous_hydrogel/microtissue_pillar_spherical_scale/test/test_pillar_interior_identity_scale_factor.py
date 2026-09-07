"""Unit tests for ``PillarInteriorIdentity``'s ``scale_factor`` parameter.

Status:
	Provisional -- see ``src/characteristic_scales.py``'s own module docstring. Run explicitly,
	e.g. ``pytest demos/smooth_muscle_cells/porous_hydrogel/microtissue_pillar_spherical_scale/test``,
	since this folder is outside the project's own ``testpaths = ["tests"]``.

Mirrors ``tests/unit/operators/test_change_rate_unit.py``'s own fixture/assembly style.
"""

import dolfin
import pytest
from cell_fraction_porous import PillarInteriorIdentity


@pytest.fixture
def basic_setup() -> tuple:  # type: ignore
	"""Provide a minimal FEniCS setup for operator testing.

	Returns:
	    tuple: (function, test_function, measure)
	"""
	mesh = dolfin.UnitSquareMesh(4, 4)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	phi_c = dolfin.interpolate(dolfin.Constant(0.2), fs)
	test = dolfin.TestFunction(fs)
	dx = dolfin.Measure("dx", domain=mesh)
	return phi_c, test, dx


def test_default_scale_factor_is_backward_compatible(basic_setup: tuple) -> None:  # type: ignore
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Args:
	    basic_setup: Fixture providing FEniCS objects.
	"""
	phi_c, test, dx = basic_setup

	op_default = PillarInteriorIdentity(function=phi_c, test=test, measure=dx)
	op_explicit_one = PillarInteriorIdentity(function=phi_c, test=test, measure=dx, scale_factor=1.0)

	assert op_default.scale_factor == pytest.approx(1.0)
	assembled_default = dolfin.assemble(op_default.res_form)
	assembled_explicit_one = dolfin.assemble(op_explicit_one.res_form)
	assert assembled_default.norm("l2") == pytest.approx(assembled_explicit_one.norm("l2"), rel=1e-12)


def test_scale_factor_scales_the_assembled_residual(basic_setup: tuple) -> None:  # type: ignore
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual.

	Args:
	    basic_setup: Fixture providing FEniCS objects.
	"""
	phi_c, test, dx = basic_setup
	k = 3.7e-4

	op_unscaled = PillarInteriorIdentity(function=phi_c, test=test, measure=dx)
	op_scaled = PillarInteriorIdentity(function=phi_c, test=test, measure=dx, scale_factor=k)

	assert op_scaled.scale_factor == pytest.approx(k)

	unscaled_vec = dolfin.assemble(op_unscaled.res_form)
	scaled_vec = dolfin.assemble(op_scaled.res_form)

	assert scaled_vec.norm("l2") == pytest.approx(k * unscaled_vec.norm("l2"), rel=1e-10)


def test_scale_factor_reproduces_the_r_equals_n_r_hat_equivalence(basic_setup: tuple) -> None:  # type: ignore
	"""Literal check of R = N * R_hat for this operator, at the residual (assembled) level.

	This is the residual-normalization mechanism discussed for the nondimensionalized
	monolithic problem: R_c's pillar-only ``PillarInteriorIdentity`` contribution has no
	natural rate/time normalization of its own (unlike the rest of R_c, see this demo's LaTeX
	note), so the *same* physical residual can equivalently be assembled either directly in SI
	units, or with the field pre-scaled to its dimensionless (hat) value and ``scale_factor``
	set to the block's own normalization constant N -- the two must agree exactly.

	Args:
	    basic_setup: Fixture providing FEniCS objects.
	"""
	_, test, dx = basic_setup
	mesh = dx.ufl_domain().ufl_cargo()
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	length_scale = 1.5e-3  # L0, metres
	phi_c_si_value = 2.0e-8  # a raw (SI-scale) Phi_c value, cubic metres
	normalization = length_scale**3  # N = L0**3, this block's own normalization constant

	phi_c_si = dolfin.interpolate(dolfin.Constant(phi_c_si_value), fs)
	phi_c_hat = dolfin.interpolate(dolfin.Constant(phi_c_si_value / length_scale**3), fs)

	op_si = PillarInteriorIdentity(function=phi_c_si, test=test, measure=dx)
	op_hat = PillarInteriorIdentity(function=phi_c_hat, test=test, measure=dx, scale_factor=normalization)

	r_si = dolfin.assemble(op_si.res_form)
	r_hat_times_n = dolfin.assemble(op_hat.res_form)

	assert r_hat_times_n.norm("l2") == pytest.approx(r_si.norm("l2"), rel=1e-9)
