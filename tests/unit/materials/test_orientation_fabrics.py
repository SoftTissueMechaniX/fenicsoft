"""Unit tests for the Fiber Orientation Vector factory methods.

This module validates the construction, trigonometric conversions, random
generation, and strict mathematical normalization of 3D fiber orientation
fields used in anisotropic active stress models.
"""

import math

import dolfin
import numpy as np
import pytest
from ufl_legacy import replace as ufl_replace
from ufl_legacy.core.expr import Expr as UflExpr

from rosaly_hydrogels.materials import orientation_factory_methods as fiber_orientation

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def unit_cube_mesh() -> dolfin.Mesh:
	"""Provides a basic 1x1x1 FEniCS mesh for evaluating UFL spatial expressions.

	Returns:
	    dolfin.Mesh: A standard unit cube mesh.
	"""
	return dolfin.UnitCubeMesh(1, 1, 1)


@pytest.fixture
def vector_function_space(unit_cube_mesh: dolfin.Mesh) -> dolfin.FunctionSpace:
	"""Provides a VectorFunctionSpace for projecting UFL vectors.

	Args:
	    unit_cube_mesh: The computational domain.

	Returns:
	    dolfin.FunctionSpace: A continuous Galerkin vector function space.
	"""
	return dolfin.VectorFunctionSpace(unit_cube_mesh, "CG", 1)


def evaluate_ufl_at_center(expr: UflExpr, space: dolfin.FunctionSpace) -> tuple[float, float, float]:
	"""Helper to evaluate a UFL vector expression at the center of the domain.

	Args:
	    expr: The UFL expression to evaluate.
	    space: The function space to project onto.

	Returns:
	    tuple[float, float, float]: The (x, y, z) components evaluated at (0.5, 0.5, 0.5).
	"""
	projected_field = dolfin.project(expr, space)

	# Use numpy arrays and .eval() to bypass __call__ linter errors on MultiMeshFunctions
	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	return float(val[0]), float(val[1]), float(val[2])


# =============================================================================
# Tests: Initialization and Normalization
# =============================================================================


def test_raw_vector_normalization(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies that a non-unit raw tuple vector is strictly normalized."""
	f0_expr = fiber_orientation.from_vector((3.0, 4.0, 0.0))

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	assert vx == pytest.approx(0.6, abs=1e-8)
	assert vy == pytest.approx(0.8, abs=1e-8)
	assert vz == pytest.approx(0.0, abs=1e-8)


def test_raw_vector_from_ufl(vector_function_space: dolfin.FunctionSpace) -> None:
	"""Verifies that an existing UFL expression or Constant bypasses tuple conversion."""
	raw_const = dolfin.Constant((0.0, 3.0, 4.0))
	f0_expr = fiber_orientation.from_vector(raw_const)

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	assert vx == pytest.approx(0.0, abs=1e-8)
	assert vy == pytest.approx(0.6, abs=1e-8)
	assert vz == pytest.approx(0.8, abs=1e-8)


# =============================================================================
# Tests: Spherical Coordinates
# =============================================================================


def test_from_spherical_angles_degrees(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies fiber generation from spherical angles in degrees."""
	f0_expr = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0, in_degrees=True)

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(expected_val, abs=1e-8)
	assert vz == pytest.approx(0.0, abs=1e-8)


def test_from_spherical_angles_radians(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies fiber generation from spherical angles in radians."""
	f0_expr = fiber_orientation.from_spherical_angles(polar_angle=math.pi / 4.0, azimuth_angle=0.0, in_degrees=False)

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(0.0, abs=1e-8)
	assert vz == pytest.approx(expected_val, abs=1e-8)


# =============================================================================
# Tests: Direction Angles
# =============================================================================


def test_from_direction_angles_perfect_unit(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies fiber generation from direction angles that form a perfect unit vector."""
	f0_expr = fiber_orientation.from_direction_angles(alpha=60.0, beta=60.0, gamma=45.0, in_degrees=True)

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	assert vx == pytest.approx(0.5, abs=1e-8)
	assert vy == pytest.approx(0.5, abs=1e-8)
	assert vz == pytest.approx(math.sqrt(2.0) / 2.0, abs=1e-8)


def test_from_direction_angles_radians(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies fiber generation from direction angles in radians."""
	f0_expr = fiber_orientation.from_direction_angles(
		alpha=math.pi / 3.0, beta=math.pi / 3.0, gamma=math.pi / 4.0, in_degrees=False
	)

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	assert vx == pytest.approx(0.5, abs=1e-8)
	assert vy == pytest.approx(0.5, abs=1e-8)
	assert vz == pytest.approx(math.sqrt(2.0) / 2.0, abs=1e-8)


# =============================================================================
# Tests: Spatially Varying Field
# =============================================================================


def test_spatially_varying_fiber_angles(
	unit_cube_mesh: dolfin.Mesh, vector_function_space: dolfin.FunctionSpace
) -> None:
	r"""Verifies that UFL spatial coordinates act as dynamic angles."""
	coord = dolfin.SpatialCoordinate(unit_cube_mesh)

	f0_expr = fiber_orientation.from_spherical_angles(
		polar_angle=coord[0] * 90.0,  # type: ignore
		azimuth_angle=0.0,
		in_degrees=True,
	)

	eval_point = dolfin.Constant((0.5, 0.5, 0.5))
	f0_exact = ufl_replace(f0_expr, {coord: eval_point})  # type:ignore

	vx, vy, vz = evaluate_ufl_at_center(f0_exact, vector_function_space)  # type:ignore

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(0.0, abs=1e-8)
	assert vz == pytest.approx(expected_val, abs=1e-8)


def test_spatially_varying_fiber_angles_radians(
	unit_cube_mesh: dolfin.Mesh, vector_function_space: dolfin.FunctionSpace
) -> None:
	r"""Verifies that UFL spatial coordinates act as dynamic angles."""
	coord = dolfin.SpatialCoordinate(unit_cube_mesh)

	f0_expr = fiber_orientation.from_spherical_angles(
		polar_angle=coord[0] * math.pi / 2,  # type: ignore
		azimuth_angle=0.0,
		in_degrees=False,
	)

	eval_point = dolfin.Constant((0.5, 0.5, 0.5))
	f0_exact = ufl_replace(f0_expr, {coord: eval_point})  # type:ignore

	vx, vy, vz = evaluate_ufl_at_center(f0_exact, vector_function_space)  # type:ignore

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(0.0, abs=1e-8)
	assert vz == pytest.approx(expected_val, abs=1e-8)


# =============================================================================
# Tests: Stochastic Fields
# =============================================================================


def test_random_field_normalization(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies that a spatially varying random field maintains strict unit normalization."""
	f0_expr = fiber_orientation.from_random_field(mesh=unit_cube_mesh, seed=42)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	norm = math.sqrt(val[0] ** 2 + val[1] ** 2 + val[2] ** 2)
	assert norm == pytest.approx(1.0, abs=1e-8)


def test_random_field_no_seed(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies random field generation without a fixed seed (coverage for seed=None branches)."""
	f0_expr = fiber_orientation.from_random_field(mesh=unit_cube_mesh, seed=None)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	norm = math.sqrt(val[0] ** 2 + val[1] ** 2 + val[2] ** 2)
	assert norm == pytest.approx(1.0, abs=1e-8)


def test_dispersed_direction_normalization(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies that a dispersed field maintains strict unit normalization."""
	base_f0 = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0)

	f0_expr = fiber_orientation.from_dispersed_direction(
		mean_direction=base_f0, mesh=unit_cube_mesh, max_angle=30.0, seed=100
	)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	norm = math.sqrt(val[0] ** 2 + val[1] ** 2 + val[2] ** 2)
	assert norm == pytest.approx(1.0, abs=1e-8)


def test_dispersed_direction_x_aligned_no_seed(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies dispersion when the base vector is highly aligned with the X-axis and no seed is used.

	This specifically provides coverage for the singularity avoidance fallback branch
	(f0_x**2 > 0.95**2), forcing the code to use e_y instead of e_x as the orthogonal reference.
	"""
	# Align perfectly with the X-axis (f0_x = 1.0)
	base_f0 = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=0.0)

	f0_expr = fiber_orientation.from_dispersed_direction(
		mean_direction=base_f0, mesh=unit_cube_mesh, max_angle=15.0, seed=None
	)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	norm = math.sqrt(val[0] ** 2 + val[1] ** 2 + val[2] ** 2)
	assert norm == pytest.approx(1.0, abs=1e-8)
