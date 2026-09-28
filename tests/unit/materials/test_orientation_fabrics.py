"""Unit tests for the Fiber Orientation Vector factory methods.

This module validates the construction, trigonometric conversions, random
generation, and strict mathematical normalization of 3D fiber orientation
fields used in anisotropic active stress models.
"""

import math
from typing import Sequence
from unittest.mock import MagicMock, patch

import dolfin
import numpy as np
import pytest
from ufl_legacy import replace as ufl_replace
from ufl_legacy.core.expr import Expr as UflExpr

from fenicsoft.materials import orientation_factory_methods as fiber_orientation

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

	norm = np.linalg.norm(val)
	assert norm == pytest.approx(1.0, abs=1e-8)


def test_random_field_no_seed(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies random field generation without a fixed seed (coverage for seed=None branches)."""
	f0_expr = fiber_orientation.from_random_field(mesh=unit_cube_mesh, seed=None)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	norm = np.linalg.norm(val)
	assert norm == pytest.approx(1.0, abs=1e-8)


def test_random_planar_field_normalization_and_in_plane(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies unit normalization and that the default (z-normal) plane restriction holds.

	``from_random_planar_field`` uses a "CG" theta field by default, so the raw
	expression is pointwise unit-norm but its *direction* varies within an
	element. A plain L2 projection onto DG0 averages that varying direction
	over each cell, which does not itself preserve unit norm (vector-average
	shrinkage). ``project_and_normalize`` renormalizes the discrete result
	after projection -- exact here since it is already piecewise constant.
	"""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=42)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	normalized_field = fiber_orientation.project_and_normalize(f0_expr, dg0_space)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))

	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)
	assert val[2] == pytest.approx(0.0, abs=1e-8)


def test_random_planar_field_no_seed(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies random planar field generation without a fixed seed (coverage for seed=None branch)."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=None)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	normalized_field = fiber_orientation.project_and_normalize(f0_expr, dg0_space)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))

	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)
	assert val[2] == pytest.approx(0.0, abs=1e-8)


def test_random_planar_field_alternate_normal_axis(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies that a non-default ``normal_axis`` zeroes the correct component instead."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, normal_axis=0, seed=7)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	normalized_field = fiber_orientation.project_and_normalize(f0_expr, dg0_space)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))

	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)
	assert val[0] == pytest.approx(0.0, abs=1e-8)


def test_random_planar_field_dg0_family(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies the ``family``/``degree`` override still normalizes correctly on a DG0 space."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, family="DG", degree=0, seed=3)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)
	assert val[2] == pytest.approx(0.0, abs=1e-8)


def test_random_planar_field_invalid_normal_axis(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies that an out-of-range ``normal_axis`` is rejected instead of silently misbehaving."""
	with pytest.raises(ValueError, match="normal_axis must be 0, 1, or 2"):
		fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, normal_axis=3, seed=1)


def test_project_and_normalize_exact_on_dg0(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies project_and_normalize preserves in-plane unit norm on a coarse mesh.

	Uses the same seed/mesh combination that previously exposed the vector-
	averaging shrinkage bug (norm ~0.62 instead of 1.0) to guard against
	regression.
	"""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=42)
	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)

	naive_projection = dolfin.project(f0_expr, dg0_space)
	val_naive = np.zeros(3)
	naive_projection.eval(val_naive, np.array([0.5, 0.5, 0.5]))
	assert np.linalg.norm(val_naive) < 1.0 - 1e-3  # sanity: the naive path IS lossy here

	normalized_field = fiber_orientation.project_and_normalize(f0_expr, dg0_space)
	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))
	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)


def test_project_and_normalize_exact_at_nodes_any_space(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies exact unit norm at mesh nodes, for both DG0 and CG1 target spaces."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=42)

	for family, degree in [("DG", 0), ("CG", 1)]:
		space = dolfin.VectorFunctionSpace(unit_cube_mesh, family, degree)
		normalized_field = fiber_orientation.project_and_normalize(f0_expr, space)

		val = np.zeros(3)
		normalized_field.eval(val, np.array([0.0, 0.0, 0.0]))  # a genuine mesh vertex

		assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8), f"failed for {family}{degree}"


def test_project_and_normalize_cg1_interior_point_not_guaranteed_unit(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Documents that CG1 interpolation between nodes does not preserve unit norm at interior points.

	Not a bug: this is the unavoidable "average of unit vectors is not a
	unit vector" effect, now deferred to interpolation-time instead of
	projection-time. Every DOF (nodal value) is still exactly unit -- see
	test_project_and_normalize_exact_at_nodes_any_space.
	"""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=42)
	cg1_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "CG", 1)

	normalized_field = fiber_orientation.project_and_normalize(f0_expr, cg1_space)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))  # interior point, not a node

	assert abs(np.linalg.norm(val) - 1.0) > 1e-3


def test_project_and_normalize_norm_eps_skip(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies that project_and_normalize skips normalization for degenerate vectors.

	This ensures that vector fields with norms below `norm_eps` are not
	divided by zero, preventing NaN values from propagating.
	"""
	# Create a completely degenerate (zero) vector field
	f0_expr = dolfin.Constant((0.0, 0.0, 0.0))
	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)

	# Project and normalize with a strict epsilon
	normalized_field = fiber_orientation.project_and_normalize(f0_expr, dg0_space, norm_eps=1e-12)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))

	# The field should remain exactly zero
	assert np.linalg.norm(val) == pytest.approx(0.0, abs=1e-15)
	assert val[0] == pytest.approx(0.0, abs=1e-15)
	assert val[1] == pytest.approx(0.0, abs=1e-15)
	assert val[2] == pytest.approx(0.0, abs=1e-15)


@patch("dolfin.project")
def test_project_and_normalize_kwargs_forwarding(
	mock_project: MagicMock, vector_function_space: dolfin.FunctionSpace
) -> None:
	"""Verifies that extra keyword arguments are forwarded to dolfin.project."""
	# Setup mock function properties to satisfy the array reshaping
	mock_func = MagicMock(spec=dolfin.Function)
	mock_vec = MagicMock()
	# Provide a dummy flat array of length 3 to match a single 3D DOF
	mock_vec.get_local.return_value = np.array([1.0, 0.0, 0.0])
	mock_func.vector.return_value = mock_vec
	mock_project.return_value = mock_func

	# Mock the target space to return a sub-space dimension of 3 (x, y, z)
	mock_space = MagicMock(spec=dolfin.FunctionSpace)
	mock_space.num_sub_spaces.return_value = 3

	f0_expr = dolfin.Constant((1.0, 0.0, 0.0))

	# Call with custom solver and preconditioner kwargs
	fiber_orientation.project_and_normalize(f0_expr, mock_space, solver_type="cg", preconditioner_type="jacobi")

	# Verify dolfin.project was called with the exact kwargs
	mock_project.assert_called_once_with(f0_expr, mock_space, solver_type="cg", preconditioner_type="jacobi")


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

	norm = np.linalg.norm(val)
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

	norm = np.linalg.norm(val)
	assert norm == pytest.approx(1.0, abs=1e-8)


def test_dispersed_direction_radians(unit_cube_mesh: dolfin.Mesh) -> None:
	"""Verifies that dispersion correctly bypasses the degree conversion when in radians."""
	base_f0 = fiber_orientation.from_spherical_angles(polar_angle=math.pi / 2, azimuth_angle=0.0, in_degrees=False)

	f0_expr = fiber_orientation.from_dispersed_direction(
		mean_direction=base_f0, mesh=unit_cube_mesh, max_angle=math.pi / 6, in_degrees=False, seed=42
	)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	norm = np.linalg.norm(val)
	assert norm == pytest.approx(1.0, abs=1e-8)


# =============================================================================
# Mathematical Math Targets for Pytest
# =============================================================================
# Initial f0: [0.6, 0.8, 0.0]
# Target Dir: [1.0, 0.0, 0.0]
# alpha     : 0.5
# Updated   : [0.6, 0.8, 0.0] + 0.5 * ([1, 0, 0] - [0.6, 0.8, 0]) = [0.8, 0.4, 0.0]
EXPECTED_X = 0.89442719  # 0.8 / sqrt(0.8^2 + 0.4^2)
EXPECTED_Y = 0.44721359  # 0.4 / sqrt(0.8^2 + 0.4^2)


@pytest.fixture
def mock_f0_function() -> dolfin.Function:
	"""Provides a mocked dolfin.Function for f0 with two structural elements.

	Element 0: Active, ready to remodel.
	Element 1: Inactive, should trigger the stability skip logic.
	"""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()

	# 2 Elements, both initially starting at [0.6, 0.8, 0]
	vec_mock.get_local.return_value = np.array(
		[
			0.6,
			0.8,
			0.0,  # Element 0
			0.6,
			0.8,
			0.0,  # Element 1
		]
	)
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()
	return func


@pytest.fixture
def mock_kinematics_strain() -> MagicMock:
	"""Provides mocked kinematics with a deformation tensor C."""
	kinematics = MagicMock()
	kinematics.C = MagicMock()
	return kinematics


def apply_mocked_tensor_projection(mock_project: MagicMock, tensor_values: list[float]) -> None:
	"""Helper to mock dolfin.project returning specific mathematical tensors."""
	proj_func = MagicMock()
	proj_func.vector().get_local.return_value = np.array(tensor_values)
	mock_project.return_value = proj_func


def _diag_tensors(*diagonals: Sequence[float]) -> list[float]:
	"""Builds a flat, row-major list of stacked 3x3 diagonal tensors, one per element.

	Building the flat array from `np.diag` (instead of a hand-typed list of 9*N
	numbers) keeps each tensor's mathematical structure directly visible at the
	call site, so it stays in sync with any explanatory "diag(...)" comment.

	Args:
	    *diagonals: One length-3 sequence of diagonal entries per element.

	Returns:
	    list[float]: The flattened per-element tensors, as consumed by
	        `apply_mocked_tensor_projection` (matches the `.reshape(-1, 3, 3)`
	        performed on the mocked projection inside the remodeling functions).
	"""
	return np.concatenate([np.diag(diagonal).flatten() for diagonal in diagonals]).tolist()


# =============================================================================
# Tests: Strain Remodeling
# =============================================================================


def test_remodel_fibers_strain_type_error() -> None:
	"""Tests that the strain remodeling rejects invalid f0 inputs to protect state."""
	with pytest.raises(TypeError, match="must be a dolfin.Function"):
		fiber_orientation.remodel_fibers_strain("invalid_expression", MagicMock(), dt=0.1)  # type: ignore


@patch("dolfin.project")
def test_remodel_fibers_strain_vectorized(
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
	mock_kinematics_strain: MagicMock,
) -> None:
	r"""Tests the vectorized NumPy implementation of strain remodeling.

	Two elements are used to exercise both branches of the `trigger_threshold`
	stability guard in a single test:

	- Element 0: `C = diag(4, 1, 1)`, anisotropic. The eigenvalue gap
	  (4 - 1 = 3) is well above `trigger_threshold`, so this element should
	  remodel toward the dominant eigenvector `[1, 0, 0]`. The maximum
	  eigenvalue (4) is a perfect square, so the stretch
	  :math:`\lambda = \sqrt{4} = 2.0` gives a round
	  :math:`\tau_{eff} = \tau / \lambda = 0.5` and
	  :math:`\alpha = dt / \tau_{eff} = 0.5` -- exact, hand-computable values
	  that produce the `EXPECTED_X` / `EXPECTED_Y` constants defined above.
	- Element 1: `C = diag(1, 1, 1)`, isotropic (zero eigenvalue gap). With no
	  distinct principal stretch direction, `eigh`'s eigenvectors are
	  numerically arbitrary for a repeated eigenvalue, so the guard must skip
	  this element instead of remodeling toward an ill-defined direction.
	"""
	tensor_data = _diag_tensors([4.0, 1.0, 1.0], [1.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)

	# Passing dummy space_tensor to bypass instantiation
	dummy_space = MagicMock()
	fiber_orientation.remodel_fibers_strain(
		mock_f0_function, mock_kinematics_strain, dt=0.25, tau=1.0, space_tensor=dummy_space
	)

	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	updated_f0 = updated_arrays[0]

	assert updated_f0[0] == pytest.approx(EXPECTED_X)
	assert updated_f0[1] == pytest.approx(EXPECTED_Y)
	assert updated_f0[3] == pytest.approx(0.6)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_strain_none_space(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
	mock_kinematics_strain: MagicMock,
) -> None:
	"""Tests the vectorized strain remodeling when no TensorFunctionSpace is pre-allocated."""
	# Same two-element rationale as test_remodel_fibers_strain_vectorized.
	tensor_data = _diag_tensors([4.0, 1.0, 1.0], [1.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)

	# Calling without space_tensor keyword triggers the internal instantiation
	fiber_orientation.remodel_fibers_strain(mock_f0_function, mock_kinematics_strain, dt=0.25, tau=1.0)

	mock_tfs.assert_called_once()
	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	assert updated_arrays[0][0] == pytest.approx(EXPECTED_X)


# =============================================================================
# Tests: Stress Remodeling
# =============================================================================


def test_remodel_fibers_stress_type_error() -> None:
	"""Tests that stress remodeling guards state inputs."""
	with pytest.raises(TypeError, match="must be a dolfin.Function"):
		fiber_orientation.remodel_fibers_stress("invalid_expression", MagicMock(), dt=0.1)  # type: ignore


@patch("dolfin.project")
def test_remodel_fibers_stress_vectorized(
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
) -> None:
	r"""Tests the vectorized NumPy implementation of stress remodeling.

	Same two-element rationale as `test_remodel_fibers_strain_vectorized`,
	adapted to the stress-driven law (no stretch scaling of :math:`\tau`):

	- Element 0: driving tensor = `diag(9, 1, 1)`, anisotropic. The eigenvalue
	  gap (9 - 1 = 8) is well above `trigger_threshold`, so this element should
	  remodel toward `[1, 0, 0]`. Unlike the strain law, the update here does
	  not scale :math:`\tau` by the eigenvalue, so the value 9 (as opposed to
	  4 in the strain test) only needs to be comfortably larger than 1 to keep
	  the dominant eigenvector unambiguous; it is chosen distinct from the
	  strain test's `diag(4, 1, 1)` purely to avoid confusing the two tensors
	  when reading the two test suites side by side.
	- Element 1: driving tensor = `diag(1, 1, 1)`, isotropic (zero eigenvalue
	  gap) -> must be skipped, for the same reason as in the strain test.
	"""
	tensor_data = _diag_tensors([9.0, 1.0, 1.0], [1.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()
	dummy_space = MagicMock()

	fiber_orientation.remodel_fibers_stress(
		mock_f0_function, dummy_driving_tensor, dt=0.5, tau=1.0, space_tensor=dummy_space
	)

	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	updated_f0 = updated_arrays[0]

	assert updated_f0[0] == pytest.approx(EXPECTED_X)
	assert updated_f0[1] == pytest.approx(EXPECTED_Y)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_stress_none_space(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
) -> None:
	"""Tests the vectorized stress remodeling when no TensorFunctionSpace is pre-allocated."""
	# Same two-element rationale as test_remodel_fibers_stress_vectorized.
	tensor_data = _diag_tensors([9.0, 1.0, 1.0], [1.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()

	# Calling without space_tensor keyword triggers the internal instantiation
	fiber_orientation.remodel_fibers_stress(mock_f0_function, dummy_driving_tensor, dt=0.5, tau=1.0)

	mock_tfs.assert_called_once()
	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	assert updated_arrays[0][0] == pytest.approx(EXPECTED_X)


# =============================================================================
# Tests: Vectorized Stability Guards (flip / degenerate norm)
# =============================================================================
# The per-element reference (loop) implementations were removed: they were
# never called by RemodelTriggerStrain / RemodelTriggerStress in production,
# and coverage/correctness for the vectorized functions below doesn't depend
# on them. These tests exercise the flip and norm_eps guards directly against
# the vectorized functions that are actually used.


@patch("dolfin.project")
def test_remodel_fibers_strain_vectorized_flip(
	mock_project: MagicMock,
	mock_kinematics_strain: MagicMock,
) -> None:
	"""Tests the 180-degree flip prevention logic in the vectorized strain update.

	`f0 = [-0.6, 0.8, 0.0]` starts in the opposite half-space from the dominant
	eigenvector `[1, 0, 0]` of `C = diag(4, 1, 1)` (`dot < 0`), so the
	vectorized flip mask must negate the target before blending, producing an
	update toward `[-1, 0, 0]` instead of `[1, 0, 0]`.
	"""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	vec_mock.get_local.return_value = np.array([-0.6, 0.8, 0.0])
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()

	tensor_data = _diag_tensors([4.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)

	dummy_space = MagicMock()
	fiber_orientation.remodel_fibers_strain(func, mock_kinematics_strain, dt=0.25, tau=1.0, space_tensor=dummy_space)

	updated_arrays, _ = func.vector().set_local.call_args
	assert updated_arrays[0][0] == pytest.approx(-EXPECTED_X)
	assert updated_arrays[0][1] == pytest.approx(EXPECTED_Y)


@patch("dolfin.project")
def test_remodel_fibers_strain_vectorized_norm_eps_skip(
	mock_project: MagicMock,
	mock_kinematics_strain: MagicMock,
) -> None:
	"""Tests the norm_eps stability guard when `f0` starts out already degenerate.

	This is a defensive/regression test for the guard added in response to a
	review comment about dividing by a clamped epsilon (`f_new / max(norm,
	1e-12)`) potentially amplifying numerical noise: it does not represent a
	state the normal simulation pipeline can reach on its own (see the
	discussion on the associated MR comment for the derivation showing that a
	properly unit-normalized `f0` combined with the flip guard can never
	collapse to near-zero norm by itself). `dt=0.0` keeps `f_new` exactly
	equal to the degenerate `f0 = [0, 0, 0]`, and the guard must exclude this
	element from the update instead of dividing by a near-zero norm.
	"""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	vec_mock.get_local.return_value = np.array([0.0, 0.0, 0.0])
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()

	# Anisotropic tensor (C = diag(4, 1, 1)) so the element is not excluded by
	# the trigger_threshold mask instead.
	tensor_data = _diag_tensors([4.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)

	dummy_space = MagicMock()
	fiber_orientation.remodel_fibers_strain(func, mock_kinematics_strain, dt=0.0, tau=1.0, space_tensor=dummy_space)

	updated_arrays, _ = func.vector().set_local.call_args
	np.testing.assert_array_equal(updated_arrays[0], np.array([0.0, 0.0, 0.0]))


@patch("dolfin.project")
def test_remodel_fibers_stress_vectorized_flip(mock_project: MagicMock) -> None:
	"""Tests the 180-degree flip prevention logic in the vectorized stress update."""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	vec_mock.get_local.return_value = np.array([-0.6, 0.8, 0.0])
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()

	tensor_data = _diag_tensors([9.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()
	dummy_space = MagicMock()

	fiber_orientation.remodel_fibers_stress(func, dummy_driving_tensor, dt=0.5, tau=1.0, space_tensor=dummy_space)

	updated_arrays, _ = func.vector().set_local.call_args
	assert updated_arrays[0][0] == pytest.approx(-EXPECTED_X)
	assert updated_arrays[0][1] == pytest.approx(EXPECTED_Y)


@patch("dolfin.project")
def test_remodel_fibers_stress_vectorized_norm_eps_skip(mock_project: MagicMock) -> None:
	"""Tests the norm_eps stability guard when `f0` starts out already degenerate.

	Mirrors `test_remodel_fibers_strain_vectorized_norm_eps_skip` (see its
	docstring for the derivation of why this doesn't occur organically).
	"""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	vec_mock.get_local.return_value = np.array([0.0, 0.0, 0.0])
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()

	tensor_data = _diag_tensors([9.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()
	dummy_space = MagicMock()

	fiber_orientation.remodel_fibers_stress(func, dummy_driving_tensor, dt=0.0, tau=1.0, space_tensor=dummy_space)

	updated_arrays, _ = func.vector().set_local.call_args
	np.testing.assert_array_equal(updated_arrays[0], np.array([0.0, 0.0, 0.0]))


# =============================================================================
# Tests: Class Triggers
# =============================================================================


@patch("fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain")
def test_trigger_strain_execution(mock_remodel_strain: MagicMock) -> None:
	"""Verifies that the strain trigger properly computes effective dt based on activation."""
	mock_active_mat = MagicMock()
	mock_active_mat.current_activation = 0.5  # Actively contracting
	mock_active_mat.current_dt = 0.1

	trigger = fiber_orientation.RemodelTriggerStrain(
		f0_target="target_f0",  # type: ignore
		kinematics="target_kinematics",
		tau=1.5,
		active_material=mock_active_mat,
		remodel_threshold=0.2,  # 0.5 > 0.2, will trigger
		initial_dt=0.1,
	)

	result_dt = trigger(0.0)

	assert result_dt == 0.1
	mock_remodel_strain.assert_called_once_with(
		f0_function="target_f0",
		kinematics="target_kinematics",
		dt=0.05,  # 0.1 * 0.5
		tau=1.5,
	)


@patch("fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain")
def test_trigger_strain_suppression(mock_remodel_strain: MagicMock) -> None:
	"""Verifies that the strain trigger skips remodeling if activation is below the threshold."""
	mock_active_mat = MagicMock()
	mock_active_mat.current_activation = 0.1  # Relaxed state
	mock_active_mat.current_dt = 0.1

	trigger = fiber_orientation.RemodelTriggerStrain(
		f0_target="target_f0",  # type: ignore
		kinematics="target_kinematics",
		tau=1.5,
		active_material=mock_active_mat,
		remodel_threshold=0.2,  # 0.1 < 0.2, will NOT trigger
		initial_dt=0.1,
	)

	result_dt = trigger(0.0)

	assert result_dt == 0.1
	mock_remodel_strain.assert_not_called()


@patch("fenicsoft.materials.orientation_factory_methods.remodel_fibers_stress")
def test_trigger_stress_execution(mock_remodel_stress: MagicMock) -> None:
	"""Verifies that the stress trigger properly computes effective dt based on activation."""
	mock_active_mat = MagicMock()
	mock_active_mat.current_activation = 0.5  # Actively contracting
	mock_active_mat.current_dt = 0.1

	trigger = fiber_orientation.RemodelTriggerStress(
		f0_target="target_f0",  # type: ignore
		driving_tensor="target_tensor",  # type: ignore
		tau=1.5,
		active_material=mock_active_mat,
		remodel_threshold=0.2,  # 0.5 > 0.2, will trigger
		initial_dt=0.1,
	)

	result_dt = trigger(0.0)

	assert result_dt == 0.1
	mock_remodel_stress.assert_called_once_with(
		f0_function="target_f0",
		driving_tensor="target_tensor",
		dt=0.05,  # 0.1 * 0.5
		tau=1.5,
	)


@patch("fenicsoft.materials.orientation_factory_methods.remodel_fibers_stress")
def test_trigger_stress_suppression(mock_remodel_stress: MagicMock) -> None:
	"""Verifies that the trigger skips remodeling if activation is below the threshold."""
	mock_active_mat = MagicMock()
	mock_active_mat.current_activation = 0.1  # Relaxed state
	mock_active_mat.current_dt = 0.1

	trigger = fiber_orientation.RemodelTriggerStress(
		f0_target="target_f0",  # type: ignore
		driving_tensor="target_tensor",  # type: ignore
		tau=1.5,
		active_material=mock_active_mat,
		remodel_threshold=0.2,  # 0.1 < 0.2, will NOT trigger
		initial_dt=0.1,
	)

	result_dt = trigger(0.0)

	assert result_dt == 0.1


# =============================================================================
# Fixtures & helpers: Fiber Reorientation Angle
# =============================================================================


@pytest.fixture
def scalar_function_space(unit_cube_mesh: dolfin.Mesh) -> dolfin.FunctionSpace:
	"""Provides a scalar CG1 FunctionSpace for projecting the reorientation angle.

	Args:
	    unit_cube_mesh: The computational domain.

	Returns:
	    dolfin.FunctionSpace: A continuous Galerkin scalar function space.
	"""
	return dolfin.FunctionSpace(unit_cube_mesh, "CG", 1)


def evaluate_scalar_ufl_at_center(expr: UflExpr, space: dolfin.FunctionSpace) -> float:
	"""Helper to evaluate a scalar UFL expression at the center of the domain.

	Args:
	    expr: The UFL expression to evaluate.
	    space: The function space to project onto.

	Returns:
	    float: The scalar value evaluated at (0.5, 0.5, 0.5).
	"""
	projected_field = dolfin.project(expr, space)

	val = np.zeros(1)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	return float(val[0])


# =============================================================================
# Tests: Fiber Reorientation Angle
# =============================================================================


def test_reorientation_angle_zero_for_identical_directions(scalar_function_space: dolfin.FunctionSpace) -> None:
	"""Verifies theta = 0 when the current and reference fibers are perfectly aligned."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(0.0, 0.0, 1.0),
		f_reference=(0.0, 0.0, 1.0),
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(0.0, abs=1e-8)


def test_reorientation_angle_zero_for_opposite_directions(scalar_function_space: dolfin.FunctionSpace) -> None:
	"""Verifies theta = 0 when fibers are anti-parallel (no polarity: same physical orientation)."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(0.0, 0.0, -1.0),
		f_reference=(0.0, 0.0, 1.0),
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(0.0, abs=1e-8)


def test_reorientation_angle_right_angle(scalar_function_space: dolfin.FunctionSpace) -> None:
	"""Verifies theta = pi/2 for orthogonal fiber directions."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(1.0, 0.0, 0.0),
		f_reference=(0.0, 1.0, 0.0),
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(math.pi / 2.0, abs=1e-8)


def test_reorientation_angle_forty_five_degrees_in_degrees(scalar_function_space: dolfin.FunctionSpace) -> None:
	"""Verifies the in_degrees conversion for a 45 degree reorientation."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(1.0, 1.0, 0.0),
		f_reference=(1.0, 0.0, 0.0),
		in_degrees=True,
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(45.0, abs=1e-6)


def test_reorientation_angle_unsigned_is_symmetric(scalar_function_space: dolfin.FunctionSpace) -> None:
	"""Verifies the unsigned angle does not depend on the order/sense of a small rotation."""
	theta_plus = fiber_orientation.fiber_reorientation_angle(
		f_current=(math.cos(math.radians(20.0)), math.sin(math.radians(20.0)), 0.0),
		f_reference=(1.0, 0.0, 0.0),
	)
	theta_minus = fiber_orientation.fiber_reorientation_angle(
		f_current=(math.cos(math.radians(-20.0)), math.sin(math.radians(-20.0)), 0.0),
		f_reference=(1.0, 0.0, 0.0),
	)

	value_plus = evaluate_scalar_ufl_at_center(theta_plus, scalar_function_space)
	value_minus = evaluate_scalar_ufl_at_center(theta_minus, scalar_function_space)

	assert value_plus == pytest.approx(value_minus, abs=1e-8)
	assert value_plus == pytest.approx(math.radians(20.0), abs=1e-8)


def test_reorientation_angle_signed_opposite_senses(scalar_function_space: dolfin.FunctionSpace) -> None:
	"""Verifies the signed variant distinguishes opposite rotation senses in-plane.

	Rotating the reference (1, 0, 0) by +20 degrees and -20 degrees within the
	x-y plane should give signed angles of opposite sign when the in-plane
	normal is the z axis, mimicking the traction/compression sides of a bent
	specimen rotating in opposite senses.
	"""
	theta_plus = fiber_orientation.fiber_reorientation_angle(
		f_current=(math.cos(math.radians(20.0)), math.sin(math.radians(20.0)), 0.0),
		f_reference=(1.0, 0.0, 0.0),
		signed=True,
		in_plane_normal=(0.0, 0.0, 1.0),
	)
	theta_minus = fiber_orientation.fiber_reorientation_angle(
		f_current=(math.cos(math.radians(-20.0)), math.sin(math.radians(-20.0)), 0.0),
		f_reference=(1.0, 0.0, 0.0),
		signed=True,
		in_plane_normal=(0.0, 0.0, 1.0),
	)

	value_plus = evaluate_scalar_ufl_at_center(theta_plus, scalar_function_space)
	value_minus = evaluate_scalar_ufl_at_center(theta_minus, scalar_function_space)

	assert value_plus == pytest.approx(-value_minus, abs=1e-8)
	assert value_plus == pytest.approx(math.radians(20.0), abs=1e-8)


def test_reorientation_angle_clamps_projection_overshoot(scalar_function_space: dolfin.FunctionSpace) -> None:
	"""Verifies acos is protected against a dot product slightly outside [-1, 1] from projection error."""
	# A raw (non-normalized) vector fed through from_vector still yields an
	# exactly-aligned unit vector, so the dot product should be safely 1.0;
	# this exercises the conditional clamp path without relying on numerical noise.
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(2.0, 0.0, 0.0),
		f_reference=(5.0, 0.0, 0.0),
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(0.0, abs=1e-8)
