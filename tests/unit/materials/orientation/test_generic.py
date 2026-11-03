r"""Unit tests for :mod:`fenicsoft.materials.orientation.generic`: f0 factories, normalization, remodeling, angle.

Requires ``dolfin``.
"""

import math
from typing import Sequence
from unittest.mock import MagicMock, patch

import dolfin
import numpy as np
import pytest
from ufl_legacy import replace as ufl_replace
from ufl_legacy.core.expr import Expr as UflExpr

from fenicsoft.materials.orientation import generic as fiber_orientation
from fenicsoft.materials.orientation import spherical

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def unit_cube_mesh() -> dolfin.Mesh:
	r"""``UnitCubeMesh(1, 1, 1)``."""
	return dolfin.UnitCubeMesh(1, 1, 1)


@pytest.fixture
def vector_function_space(unit_cube_mesh: dolfin.Mesh) -> dolfin.FunctionSpace:
	r"""CG1 vector space on the unit cube."""
	return dolfin.VectorFunctionSpace(unit_cube_mesh, "CG", 1)


def evaluate_ufl_at_center(expr: UflExpr, space: dolfin.FunctionSpace) -> tuple[float, float, float]:
	r"""Project a vector UFL expression on ``space`` and evaluate it at (0.5, 0.5, 0.5).

	Args:
	    expr: Vector UFL expression.
	    space: Target vector function space.

	Returns:
	    (x, y, z) components.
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
	r"""from_vector((3, 4, 0)) gives (0.6, 0.8, 0)."""
	f0_expr = fiber_orientation.from_vector((3.0, 4.0, 0.0))

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	assert vx == pytest.approx(0.6, abs=1e-8)
	assert vy == pytest.approx(0.8, abs=1e-8)
	assert vz == pytest.approx(0.0, abs=1e-8)


def test_raw_vector_from_ufl(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""from_vector of a dolfin.Constant (0, 3, 4) gives (0, 0.6, 0.8)."""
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
	r"""Polar 90 deg, azimuth 45 deg give :math:`(\sqrt{2}/2, \sqrt{2}/2, 0)`."""
	f0_expr = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0, in_degrees=True)

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(expected_val, abs=1e-8)
	assert vz == pytest.approx(0.0, abs=1e-8)


def test_from_spherical_angles_radians(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Polar :math:`\pi/4`, azimuth 0 (radians) give :math:`(\sqrt{2}/2, 0, \sqrt{2}/2)`."""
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
	r"""Direction angles (60, 60, 45) deg give :math:`(0.5, 0.5, \sqrt{2}/2)`."""
	f0_expr = fiber_orientation.from_direction_angles(alpha=60.0, beta=60.0, gamma=45.0, in_degrees=True)

	vx, vy, vz = evaluate_ufl_at_center(f0_expr, vector_function_space)

	assert vx == pytest.approx(0.5, abs=1e-8)
	assert vy == pytest.approx(0.5, abs=1e-8)
	assert vz == pytest.approx(math.sqrt(2.0) / 2.0, abs=1e-8)


def test_from_direction_angles_radians(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Direction angles :math:`(\pi/3, \pi/3, \pi/4)` give :math:`(0.5, 0.5, \sqrt{2}/2)`."""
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
	r"""A polar angle :math:`90 x` deg evaluated at x = 0.5 gives :math:`(\sqrt{2}/2, 0, \sqrt{2}/2)`."""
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
	r"""A polar angle :math:`\pi x/2` evaluated at x = 0.5 gives :math:`(\sqrt{2}/2, 0, \sqrt{2}/2)`."""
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
	r"""from_random_field (seed 42) is unit-norm after DG0 projection."""
	f0_expr = fiber_orientation.from_random_field(mesh=unit_cube_mesh, seed=42)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	norm = np.linalg.norm(val)
	assert norm == pytest.approx(1.0, abs=1e-8)


def test_random_field_no_seed(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""from_random_field without seed is unit-norm after DG0 projection."""
	f0_expr = fiber_orientation.from_random_field(mesh=unit_cube_mesh, seed=None)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	norm = np.linalg.norm(val)
	assert norm == pytest.approx(1.0, abs=1e-8)


def test_random_planar_field_normalization_and_in_plane(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""from_random_planar_field + project_and_normalize on DG0 is unit-norm with :math:`f_z = 0`."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=42)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	normalized_field = fiber_orientation.project_and_normalize(f0_expr, dg0_space)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))

	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)
	assert val[2] == pytest.approx(0.0, abs=1e-8)


def test_random_planar_field_no_seed(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""Same as the seeded case without a seed: unit-norm, :math:`f_z = 0`."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=None)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	normalized_field = fiber_orientation.project_and_normalize(f0_expr, dg0_space)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))

	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)
	assert val[2] == pytest.approx(0.0, abs=1e-8)


def test_random_planar_field_alternate_normal_axis(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""``normal_axis=0`` gives a unit field with :math:`f_x = 0`."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, normal_axis=0, seed=7)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	normalized_field = fiber_orientation.project_and_normalize(f0_expr, dg0_space)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))

	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)
	assert val[0] == pytest.approx(0.0, abs=1e-8)


def test_random_planar_field_dg0_family(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""A DG0 theta field (``family="DG", degree=0``) is unit-norm with :math:`f_z = 0`."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, family="DG", degree=0, seed=3)

	dg0_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0)
	projected_field = dolfin.project(f0_expr, dg0_space)

	val = np.zeros(3)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8)
	assert val[2] == pytest.approx(0.0, abs=1e-8)


def test_random_planar_field_invalid_normal_axis(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""``normal_axis=3`` raises ValueError."""
	with pytest.raises(ValueError, match="normal_axis must be 0, 1, or 2"):
		fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, normal_axis=3, seed=1)


def test_project_and_normalize_exact_on_dg0(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""On DG0 the plain projection has norm < 1 while project_and_normalize gives norm 1."""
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
	r"""project_and_normalize is unit-norm at a mesh vertex for DG0 and CG1."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=42)

	for family, degree in [("DG", 0), ("CG", 1)]:
		space = dolfin.VectorFunctionSpace(unit_cube_mesh, family, degree)
		normalized_field = fiber_orientation.project_and_normalize(f0_expr, space)

		val = np.zeros(3)
		normalized_field.eval(val, np.array([0.0, 0.0, 0.0]))  # a genuine mesh vertex

		assert np.linalg.norm(val) == pytest.approx(1.0, abs=1e-8), f"failed for {family}{degree}"


def test_project_and_normalize_cg1_interior_point_not_guaranteed_unit(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""On CG1 the norm at an interior point is not 1 (interpolation of unit nodal vectors)."""
	f0_expr = fiber_orientation.from_random_planar_field(mesh=unit_cube_mesh, seed=42)
	cg1_space = dolfin.VectorFunctionSpace(unit_cube_mesh, "CG", 1)

	normalized_field = fiber_orientation.project_and_normalize(f0_expr, cg1_space)

	val = np.zeros(3)
	normalized_field.eval(val, np.array([0.5, 0.5, 0.5]))  # interior point, not a node

	assert abs(np.linalg.norm(val) - 1.0) > 1e-3


def test_project_and_normalize_norm_eps_skip(unit_cube_mesh: dolfin.Mesh) -> None:
	r"""A zero field stays zero (vectors with norm < ``norm_eps`` are not divided)."""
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
	r"""Extra kwargs are forwarded to ``dolfin.project``."""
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
	r"""from_dispersed_direction (max 30 deg, seed 100) is unit-norm."""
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
	r"""Dispersion around :math:`\mathbf{e}_x` (reference switched to :math:`\mathbf{e}_y`) is unit-norm."""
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
	r"""Dispersion with angles in radians is unit-norm."""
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
EXPECTED_X = 0.8 / math.sqrt(0.8**2 + 0.4**2)
EXPECTED_Y = 0.4 / math.sqrt(0.8**2 + 0.4**2)


@pytest.fixture
def mock_f0_function() -> dolfin.Function:
	r"""Mocked f0 Function with two elements, both at (0.6, 0.8, 0)."""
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
	r"""Mocked kinematics exposing ``C``."""
	kinematics = MagicMock()
	kinematics.C = MagicMock()
	return kinematics


def apply_mocked_tensor_projection(mock_project: MagicMock, tensor_values: list[float]) -> None:
	r"""Make the mocked ``dolfin.project`` return the flat per-element tensor values."""
	proj_func = MagicMock()
	proj_func.vector().get_local.return_value = np.array(tensor_values)
	mock_project.return_value = proj_func


def _diag_tensors(*diagonals: Sequence[float]) -> list[float]:
	r"""Flat row-major list of stacked 3x3 diagonal tensors, one per element.

	Args:
	    *diagonals: Diagonal entries (length 3) of each element's tensor.

	Returns:
	    Flattened values, reshaped ``(-1, 3, 3)`` by the remodeling functions.
	"""
	return np.concatenate([np.diag(diagonal).flatten() for diagonal in diagonals]).tolist()


# =============================================================================
# Tests: Strain Remodeling
# =============================================================================


def test_remodel_fibers_strain_type_error() -> None:
	r"""remodel_fibers_strain raises TypeError if f0 is not a dolfin.Function."""
	with pytest.raises(TypeError, match="must be a dolfin.Function"):
		fiber_orientation.remodel_fibers_strain("invalid_expression", MagicMock(), dt=0.1)  # type: ignore


@patch("dolfin.project")
def test_remodel_fibers_strain_vectorized(
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
	mock_kinematics_strain: MagicMock,
) -> None:
	r"""C = diag(4, 1, 1) moves f0 (0.6, 0.8, 0) to (0.894, 0.447, 0); C = I leaves f0 unchanged.

	With :math:`\lambda = 2`, :math:`\tau_{eff} = \tau/\lambda = 0.5` and :math:`\alpha = dt/\tau_{eff} = 0.5`.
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

	assert updated_f0[0] == pytest.approx(EXPECTED_X, rel=1e-12, abs=0.0)
	assert updated_f0[1] == pytest.approx(EXPECTED_Y, rel=1e-12, abs=0.0)
	assert updated_f0[3] == pytest.approx(0.6, rel=1e-12, abs=0.0)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_strain_none_space(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
	mock_kinematics_strain: MagicMock,
) -> None:
	r"""Without ``space_tensor`` a TensorFunctionSpace is created and the update is unchanged."""
	# Same two-element rationale as test_remodel_fibers_strain_vectorized.
	tensor_data = _diag_tensors([4.0, 1.0, 1.0], [1.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)

	# Calling without space_tensor keyword triggers the internal instantiation
	fiber_orientation.remodel_fibers_strain(mock_f0_function, mock_kinematics_strain, dt=0.25, tau=1.0)

	mock_tfs.assert_called_once()
	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	assert updated_arrays[0][0] == pytest.approx(EXPECTED_X, rel=1e-12, abs=0.0)


# =============================================================================
# Tests: Stress Remodeling
# =============================================================================


def test_remodel_fibers_stress_type_error() -> None:
	r"""remodel_fibers_stress raises TypeError if f0 is not a dolfin.Function."""
	with pytest.raises(TypeError, match="must be a dolfin.Function"):
		fiber_orientation.remodel_fibers_stress("invalid_expression", MagicMock(), dt=0.1)  # type: ignore


@patch("dolfin.project")
def test_remodel_fibers_stress_vectorized(
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
) -> None:
	r"""Driving tensor diag(9, 1, 1), :math:`\alpha = dt/\tau = 0.5`: f0 moves to (0.894, 0.447, 0); I is skipped."""
	tensor_data = _diag_tensors([9.0, 1.0, 1.0], [1.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()
	dummy_space = MagicMock()

	fiber_orientation.remodel_fibers_stress(
		mock_f0_function, dummy_driving_tensor, dt=0.5, tau=1.0, space_tensor=dummy_space
	)

	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	updated_f0 = updated_arrays[0]

	assert updated_f0[0] == pytest.approx(EXPECTED_X, rel=1e-12, abs=0.0)
	assert updated_f0[1] == pytest.approx(EXPECTED_Y, rel=1e-12, abs=0.0)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_stress_none_space(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
) -> None:
	r"""Without ``space_tensor`` a TensorFunctionSpace is created and the update is unchanged."""
	# Same two-element rationale as test_remodel_fibers_stress_vectorized.
	tensor_data = _diag_tensors([9.0, 1.0, 1.0], [1.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()

	# Calling without space_tensor keyword triggers the internal instantiation
	fiber_orientation.remodel_fibers_stress(mock_f0_function, dummy_driving_tensor, dt=0.5, tau=1.0)

	mock_tfs.assert_called_once()
	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	assert updated_arrays[0][0] == pytest.approx(EXPECTED_X, rel=1e-12, abs=0.0)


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
	r"""f0 = (-0.6, 0.8, 0) remodels toward :math:`-\mathbf{e}_x` (no 180 deg flip)."""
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
	assert updated_arrays[0][0] == pytest.approx(-EXPECTED_X, rel=1e-12, abs=0.0)
	assert updated_arrays[0][1] == pytest.approx(EXPECTED_Y, rel=1e-12, abs=0.0)


@patch("dolfin.project")
def test_remodel_fibers_strain_vectorized_norm_eps_skip(
	mock_project: MagicMock,
	mock_kinematics_strain: MagicMock,
) -> None:
	r"""A zero f0 with dt = 0 is left at zero (norm below ``norm_eps``, no division)."""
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
	r"""f0 = (-0.6, 0.8, 0) remodels toward :math:`-\mathbf{e}_x` (no 180 deg flip)."""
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
	assert updated_arrays[0][0] == pytest.approx(-EXPECTED_X, rel=1e-12, abs=0.0)
	assert updated_arrays[0][1] == pytest.approx(EXPECTED_Y, rel=1e-12, abs=0.0)


@patch("dolfin.project")
def test_remodel_fibers_stress_vectorized_norm_eps_skip(mock_project: MagicMock) -> None:
	r"""A zero f0 with dt = 0 is left at zero (norm below ``norm_eps``, no division)."""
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


@patch("fenicsoft.materials.orientation.generic.remodel_fibers_strain")
def test_trigger_strain_execution(mock_remodel_strain: MagicMock) -> None:
	r"""Activation 0.5 > threshold 0.2 remodels with :math:`dt_{eff} = 0.5 \times 0.1` and returns dt."""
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
		space_tensor=None,  # f0_target is not a dolfin.Function: no space built, remodel raises its TypeError
	)


@patch("fenicsoft.materials.orientation.generic.remodel_fibers_strain")
def test_trigger_strain_suppression(mock_remodel_strain: MagicMock) -> None:
	r"""Activation 0.1 < threshold 0.2 skips remodeling."""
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


@patch("fenicsoft.materials.orientation.generic.remodel_fibers_stress")
def test_trigger_stress_execution(mock_remodel_stress: MagicMock) -> None:
	r"""Activation 0.5 > threshold 0.2 remodels with :math:`dt_{eff} = 0.5 \times 0.1` and returns dt."""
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
		space_tensor=None,  # f0_target is not a dolfin.Function: no space built, remodel raises its TypeError
	)


@patch("fenicsoft.materials.orientation.generic.remodel_fibers_stress")
def test_trigger_stress_suppression(mock_remodel_stress: MagicMock) -> None:
	r"""Activation 0.1 < threshold 0.2 returns dt."""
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
	r"""CG1 scalar space on the unit cube."""
	return dolfin.FunctionSpace(unit_cube_mesh, "CG", 1)


def evaluate_scalar_ufl_at_center(expr: UflExpr, space: dolfin.FunctionSpace) -> float:
	r"""Project a scalar UFL expression on ``space`` and evaluate it at (0.5, 0.5, 0.5).

	Args:
	    expr: Scalar UFL expression.
	    space: Target scalar function space.

	Returns:
	    Value at the center.
	"""
	projected_field = dolfin.project(expr, space)

	val = np.zeros(1)
	projected_field.eval(val, np.array([0.5, 0.5, 0.5]))

	return float(val[0])


# =============================================================================
# Tests: Fiber Reorientation Angle
# =============================================================================


def test_reorientation_angle_zero_for_identical_directions(scalar_function_space: dolfin.FunctionSpace) -> None:
	r""":math:`\theta = 0` for identical directions."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(0.0, 0.0, 1.0),
		f_reference=(0.0, 0.0, 1.0),
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(0.0, abs=1e-8)


def test_reorientation_angle_zero_for_opposite_directions(scalar_function_space: dolfin.FunctionSpace) -> None:
	r""":math:`\theta = 0` for anti-parallel directions (no polarity)."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(0.0, 0.0, -1.0),
		f_reference=(0.0, 0.0, 1.0),
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(0.0, abs=1e-8)


def test_reorientation_angle_right_angle(scalar_function_space: dolfin.FunctionSpace) -> None:
	r""":math:`\theta = \pi/2` for orthogonal directions."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(1.0, 0.0, 0.0),
		f_reference=(0.0, 1.0, 0.0),
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(math.pi / 2.0, abs=1e-8)


def test_reorientation_angle_forty_five_degrees_in_degrees(scalar_function_space: dolfin.FunctionSpace) -> None:
	r"""``in_degrees=True`` gives 45 for (1, 1, 0) vs (1, 0, 0)."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(1.0, 1.0, 0.0),
		f_reference=(1.0, 0.0, 0.0),
		in_degrees=True,
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(45.0, abs=1e-6)


def test_reorientation_angle_unsigned_is_symmetric(scalar_function_space: dolfin.FunctionSpace) -> None:
	r"""Unsigned angle: rotations of +20 and -20 deg both give 20 deg."""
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
	r"""Signed angle about :math:`\mathbf{e}_z`: rotations of +20 and -20 deg give opposite signs."""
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


@pytest.mark.parametrize("angle_deg, expected_deg", [(170.0, -10.0), (-170.0, 10.0), (100.0, -80.0), (-100.0, 80.0)])
def test_reorientation_angle_signed_anti_aligned(
	scalar_function_space: dolfin.FunctionSpace, angle_deg: float, expected_deg: float
) -> None:
	r"""Signed angle with an anti-aligned current vector (:math:`c < 0`) gives the acute rotation of the fiber line.

	A fiber at 170 deg from :math:`\mathbf{e}_x` is the line at -10 deg, so the signed angle is -10 deg (not +10).
	"""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg)), 0.0),
		f_reference=(1.0, 0.0, 0.0),
		signed=True,
		in_plane_normal=(0.0, 0.0, 1.0),
		in_degrees=True,
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(expected_deg, abs=1e-6)


def test_reorientation_angle_non_unit_aligned_inputs(scalar_function_space: dolfin.FunctionSpace) -> None:
	r"""Aligned non-unit inputs (2, 0, 0), (5, 0, 0) give :math:`\theta = 0` (normalized by ``from_vector``)."""
	theta = fiber_orientation.fiber_reorientation_angle(
		f_current=(2.0, 0.0, 0.0),
		f_reference=(5.0, 0.0, 0.0),
	)

	assert evaluate_scalar_ufl_at_center(theta, scalar_function_space) == pytest.approx(0.0, abs=1e-8)


# =============================================================================
# Tests: Trigger inputs (activation source, cached tensor space)
# =============================================================================


@pytest.mark.parametrize(
	"trigger_cls", [fiber_orientation.RemodelTriggerStrain, fiber_orientation.RemodelTriggerStress]
)
def test_trigger_rejects_material_without_activation(trigger_cls: type) -> None:
	r"""A material without ``current_activation`` (e.g. isotropic active law) raises ``TypeError``."""

	class PowerOnlyMaterial:
		"""Stand-in for the isotropic active law: power only, no activation."""

		current_power = 1.0e3

	with pytest.raises(TypeError, match="current_activation"):
		trigger_cls(None, None, 1.0, PowerOnlyMaterial(), 0.2, 0.1)


@patch("fenicsoft.materials.orientation.generic.remodel_fibers_strain")
def test_trigger_strain_forwards_given_space_tensor(mock_remodel_strain: MagicMock) -> None:
	r"""A pre-allocated ``space_tensor`` is forwarded unchanged to :func:`remodel_fibers_strain`."""
	mock_active_mat = MagicMock(current_activation=0.5, current_dt=0.1)
	trigger = fiber_orientation.RemodelTriggerStrain(
		f0_target="target_f0",  # type: ignore
		kinematics="target_kinematics",
		tau=1.5,
		active_material=mock_active_mat,
		remodel_threshold=0.2,
		initial_dt=0.1,
		space_tensor="target_space",  # type: ignore
	)
	trigger(0.0)
	assert mock_remodel_strain.call_args.kwargs["space_tensor"] == "target_space"


@patch("fenicsoft.materials.orientation.generic.remodel_fibers_stress")
def test_trigger_stress_builds_space_tensor_once(mock_remodel_stress: MagicMock, unit_cube_mesh: dolfin.Mesh) -> None:
	r"""Without ``space_tensor``, one DG0 tensor space is built at the first remodeling and reused afterwards."""
	f0 = dolfin.Function(dolfin.VectorFunctionSpace(unit_cube_mesh, "DG", 0))
	mock_active_mat = MagicMock(current_activation=0.5, current_dt=0.1)
	trigger = fiber_orientation.RemodelTriggerStress(
		f0_target=f0,
		driving_tensor="target_tensor",  # type: ignore
		tau=1.5,
		active_material=mock_active_mat,
		remodel_threshold=0.2,
		initial_dt=0.1,
	)
	trigger(0.0)
	first_space = mock_remodel_stress.call_args.kwargs["space_tensor"]
	trigger(1.0)
	second_space = mock_remodel_stress.call_args.kwargs["space_tensor"]

	assert first_space is not None
	assert first_space is second_space
	assert first_space.ufl_element().family() == "Discontinuous Lagrange"
	assert first_space.ufl_element().degree() == 0


def test_spherical_conventions_are_swapped() -> None:
	r"""``from_spherical_angles(phi, theta)`` (polar first) equals ``spherical.f0_from_theta_phi(theta, phi)``."""
	mesh = dolfin.UnitIntervalMesh(1)
	real_space = dolfin.VectorFunctionSpace(mesh, "Real", 0, dim=3)
	theta, phi = 0.7, 1.1  # azimuth, polar (radians)

	f_generic = fiber_orientation.from_spherical_angles(phi, theta, in_degrees=False)
	f_spherical = spherical.f0_from_theta_phi(dolfin.Constant(theta), dolfin.Constant(phi))

	diff = dolfin.project(f_generic - f_spherical, real_space)
	assert np.allclose(diff.vector().get_local(), 0.0, rtol=0.0, atol=1e-12)


def test_random_field_size_follows_mesh_dimension() -> None:
	r"""On a 2D mesh, :func:`from_random_field` returns a 2-component unit vector."""
	mesh = dolfin.UnitSquareMesh(2, 2)
	f0_expr = fiber_orientation.from_random_field(mesh=mesh, seed=3)
	assert f0_expr.ufl_shape == (2,)
