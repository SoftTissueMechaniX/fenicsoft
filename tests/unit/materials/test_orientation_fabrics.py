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


def test_remodel_fibers_strain_loop_type_error() -> None:
	"""Tests that the strain loop remodeling rejects invalid f0 inputs to protect state."""
	with pytest.raises(TypeError, match="must be a dolfin.Function"):
		fiber_orientation.remodel_fibers_strain_loop("invalid_expression", MagicMock(), dt=0.1)  # type: ignore


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_strain_loop(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
	mock_kinematics_strain: MagicMock,
) -> None:
	r"""Tests explicit Euler loop updates on fibers based on principal stretch.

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

	# dt=0.25, tau=1.0, lambda=2.0 -> tau_eff=0.5 -> alpha=0.5
	fiber_orientation.remodel_fibers_strain_loop(mock_f0_function, mock_kinematics_strain, dt=0.25, tau=1.0)

	# Verify updates
	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	updated_f0 = updated_arrays[0]

	# Element 0 should have remodeled
	assert updated_f0[0] == pytest.approx(EXPECTED_X)
	assert updated_f0[1] == pytest.approx(EXPECTED_Y)

	# Element 1 should remain untouched due to trigger_threshold
	assert updated_f0[3] == pytest.approx(0.6)
	assert updated_f0[4] == pytest.approx(0.8)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_strain_loop_flip(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
	mock_kinematics_strain: MagicMock,
) -> None:
	"""Tests the 180-degree flip prevention logic in the unvectorized strain loop."""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	# Provide an initial vector that points negatively relative to the target [1, 0, 0]
	vec_mock.get_local.return_value = np.array([-0.6, 0.8, 0.0])
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()

	# C = diag(4, 1, 1) -> dominant eigenvector along x.
	tensor_data = _diag_tensors([4.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)

	fiber_orientation.remodel_fibers_strain_loop(func, mock_kinematics_strain, dt=0.25, tau=1.0)

	updated_arrays, _ = func.vector().set_local.call_args
	# It should have flipped the target to [-1, 0, 0] instead of [1, 0, 0]
	assert updated_arrays[0][0] == pytest.approx(-EXPECTED_X)
	assert updated_arrays[0][1] == pytest.approx(EXPECTED_Y)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_strain_loop_norm_eps_skip(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
	mock_kinematics_strain: MagicMock,
) -> None:
	"""Tests the norm_eps stability guard when `f0` starts out already degenerate.

	This is a defensive/regression test, not a path exercised by the normal
	simulation pipeline: given a properly unit-normalized `f0` (as produced by
	every `fiber_orientation.from_*` factory) and the 180-degree flip guard
	(which enforces `dot(v_target, f0) >= 0`), `f_new = f0 + alpha * (v_target
	- f0)` can be shown to never drop below `norm ~= 0.707` for any `alpha` in
	`[0, 1]` -- nowhere near `norm_eps`. The only way to reach the guard is if
	`f0` was already degenerate *before* this call (e.g. a corrupted/zeroed
	field from a misconfigured `orientation_vector`, or a future code path
	that feeds in an unnormalized state). We simulate that directly here with
	`f0 = [0, 0, 0]` and `dt=0.0` (so `f_new` stays exactly `f0`), to prove the
	guard added in response to the earlier "1 / 1e-12 blow-up" review comment
	actually fires and leaves the element untouched instead of amplifying the
	degenerate state.
	"""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	vec_mock.get_local.return_value = np.array([0.0, 0.0, 0.0])
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()

	# Anisotropic tensor (C = diag(4, 1, 1)) so the element is not skipped by the
	# trigger_threshold check.
	tensor_data = _diag_tensors([4.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)

	fiber_orientation.remodel_fibers_strain_loop(func, mock_kinematics_strain, dt=0.0, tau=1.0)

	updated_arrays, _ = func.vector().set_local.call_args
	# The degenerate (zero-norm) element must be left untouched, not normalized.
	np.testing.assert_array_equal(updated_arrays[0], np.array([0.0, 0.0, 0.0]))


@patch("dolfin.project")
def test_remodel_fibers_strain_vectorized(
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
	mock_kinematics_strain: MagicMock,
) -> None:
	"""Tests the vectorized NumPy implementation of strain remodeling."""
	# Same two-element rationale as test_remodel_fibers_strain_loop: element 0
	# (C = diag(4, 1, 1)) is anisotropic and should remodel, element 1
	# (C = diag(1, 1, 1)) is isotropic and should be skipped.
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
	# Same two-element rationale as test_remodel_fibers_strain_loop.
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
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_stress_loop(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
) -> None:
	r"""Tests explicit Euler loop updates on fibers based on principal stress.

	Same two-element rationale as `test_remodel_fibers_strain_loop`, adapted to
	the stress-driven law (no stretch scaling of :math:`\tau`):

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

	# dt=0.5, tau=1.0 (No stretch scaling!) -> alpha=0.5
	fiber_orientation.remodel_fibers_stress_loop(mock_f0_function, dummy_driving_tensor, dt=0.5, tau=1.0)

	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	updated_f0 = updated_arrays[0]

	assert updated_f0[0] == pytest.approx(EXPECTED_X)
	assert updated_f0[1] == pytest.approx(EXPECTED_Y)
	assert updated_f0[3] == pytest.approx(0.6)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_stress_loop_flip(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
) -> None:
	"""Tests the 180-degree flip prevention logic in the unvectorized stress loop."""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	vec_mock.get_local.return_value = np.array([-0.6, 0.8, 0.0])
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()

	# Driving tensor = diag(9, 1, 1), anisotropic.
	tensor_data = _diag_tensors([9.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()

	fiber_orientation.remodel_fibers_stress_loop(func, dummy_driving_tensor, dt=0.5, tau=1.0)

	updated_arrays, _ = func.vector().set_local.call_args
	assert updated_arrays[0][0] == pytest.approx(-EXPECTED_X)
	assert updated_arrays[0][1] == pytest.approx(EXPECTED_Y)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_stress_loop_norm_eps_skip(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
) -> None:
	"""Tests the norm_eps stability guard when `f0` starts out already degenerate.

	Mirrors `test_remodel_fibers_strain_loop_norm_eps_skip` (see its docstring
	for the derivation): a legitimate, unit-normalized `f0` combined with the
	flip guard can never produce a near-zero `f_new` on its own, so this is a
	defensive/regression test for an already-degenerate `f0` (e.g. corrupted
	state or a misconfigured, unnormalized fiber field) rather than a path hit
	by the normal simulation pipeline. `dt=0.0` keeps `f_new` exactly equal to
	the degenerate `f0 = [0, 0, 0]`, and the guard must skip it instead of
	normalizing.
	"""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	vec_mock.get_local.return_value = np.array([0.0, 0.0, 0.0])
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()

	# Anisotropic driving tensor (diag(9, 1, 1)) so the element is not skipped by
	# the trigger_threshold check.
	tensor_data = _diag_tensors([9.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()

	fiber_orientation.remodel_fibers_stress_loop(func, dummy_driving_tensor, dt=0.0, tau=1.0)

	updated_arrays, _ = func.vector().set_local.call_args
	np.testing.assert_array_equal(updated_arrays[0], np.array([0.0, 0.0, 0.0]))


@patch("dolfin.project")
def test_remodel_fibers_stress_vectorized(
	mock_project: MagicMock,
	mock_f0_function: dolfin.Function,
) -> None:
	"""Tests the vectorized NumPy implementation of stress remodeling."""
	# Same two-element rationale as test_remodel_fibers_stress_loop.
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
	# Same two-element rationale as test_remodel_fibers_stress_loop.
	tensor_data = _diag_tensors([9.0, 1.0, 1.0], [1.0, 1.0, 1.0])
	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_driving_tensor = MagicMock()

	# Calling without space_tensor keyword triggers the internal instantiation
	fiber_orientation.remodel_fibers_stress(mock_f0_function, dummy_driving_tensor, dt=0.5, tau=1.0)

	mock_tfs.assert_called_once()
	updated_arrays, _ = mock_f0_function.vector().set_local.call_args
	assert updated_arrays[0][0] == pytest.approx(EXPECTED_X)


# =============================================================================
# Tests: Loop vs. Vectorized Cross-Validation
# =============================================================================
# `remodel_fibers_strain_loop` / `remodel_fibers_stress_loop` are kept as
# readable, per-element reference implementations of the ODE update, while
# `remodel_fibers_strain` / `remodel_fibers_stress` are the vectorized NumPy
# versions actually used by `RemodelTriggerStrain` / `RemodelTriggerStress` in
# production (see set_qois_fois in the Hill-cylinder remodeling demo). The
# tests below assert both implementations are numerically equivalent on the
# same input, so the duplication remains intentional and self-documenting
# rather than silent dead code.


def _make_mock_f0_function(initial_vectors: np.ndarray) -> MagicMock:
	"""Builds a mocked `dolfin.Function` seeded with a fixed flattened fiber array.

	Args:
	    initial_vectors: Array of shape (n_elements, 3) with the starting f0
	        vector for each element.

	Returns:
	    MagicMock: A mock exposing `.vector().get_local()` / `.set_local()`
	        and `.function_space().mesh()`, matching the `dolfin.Function` API
	        surface used by the remodeling functions.
	"""
	func = MagicMock(spec=dolfin.Function)
	vec_mock = MagicMock()
	vec_mock.get_local.return_value = initial_vectors.flatten().copy()
	func.vector.return_value = vec_mock
	func.function_space.return_value.mesh.return_value = MagicMock()
	return func


def _random_symmetric_tensors(rng: np.random.Generator, eigenvalue_sets: list[np.ndarray]) -> np.ndarray:
	"""Builds symmetric 3x3 tensors with prescribed eigenvalues but random eigenvectors.

	Args:
	    rng: A seeded NumPy random generator, for reproducible rotations.
	    eigenvalue_sets: One length-3 eigenvalue array per element.

	Returns:
	    np.ndarray: Array of shape (n_elements, 3, 3) of symmetric tensors.
	"""
	tensors = []
	for eigenvalues in eigenvalue_sets:
		q_matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
		tensors.append(q_matrix @ np.diag(eigenvalues) @ q_matrix.T)
	return np.array(tensors)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_strain_loop_matches_vectorized(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
) -> None:
	"""Cross-validates the loop and vectorized strain remodeling on identical input.

	Uses six elements: one isotropic (exercises the stability skip in both
	implementations identically) and five anisotropic elements with distinct,
	randomly-oriented eigenvectors (exercising the general update and, for at
	least one element, the 180-degree flip-prevention branch).
	"""
	rng = np.random.default_rng(1234)
	n_elements = 6

	eigenvalue_sets = [np.array([1.0, 1.0, 1.0])] + [np.array([5.0, 2.0, 0.5]) for _ in range(n_elements - 1)]
	tensors = _random_symmetric_tensors(rng, eigenvalue_sets)

	# Force a flip on element 1 by aligning f0 opposite to its dominant eigenvector.
	_, eigenvectors = np.linalg.eigh(tensors[1])
	f0_initial = rng.normal(size=(n_elements, 3))
	f0_initial[1] = -eigenvectors[:, -1]
	f0_initial /= np.linalg.norm(f0_initial, axis=1, keepdims=True)

	tensor_data = tensors.flatten().tolist()
	kinematics = MagicMock()
	kinematics.C = MagicMock()

	func_loop = _make_mock_f0_function(f0_initial)
	func_vectorized = _make_mock_f0_function(f0_initial)

	apply_mocked_tensor_projection(mock_project, tensor_data)
	fiber_orientation.remodel_fibers_strain_loop(func_loop, kinematics, dt=0.37, tau=0.8)
	loop_result = func_loop.vector().set_local.call_args[0][0]

	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_space = MagicMock()
	fiber_orientation.remodel_fibers_strain(func_vectorized, kinematics, dt=0.37, tau=0.8, space_tensor=dummy_space)
	vectorized_result = func_vectorized.vector().set_local.call_args[0][0]

	np.testing.assert_allclose(loop_result, vectorized_result, atol=1e-10)
	# Sanity check: the isotropic element must indeed have been skipped by both.
	np.testing.assert_allclose(loop_result[:3], f0_initial[0], atol=1e-10)


@patch("dolfin.project")
@patch("dolfin.TensorFunctionSpace")
def test_remodel_fibers_stress_loop_matches_vectorized(
	mock_tfs: MagicMock,
	mock_project: MagicMock,
) -> None:
	"""Cross-validates the loop and vectorized stress remodeling on identical input.

	Mirrors `test_remodel_fibers_strain_loop_matches_vectorized`, but drives
	the remodeling from an arbitrary tensor (e.g. PK2 stress) instead of the
	right Cauchy-Green tensor, and without the stretch-scaled tau_eff.
	"""
	rng = np.random.default_rng(4321)
	n_elements = 6

	eigenvalue_sets = [np.array([2.0, 2.0, 2.0])] + [np.array([9.0, 3.0, 1.0]) for _ in range(n_elements - 1)]
	tensors = _random_symmetric_tensors(rng, eigenvalue_sets)

	_, eigenvectors = np.linalg.eigh(tensors[2])
	f0_initial = rng.normal(size=(n_elements, 3))
	f0_initial[2] = -eigenvectors[:, -1]
	f0_initial /= np.linalg.norm(f0_initial, axis=1, keepdims=True)

	tensor_data = tensors.flatten().tolist()
	driving_tensor = MagicMock()

	func_loop = _make_mock_f0_function(f0_initial)
	func_vectorized = _make_mock_f0_function(f0_initial)

	apply_mocked_tensor_projection(mock_project, tensor_data)
	fiber_orientation.remodel_fibers_stress_loop(func_loop, driving_tensor, dt=0.6, tau=1.2)
	loop_result = func_loop.vector().set_local.call_args[0][0]

	apply_mocked_tensor_projection(mock_project, tensor_data)
	dummy_space = MagicMock()
	fiber_orientation.remodel_fibers_stress(func_vectorized, driving_tensor, dt=0.6, tau=1.2, space_tensor=dummy_space)
	vectorized_result = func_vectorized.vector().set_local.call_args[0][0]

	np.testing.assert_allclose(loop_result, vectorized_result, atol=1e-10)
	np.testing.assert_allclose(loop_result[:3], f0_initial[0], atol=1e-10)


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
	mock_remodel_stress.assert_not_called()
