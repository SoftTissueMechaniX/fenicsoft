"""Unit tests for the Fiber Orientation Vector helper class.

This module validates the construction, trigonometric conversions, and
strict mathematical normalization of 3D fiber orientation fields used
in anisotropic active stress models.
"""

import math

import dolfin
import pytest
from ufl_legacy import replace as ufl_replace
from ufl_legacy.core.expr import Expr as UflExpr

from rosaly_hydrogels.materials.orientation_constructors import FiberOrientationVector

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
	val = projected_field(0.5, 0.5, 0.5)  # type: ignore
	return float(val[0]), float(val[1]), float(val[2])


# =============================================================================
# Tests: Initialization and Normalization
# =============================================================================


def test_raw_vector_normalization(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies that a non-unit raw vector is strictly normalized.

	Given a raw input vector:

	.. math::
	    \mathbf{v}_{raw} = [3.0, 4.0, 0.0]^T

	The expected normalized vector must be divided by its norm :math:`||\mathbf{v}|| = 5.0`:

	.. math::
	    \mathbf{f}_0 = \frac{\mathbf{v}_{raw}}{||\mathbf{v}_{raw}||} = [0.6, 0.8, 0.0]^T
	"""
	f0 = FiberOrientationVector((3.0, 4.0, 0.0))

	vx, vy, vz = evaluate_ufl_at_center(f0.expr, vector_function_space)

	assert vx == pytest.approx(0.6, abs=1e-8)
	assert vy == pytest.approx(0.8, abs=1e-8)
	assert vz == pytest.approx(0.0, abs=1e-8)


# =============================================================================
# Tests: Spherical Coordinates
# =============================================================================


def test_from_spherical_angles_degrees(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies fiber generation from spherical angles in degrees.

	Given polar angle :math:`\theta = 90^\circ` and azimuthal angle :math:`\phi = 45^\circ`.

	The expected vector is:

	.. math::
	    f_{0_x} &= \sin(90^\circ) \cos(45^\circ) = \frac{\sqrt{2}}{2} \\
        f_{0_y} &= \sin(90^\circ) \sin(45^\circ) = \frac{\sqrt{2}}{2} \\
        f_{0_z} &= \cos(90^\circ) = 0.0
	"""
	f0 = FiberOrientationVector.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0, in_degrees=True)

	vx, vy, vz = evaluate_ufl_at_center(f0.expr, vector_function_space)

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(expected_val, abs=1e-8)
	assert vz == pytest.approx(0.0, abs=1e-8)


def test_from_spherical_angles_radians(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies fiber generation from spherical angles in radians.

	Given polar angle :math:`\theta = \frac{\pi}{4}` and azimuthal angle :math:`\phi = 0.0`.

	The expected vector is:

	.. math::
	    f_{0_x} &= \sin(\pi/4) \cos(0) = \frac{\sqrt{2}}{2} \\
        f_{0_y} &= \sin(\pi/4) \sin(0) = 0.0 \\
        f_{0_z} &= \cos(\pi/4) = \frac{\sqrt{2}}{2}
	"""
	f0 = FiberOrientationVector.from_spherical_angles(polar_angle=math.pi / 4.0, azimuth_angle=0.0, in_degrees=False)

	vx, vy, vz = evaluate_ufl_at_center(f0.expr, vector_function_space)

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(0.0, abs=1e-8)
	assert vz == pytest.approx(expected_val, abs=1e-8)


# =============================================================================
# Tests: Direction Angles
# =============================================================================


def test_from_direction_angles_perfect_unit(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies fiber generation from direction angles that form a perfect unit vector.

	Given angles :math:`\alpha = 60^\circ, \beta = 60^\circ, \gamma = 45^\circ`.
	This forms a mathematically perfect unit vector because:

	.. math::
	    \cos^2(60^\circ) + \cos^2(60^\circ) + \cos^2(45^\circ) = 0.25 + 0.25 + 0.5 = 1.0

	The expected vector is:

	.. math::
	    f_{0_x} &= \cos(60^\circ) = 0.5 \\
        f_{0_y} &= \cos(60^\circ) = 0.5 \\
        f_{0_z} &= \cos(45^\circ) = \frac{\sqrt{2}}{2}
	"""
	f0 = FiberOrientationVector.from_direction_angles(alpha=60.0, beta=60.0, gamma=45.0, in_degrees=True)

	vx, vy, vz = evaluate_ufl_at_center(f0.expr, vector_function_space)

	assert vx == pytest.approx(0.5, abs=1e-8)
	assert vy == pytest.approx(0.5, abs=1e-8)
	assert vz == pytest.approx(math.sqrt(2.0) / 2.0, abs=1e-8)


def test_from_direction_angles_radians(vector_function_space: dolfin.FunctionSpace) -> None:
	r"""Verifies fiber generation from direction angles in radians.

	Given angles :math:`\alpha = \pi/3, \beta = \pi/3, \gamma = \pi/4`.
	This forms a mathematically perfect unit vector because:

	.. math::
	    \cos^2(\pi/3) + \cos^2(\pi/3) + \cos^2(\pi/4) = 0.25 + 0.25 + 0.5 = 1.0

	The expected vector is:

	.. math::
	    f_{0_x} &= \cos(\pi/3) = 0.5 \\
        f_{0_y} &= \cos(\pi/3) = 0.5 \\
        f_{0_z} &= \cos(\pi/4) = \frac{\sqrt{2}}{2}
	"""
	f0 = FiberOrientationVector.from_direction_angles(
		alpha=math.pi / 3.0, beta=math.pi / 3.0, gamma=math.pi / 4.0, in_degrees=False
	)

	vx, vy, vz = evaluate_ufl_at_center(f0.expr, vector_function_space)

	assert vx == pytest.approx(0.5, abs=1e-8)
	assert vy == pytest.approx(0.5, abs=1e-8)
	assert vz == pytest.approx(math.sqrt(2.0) / 2.0, abs=1e-8)


# =============================================================================
# Tests: Spatially Varying Field
# =============================================================================


def test_spatially_varying_fiber_angles(
	unit_cube_mesh: dolfin.Mesh, vector_function_space: dolfin.FunctionSpace
) -> None:
	r"""Verifies that UFL spatial coordinates act as dynamic angles.

	Given a polar angle dependent on the spatial X coordinate:

	.. math::
	    \theta(x) = x \times 90^\circ

	When evaluated at the center of the domain :math:`(x=0.5, y=0.5, z=0.5)`,
	the angle becomes :math:`45^\circ`. Combined with an azimuthal angle of 0:

	.. math::
	    f_{0_x} &= \sin(45^\circ) \cos(0^\circ) = \frac{\sqrt{2}}{2} \\
        f_{0_y} &= \sin(45^\circ) \sin(0^\circ) = 0.0 \\
        f_{0_z} &= \cos(45^\circ) = \frac{\sqrt{2}}{2}
	"""
	coord = dolfin.SpatialCoordinate(unit_cube_mesh)

	# Dynamic polar angle based on spatial position
	f0 = FiberOrientationVector.from_spherical_angles(
		polar_angle=coord[0] * 90.0,  # type: ignore
		azimuth_angle=0.0,
		in_degrees=True,
	)

	# bypass L2-projection interpolation error
	eval_point = dolfin.Constant((0.5, 0.5, 0.5))
	f0_exact = ufl_replace(f0.expr, {coord: eval_point})  # type:ignore

	vx, vy, vz = evaluate_ufl_at_center(f0_exact, vector_function_space)  # type:ignore

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(0.0, abs=1e-8)
	assert vz == pytest.approx(expected_val, abs=1e-8)


def test_spatially_varying_fiber_angles_radians(
	unit_cube_mesh: dolfin.Mesh, vector_function_space: dolfin.FunctionSpace
) -> None:
	r"""Verifies that UFL spatial coordinates act as dynamic angles.

	Given a polar angle dependent on the spatial X coordinate:

	.. math::
	    \theta(x) = x \times 90^\circ

	When evaluated at the center of the domain :math:`(x=0.5, y=0.5, z=0.5)`,
	the angle becomes :math:`45^\circ`. Combined with an azimuthal angle of 0:

	.. math::
	    f_{0_x} &= \sin(45^\circ) \cos(0^\circ) = \frac{\sqrt{2}}{2} \\
        f_{0_y} &= \sin(45^\circ) \sin(0^\circ) = 0.0 \\
        f_{0_z} &= \cos(45^\circ) = \frac{\sqrt{2}}{2}
	"""
	coord = dolfin.SpatialCoordinate(unit_cube_mesh)

	# Dynamic polar angle based on spatial position
	f0 = FiberOrientationVector.from_spherical_angles(
		polar_angle=coord[0] * math.pi / 2,  # type: ignore
		azimuth_angle=0.0,
		in_degrees=False,
	)

	# bypass L2-projection interpolation error
	eval_point = dolfin.Constant((0.5, 0.5, 0.5))
	f0_exact = ufl_replace(f0.expr, {coord: eval_point})  # type:ignore

	vx, vy, vz = evaluate_ufl_at_center(f0_exact, vector_function_space)  # type:ignore

	expected_val = math.sqrt(2.0) / 2.0

	assert vx == pytest.approx(expected_val, abs=1e-8)
	assert vy == pytest.approx(0.0, abs=1e-8)
	assert vz == pytest.approx(expected_val, abs=1e-8)
