r"""Unit tests for :mod:`fenicsoft.materials.orientation.planar`. Requires ``dolfin``.

The ``dolfin``-free check of the alignment maths is in ``test_theta_alignment_maths.py``.
"""

import math

import dolfin
import numpy as np
import pytest

import fenicsoft.materials.orientation.planar as planar_mod


def test_f0_from_theta_is_unit_norm() -> None:
	r"""f0(theta) is unit-norm for any theta."""
	mesh = dolfin.UnitSquareMesh(2, 2)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	for angle in [0.0, 0.3, 1.2, 2.5, -1.0]:
		theta = dolfin.interpolate(dolfin.Constant(angle), space)
		f0_expr = planar_mod.f0_from_theta(theta)
		vec_space = dolfin.VectorFunctionSpace(mesh, "DG", 0, dim=3)
		f0_projected = dolfin.project(f0_expr, vec_space)
		components = f0_projected.vector().get_local().reshape(-1, 3)
		computed_norms = np.linalg.norm(components, axis=1)
		assert computed_norms == pytest.approx(1.0, abs=1e-10)


def test_theta_from_planar_vector_recovers_angle() -> None:
	r"""theta_from_planar_vector returns atan2(f_y, f_x) on the axes and diagonals."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)

	# Format: (vector_components, expected_theta_in_radians)
	test_cases = [
		([1.0, 0.0, 0.0], 0.0),  # +x axis
		([0.0, 1.0, 0.0], math.pi / 2.0),  # +y axis
		([-1.0, 0.0, 0.0], math.pi),  # -x axis
		([0.0, -1.0, 0.0], -math.pi / 2.0),  # -y axis
		([1.0, 1.0, 0.0], math.pi / 4.0),  # 45 degrees
		([-1.0, -1.0, 0.0], -3.0 * math.pi / 4.0),  # -135 degrees
	]

	for vec, expected_theta in test_cases:
		f0_expr = dolfin.as_vector(dolfin.Constant(vec))
		theta_expr = planar_mod.theta_from_planar_vector(f0_expr)

		# Project UFL expression to evaluate it
		theta_proj = dolfin.project(theta_expr, space)
		values = theta_proj.vector().get_local()

		assert np.allclose(values, expected_theta, rtol=0.0, atol=1e-10), (
			f"Failed for vector {vec}. Expected {expected_theta}, got {values[0]}"
		)


def test_wrapped_theta_degrees_collapses_branches() -> None:
	r"""wrapped_theta_degrees maps theta to [0, 180) deg, pi-periodically."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)

	# Format: (input_theta_radians, expected_output_degrees)
	test_cases = [
		(0.0, 0.0),  # 0 -> 0
		(math.pi / 4.0, 45.0),  # 45 deg -> 45
		(math.pi / 2.0, 90.0),  # 90 deg -> 90
		(3.0 * math.pi / 4.0, 135.0),  # 135 deg -> 135
		# Pi-periodic branches (the core feature being tested)
		(math.pi, 0.0),  # 180 deg -> 0
		(-math.pi / 4.0, 135.0),  # -45 deg -> 135
		(5.0 * math.pi / 4.0, 45.0),  # 225 deg -> 45
		(2.0 * math.pi, 0.0),  # 360 deg -> 0
		# Near-zero tolerance checks
		(1e-12, 0.0),
		(math.pi - 1e-12, 180.0),  # Just under pi -> just under 180
	]

	for angle_rad, expected_deg in test_cases:
		theta = dolfin.interpolate(dolfin.Constant(angle_rad), space)
		wrapped_expr = planar_mod.wrapped_theta_degrees(theta)

		# Project UFL expression to evaluate it
		wrapped_proj = dolfin.project(wrapped_expr, space)
		values = wrapped_proj.vector().get_local()

		diff = np.abs(values - expected_deg) % 180.0
		diff = np.minimum(diff, 180.0 - diff)

		assert np.all(diff < 1e-8), (
			f"Failed for input {angle_rad} rad. Expected {expected_deg} deg, got {values[0]} deg"
		)


def test_f0_from_theta_dim2_matches_2d_mesh() -> None:
	r"""``dim=2`` gives a 2-component unit vector, projectable on a 2D vector space."""
	mesh = dolfin.UnitSquareMesh(2, 2)
	theta = dolfin.interpolate(dolfin.Constant(0.4), dolfin.FunctionSpace(mesh, "DG", 0))
	f0_expr = planar_mod.f0_from_theta(theta, dim=2)
	assert f0_expr.ufl_shape == (2,)

	f0_projected = dolfin.project(f0_expr, dolfin.VectorFunctionSpace(mesh, "DG", 0))
	components = f0_projected.vector().get_local().reshape(-1, 2)
	assert np.allclose(components, [math.cos(0.4), math.sin(0.4)], rtol=0.0, atol=1e-10)


def test_f0_from_theta_default_is_3d() -> None:
	r"""The default ``dim=3`` keeps the 3-component vector (backward compatible)."""
	assert planar_mod.f0_from_theta(dolfin.Constant(0.0)).ufl_shape == (3,)


@pytest.mark.parametrize("dim", [1, 4])
def test_f0_from_theta_invalid_dim(dim: int) -> None:
	r"""``dim`` other than 2 or 3 raises ``ValueError``."""
	with pytest.raises(ValueError, match="dim must be 2 or 3"):
		planar_mod.f0_from_theta(dolfin.Constant(0.0), dim=dim)
