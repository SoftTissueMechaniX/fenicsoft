r"""Unit tests for :mod:`fenicsoft.materials.orientation.display` (tilt, order parameter, current fiber)."""

import math
from typing import Any, Callable

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.materials.orientation import display
from fenicsoft.materials.orientation.generic import fiber_reorientation_angle

MESH = dolfin.UnitCubeMesh(1, 1, 1)
EZ, EX = dolfin.Constant((0.0, 0.0, 1.0)), dolfin.Constant((1.0, 0.0, 0.0))


def _unit(angle_from_xy_deg: float, sign: float = 1.0) -> Any:
	a = math.radians(angle_from_xy_deg)
	return dolfin.Constant((sign * math.cos(a), 0.0, sign * math.sin(a)))


def _angle_to_axis(direction: Any, axis: Any) -> Any:
	return fiber_reorientation_angle(direction, axis, in_degrees=True)


@pytest.mark.parametrize("tilt", [0.0, 30.0, 90.0])
def test_tilt_and_axis_angle(tilt: float, mean: Callable[..., float]) -> None:
	"""Fiber in the xz-plane at angle a from xy: tilt = a, angle to x = a."""
	f = _unit(tilt)
	assert mean(display.tilt_degrees(f, EZ), MESH) == pytest.approx(tilt, rel=0.0, abs=1e-10)
	assert mean(_angle_to_axis(f, EX), MESH) == pytest.approx(tilt, rel=0.0, abs=1e-10)


def test_head_tail_symmetry(mean: Callable[..., float]) -> None:
	"""Directions f and -f give the same tilt, angle and order."""
	f, g = _unit(30.0), _unit(30.0, sign=-1.0)
	for func in (display.tilt_degrees, _angle_to_axis, display.order_parameter):
		assert mean(func(f, EZ), MESH) == pytest.approx(mean(func(g, EZ), MESH), rel=0.0, abs=1e-12)


def test_order_parameter_bounds(mean: Callable[..., float]) -> None:
	"""S = 1 aligned, -1/2 orthogonal."""
	assert mean(display.order_parameter(EX, EX), MESH) == pytest.approx(1.0, rel=1e-12, abs=0.0)
	assert mean(display.order_parameter(EZ, EX), MESH) == pytest.approx(-0.5, rel=1e-12, abs=0.0)


def test_current_direction_follows_shear(mean: Callable[..., float]) -> None:
	"""Simple shear u = (g y, 0, 0): F e_y = (g, 1, 0)/norm."""
	u = dolfin.Function(dolfin.VectorFunctionSpace(MESH, "CG", 1))
	u.interpolate(dolfin.Expression(("0.5*x[1]", "0.0", "0.0"), degree=1))
	f = display.current_direction(Kinematics(U=u), dolfin.Constant((0.0, 1.0, 0.0)))
	norm = math.sqrt(1.25)
	assert mean(f[0], MESH) == pytest.approx(0.5 / norm, rel=1e-12, abs=0.0)
	assert mean(f[1], MESH) == pytest.approx(1.0 / norm, rel=1e-12, abs=0.0)
