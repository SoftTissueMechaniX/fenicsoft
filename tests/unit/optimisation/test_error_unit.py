r"""Unit tests of :mod:`fenicsoft.optimisation.error`: interpolation of the reference, (scaled) RMSE."""

import math

import numpy
import pytest

from fenicsoft.optimisation.error import combined_rmse, curve_rmse, interpolate_reference, rmse


def test_interpolate_reference_linear_and_outside() -> None:
	r"""Linear between two reference points, exact on them, NaN outside the range."""
	values = interpolate_reference([0.0, 0.25, 1.0, 1.5, -0.1], [0.0, 0.5, 1.0], [0.0, 1.0, 4.0])
	numpy.testing.assert_allclose(values[:3], [0.0, 0.5, 4.0], rtol=1e-14, atol=1e-14)
	assert numpy.isnan(values[3]) and numpy.isnan(values[4])


@pytest.mark.parametrize(
	("x_ref", "y_ref"),
	[([0.0, 1.0], [0.0]), ([0.0], [0.0]), ([0.0, 0.0], [1.0, 2.0]), ([1.0, 0.0], [1.0, 2.0])],
)
def test_interpolate_reference_invalid(x_ref: list[float], y_ref: list[float]) -> None:
	r"""Size mismatch, fewer than 2 points or non-increasing abscissae raise."""
	with pytest.raises(ValueError):
		interpolate_reference([0.5], x_ref, y_ref)


def test_rmse() -> None:
	r""":math:`\sqrt{(3^2 + 4^2)/2}`; empty or mismatched inputs raise."""
	assert rmse([3.0, 0.0], [0.0, 4.0]) == pytest.approx(math.sqrt(12.5), rel=1e-14)
	with pytest.raises(ValueError):
		rmse([], [])
	with pytest.raises(ValueError):
		rmse([1.0], [1.0, 2.0])


def test_curve_rmse_interpolated_and_scaled() -> None:
	r"""Simulated :math:`y = 2x + 0.1` against :math:`y^{ref} = 2x` (2 points): :math:`\mathrm{RMSE} = 0.1`.

	The point :math:`x = 2` lies outside the reference and is dropped; default scale :math:`\max |y^{ref}| = 2`
	(1 for a zero reference).
	"""
	x = numpy.array([0.3, 0.7, 2.0])
	y = 2.0 * x + 0.1
	assert curve_rmse(x, y, [0.0, 1.0], [0.0, 2.0]) == pytest.approx(0.05, rel=1e-12)
	assert curve_rmse(x, y, [0.0, 1.0], [0.0, 2.0], scale=0.1) == pytest.approx(1.0, rel=1e-12)
	assert curve_rmse(x, y, [0.0, 1.0], [0.0, 0.0]) == pytest.approx(math.sqrt((0.7**2 + 1.5**2) / 2), rel=1e-12)


def test_curve_rmse_invalid() -> None:
	r"""No point in range, mismatched sizes or a non-positive scale raise."""
	with pytest.raises(ValueError):
		curve_rmse([5.0], [1.0], [0.0, 1.0], [0.0, 1.0])
	with pytest.raises(ValueError):
		curve_rmse([0.5, 0.6], [1.0], [0.0, 1.0], [0.0, 1.0])
	with pytest.raises(ValueError):
		curve_rmse([0.5], [1.0], [0.0, 1.0], [0.0, 1.0], scale=0.0)


def test_combined_rmse() -> None:
	r""":math:`\sqrt{(0.3^2 + 0.4^2)/2}`; no error raises."""
	assert combined_rmse([0.3, 0.4]) == pytest.approx(math.sqrt(0.125), rel=1e-14)
	with pytest.raises(ValueError):
		combined_rmse([])
