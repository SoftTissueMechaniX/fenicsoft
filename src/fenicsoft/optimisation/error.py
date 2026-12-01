r"""Misfit between a simulated curve and a reference (experimental) curve.

The reference :math:`(x^{ref}_j, y^{ref}_j)` is linearly interpolated at the simulated abscissae :math:`x_i` (time
or load), the simulated points outside :math:`[\min x^{ref}, \max x^{ref}]` being dropped:

.. math::
	\mathrm{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \big(y_i - y^{ref}(x_i)\big)^2}, \qquad
	\widehat{\mathrm{RMSE}} = \frac{\mathrm{RMSE}}{s}, \quad s = \max_j |y^{ref}_j| \ \text{(default)}.

Several curves of different units are combined through their scaled errors:
:math:`J = \sqrt{\frac{1}{m}\sum_k \widehat{\mathrm{RMSE}}_k^2}`.
"""

from typing import Optional

import numpy
from numpy.typing import ArrayLike

from .parameters import FloatArray


def interpolate_reference(x: ArrayLike, x_ref: ArrayLike, y_ref: ArrayLike) -> FloatArray:
	r"""Reference :math:`y^{ref}(x_i)`, linear between two reference points, NaN outside the reference range.

	Args:
	    x: Abscissae :math:`x_i` (any order).
	    x_ref: Reference abscissae, strictly increasing.
	    y_ref: Reference ordinates.

	Returns:
	    :math:`y^{ref}(x_i)` (NaN where :math:`x_i \notin [x^{ref}_0, x^{ref}_{-1}]`).

	Raises:
	    ValueError: ``x_ref``/``y_ref`` of different sizes, fewer than 2 points, or ``x_ref`` not increasing.
	"""
	xs = numpy.asarray(x, dtype=numpy.float64)
	xs_ref = numpy.asarray(x_ref, dtype=numpy.float64)
	ys_ref = numpy.asarray(y_ref, dtype=numpy.float64)
	if xs_ref.shape != ys_ref.shape or xs_ref.ndim != 1:
		raise ValueError(f"x_ref {xs_ref.shape} and y_ref {ys_ref.shape} must be 1D arrays of the same size.")
	if xs_ref.size < 2:
		raise ValueError("The reference curve needs at least 2 points.")
	if numpy.any(numpy.diff(xs_ref) <= 0.0):
		raise ValueError("x_ref must be strictly increasing.")
	interpolated: FloatArray = numpy.asarray(
		numpy.interp(xs, xs_ref, ys_ref, left=numpy.nan, right=numpy.nan), dtype=numpy.float64
	)
	return interpolated


def rmse(y: ArrayLike, y_ref: ArrayLike) -> float:
	r"""Root-mean-square error :math:`\sqrt{\frac1n \sum_i (y_i - y^{ref}_i)^2}`.

	Args:
	    y: Values :math:`y_i`.
	    y_ref: Reference values :math:`y^{ref}_i` (same size).

	Returns:
	    RMSE.

	Raises:
	    ValueError: Sizes differ, or no value.
	"""
	ys = numpy.asarray(y, dtype=numpy.float64)
	ys_ref = numpy.asarray(y_ref, dtype=numpy.float64)
	if ys.shape != ys_ref.shape:
		raise ValueError(f"Shapes differ: {ys.shape} and {ys_ref.shape}.")
	if ys.size == 0:
		raise ValueError("RMSE of an empty set.")
	return float(numpy.sqrt(numpy.mean((ys - ys_ref) ** 2)))


def curve_rmse(
	x: ArrayLike,
	y: ArrayLike,
	x_ref: ArrayLike,
	y_ref: ArrayLike,
	scale: Optional[float] = None,
) -> float:
	r"""Scaled RMSE :math:`\widehat{\mathrm{RMSE}}` of :math:`(x_i, y_i)` against the interpolated reference.

	Args:
	    x: Simulated abscissae :math:`x_i`.
	    y: Simulated ordinates :math:`y_i`.
	    x_ref: Reference abscissae, strictly increasing.
	    y_ref: Reference ordinates.
	    scale: :math:`s`; default :math:`\max_j |y^{ref}_j|` (1 if the reference is zero).

	Returns:
	    :math:`\mathrm{RMSE}/s`, over the simulated points inside the reference range.

	Raises:
	    ValueError: ``x``/``y`` of different sizes, no simulated point in the reference range, or :math:`s \le 0`.
	"""
	xs = numpy.asarray(x, dtype=numpy.float64)
	ys = numpy.asarray(y, dtype=numpy.float64)
	if xs.shape != ys.shape:
		raise ValueError(f"x {xs.shape} and y {ys.shape} must have the same shape.")
	y_interp = interpolate_reference(xs, x_ref, y_ref)
	inside = numpy.isfinite(y_interp)
	if not numpy.any(inside):
		raise ValueError("No simulated point inside the reference range.")
	if scale is None:
		peak = float(numpy.max(numpy.abs(y_ref)))
		scale = peak if peak > 0.0 else 1.0
	if scale <= 0.0:
		raise ValueError(f"The scale must be > 0, got {scale}.")
	return rmse(ys[inside], y_interp[inside]) / scale


def combined_rmse(errors: ArrayLike) -> float:
	r"""Quadratic mean :math:`J = \sqrt{\frac1m \sum_k e_k^2}` of scaled errors.

	Args:
	    errors: :math:`(e_k)_k`, e.g. :func:`curve_rmse` of each measured curve.

	Returns:
	    :math:`J`.

	Raises:
	    ValueError: No error given.
	"""
	values = numpy.asarray(errors, dtype=numpy.float64)
	if values.size == 0:
		raise ValueError("No error to combine.")
	return float(numpy.sqrt(numpy.mean(values**2)))
