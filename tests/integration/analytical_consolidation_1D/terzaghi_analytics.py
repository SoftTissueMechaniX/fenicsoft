# ----------------------------------- #
# Author:		Thomas Lavigne	   #
# Affiliation:   LMS, Polytechnique   #
# Fund:		  ANR ROSALY		   #
# Date:		  18-12-2025		   #
# ----------------------------------- #
r"""Terzaghi's 1D consolidation solution as a ``dolfin`` expression."""

from typing import Any, Tuple

import dolfin
import numpy


class TerzaghiExpression(dolfin.UserExpression):
	r"""Pore pressure of Terzaghi's 1D consolidation, drained at :math:`x = 0`.

	.. math::
		p_T(x, t) = \frac{4 p_0}{\pi}\sum_{k=1}^{k_{max}} \frac{(-1)^{k-1}}{2k-1}
		\cos\Big(\frac{(2k-1)\pi}{2} \frac{L-x}{L}\Big) \exp\Big(-\Big[\frac{(2k-1)\pi}{2}\Big]^2 T_v\Big),
		\qquad T_v = \frac{c_v (t - t_{start})}{L^2}

	.. image:: /_static/resources/geometry_bcs.png
		:align: center
		:alt: Geometry and Boundary Conditions
		:width: 600px

	Attributes:
	    p0: :math:`p_0`.
	    L: Drainage length :math:`L`.
	    cv: :math:`c_v`.
	    t: Time :math:`t`.
	    tstart: :math:`t_{start}`.
	    kmax: :math:`k_{max}`.
	"""

	def __init__(self, p0: float, length: float, cv: float, t: float, tstart: float, kmax: int, **kwargs: Any) -> None:
		r"""Store the parameters.

		Args:
		    p0: :math:`p_0`.
		    length: :math:`L`.
		    cv: :math:`c_v`.
		    t: :math:`t`.
		    tstart: :math:`t_{start}`.
		    kmax: :math:`k_{max}`.
		    **kwargs: Forwarded to ``dolfin.UserExpression``.
		"""
		super().__init__(**kwargs)
		self.p0 = p0
		self.L = length
		self.cv = cv
		self.t = t
		self.tstart = tstart
		self.kmax = kmax

	def eval(self, value: numpy.typing.NDArray, x: numpy.typing.NDArray) -> None:
		r"""Evaluate :math:`p_T(x, t)` (class docstring).

		Args:
		    value: Output array (size 1).
		    x: Point; :math:`x_0` is the depth.
		"""
		# Map x[0] (length direction) to 'y' in Terzaghi formula
		# Assuming flow is along X-axis (Left=0 to Right=L)
		y = x[0]
		# Handle time <= tstart
		if self.t <= self.tstart:
			value[0] = self.p0
			return
		# Terzaghi Summation
		pression = 0.0
		pi = numpy.pi
		# Optimization: Precompute common terms
		tv_factor = self.cv * (self.t - self.tstart) / (self.L**2)
		geom_factor = (self.L - y) / self.L
		for k in range(1, self.kmax + 1):
			# Term index
			m = 2 * k - 1
			coeff = m * 0.5 * pi
			term = (4.0 / pi) * ((-1) ** (k - 1)) / m
			term *= numpy.cos(coeff * geom_factor)
			term *= numpy.exp(-(m**2) * (pi**2) * 0.25 * tv_factor)
			pression += term
		value[0] = self.p0 * pression

	def value_shape(self) -> Tuple[()]:
		r"""Return ``()`` (scalar)."""
		return ()
