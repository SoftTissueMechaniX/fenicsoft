# ----------------------------------- #
# Author:		Thomas Lavigne	   #
# Affiliation:   LMS, Polytechnique   #
# Fund:		  ANR ROSALY		   #
# Date:		  18-12-2025		   #
# ----------------------------------- #
r"""Terzaghi's 1D consolidation: analytical pressure and settlement.

Column :math:`x \in [0, L]`, drained (:math:`p = 0`) and loaded by :math:`p_0` at :math:`x = 0`, impermeable and
clamped at :math:`x = L`, :math:`p(x, t_s) = p_0` (undrained response to the load applied at :math:`t_s`).
With :math:`M` the oedometric modulus, :math:`c_v = (k/\eta) M`, :math:`T = c_v (t - t_s)/L^2` and
:math:`m_j = (2j - 1)\pi/2`:

.. math::
	p(x, t) = \sum_{j \ge 1} \frac{2 p_0}{m_j} \sin\Big(m_j \frac{x}{L}\Big) e^{-m_j^2 T}, \qquad
	u_x(0, t) = \frac{p_0 L}{M}\Big[1 - \sum_{j \ge 1} \frac{2}{m_j^2} e^{-m_j^2 T}\Big]

Small strains only (:math:`p_0 \ll M`). Two forms:

* :class:`TerzaghiExpression`: :math:`p` as a ``dolfin.UserExpression`` (SI demos, cosine form of the same series);
* :class:`TerzaghiCase`: :math:`p` and :math:`u_x(0)` on numpy arrays (nondimensionalised demos).
"""

import math
from dataclasses import dataclass
from typing import Any, Tuple

import dolfin
import numpy
from numpy.typing import ArrayLike, NDArray


class TerzaghiExpression(dolfin.UserExpression):
	r"""Pore pressure of Terzaghi's 1D consolidation, drained at :math:`x = 0`.

	.. math::
		p_T(x, t) = \frac{4 p_0}{\pi}\sum_{k=1}^{k_{max}} \frac{(-1)^{k-1}}{2k-1}
		\cos\Big(\frac{(2k-1)\pi}{2} \frac{L-x}{L}\Big) \exp\Big(-\Big[\frac{(2k-1)\pi}{2}\Big]^2 T_v\Big),
		\qquad T_v = \frac{c_v (t - t_{start})}{L^2}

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

	def eval(self, value: NDArray, x: NDArray) -> None:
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


@dataclass(frozen=True)
class TerzaghiCase:
	r"""Data of the analytical solution (SI).

	Attributes:
	    length: Drainage length :math:`L` (m).
	    load: Applied load :math:`p_0` (Pa), also the initial pressure.
	    oedometric_modulus: :math:`M` (Pa).
	    hydraulic_conductivity: :math:`k/\eta` (m^2/(Pa.s)).
	    t_start: :math:`t_s` (s), time at which the drainage starts.
	    n_terms: Number of terms of the series.
	"""

	length: float
	load: float
	oedometric_modulus: float
	hydraulic_conductivity: float
	t_start: float = 0.0
	n_terms: int = 400

	@property
	def consolidation_coefficient(self) -> float:
		r""":math:`c_v = (k/\eta) M` (m^2/s)."""
		return self.hydraulic_conductivity * self.oedometric_modulus

	@property
	def consolidation_time(self) -> float:
		r""":math:`L^2/c_v` (s): :math:`T = 1` there."""
		return self.length**2 / self.consolidation_coefficient

	@property
	def final_settlement(self) -> float:
		r""":math:`u_\infty = p_0 L / M` (m)."""
		return self.load * self.length / self.oedometric_modulus

	def time_factor(self, t: ArrayLike) -> NDArray[numpy.float64]:
		r""":math:`T = c_v (t - t_s)/L^2`, floored at 0.

		Args:
		    t: Times (s).

		Returns:
		    :math:`T` per time.
		"""
		return numpy.maximum(numpy.asarray(t, dtype=float) - self.t_start, 0.0) / self.consolidation_time

	def _modes(self) -> NDArray[numpy.float64]:
		return (2.0 * numpy.arange(1, self.n_terms + 1) - 1.0) * math.pi / 2.0

	def pressure(self, x: ArrayLike, t: float) -> NDArray[numpy.float64]:
		r""":math:`p(x, t)` (Pa); :math:`p_0` everywhere for :math:`t \le t_s`.

		Args:
		    x: Abscissae (m), drained at 0.
		    t: Time (s).

		Returns:
		    Pressure at each ``x``.
		"""
		x = numpy.asarray(x, dtype=float)
		big_t = float(self.time_factor(t))
		if big_t <= 0.0:
			return numpy.full_like(x, self.load)
		m = self._modes()
		terms = 2.0 / m * numpy.sin(m * x[:, None] / self.length) * numpy.exp(-(m**2) * big_t)
		return self.load * terms.sum(axis=1)

	def settlement(self, t: ArrayLike) -> NDArray[numpy.float64]:
		r""":math:`u_x(0, t)` (m), displacement of the loaded face; 0 for :math:`t \le t_s`.

		Args:
		    t: Times (s).

		Returns:
		    Settlement at each time.
		"""
		big_t = numpy.atleast_1d(self.time_factor(t))
		m = self._modes()
		series = (2.0 / m**2 * numpy.exp(-(m**2) * big_t[:, None])).sum(axis=1)
		return self.final_settlement * numpy.where(big_t > 0.0, 1.0 - series, 0.0)  # truncated series != 0 at T = 0
