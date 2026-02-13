# ----------------------------------- #
# Author:		Thomas Lavigne	   #
# Affiliation:   LMS, Polytechnique   #
# Fund:		  ANR ROSALY		   #
# Date:		  18-12-2025		   #
# ----------------------------------- #
"""Terzaghi's consolidation module for the ANR ROSALY project.

This module provides analytical solutions for soil mechanics problems, specifically
focusing on one-dimensional consolidation. It integrates with the FEniCS (dolfin)
framework to provide boundary conditions and initial analytical comparisons.
"""

from typing import Any, Tuple

import dolfin
import numpy


class TerzaghiExpression(dolfin.UserExpression):
	r"""Analytical solution for Terzaghi's 1D consolidation pressure.

	This expression calculates the pore water pressure distribution over time
	using a Fourier series summation based on Terzaghi's theory corresponding to the following:

	.. image:: /_static/resources/geometry_bcs.png
	   :align: center
	   :alt: Geometry and Boundary Conditions
	   :width: 600px

	Attributes:
		p0 (float): Initial excess pore pressure :math:`p_0`.
		L (float): Total length of the drainage path.
		cv (float): Coefficient of consolidation :math:`c_v`.
		t (float): Current simulation time.
		tstart (float): Time at which consolidation begins :math:`t_0`.
		kmax (int): Number of terms in the Fourier series summation.
	"""

	def __init__(self, p0: float, length: float, cv: float, t: float, tstart: float, kmax: int, **kwargs: Any) -> None:
		"""Initialize the Terzaghi expression with physical parameters.

		Args:
			p0 (float): Initial excess pore pressure.
			length (float): Total length of the drainage path.
			cv (float): Coefficient of consolidation.
			t (float): Current simulation time.
			tstart (float): Time at which consolidation begins.
			kmax (int): Number of terms in the summation.
			**kwargs: Extra arguments passed to the dolfin.UserExpression.

		"""
		super().__init__(**kwargs)
		self.p0 = p0
		self.L = length
		self.cv = cv
		self.t = t
		self.tstart = tstart
		self.kmax = kmax

	def eval(self, value: numpy.typing.NDArray, x: numpy.typing.NDArray) -> None:
		r"""Evaluate the pressure expression at a specific point and time.

		The evaluation follows the standard 1D consolidation solution:

		.. math::
			p(z, t) = \frac{4 p_0}{\pi}\sum_{k=1}^{\infty} \frac{(-1)^{k-1}}{2k-1}
			\cos\left(\frac{(2k-1)\pi}{2} \frac{L-x}{L}\right)
			\exp\left(-\left[\frac{(2k-1)\pi}{2}\right]^2 T_v\right)

		where the time factor :math:`T_v` is:

		.. math::
			T_v = \frac{c_v (t - t_{start})}{L^2}

		Args:
			value (numpy.ndarray): The array to store the result (size 1).
			x (numpy.ndarray): The spatial coordinates, where :math:`x[0]` is the depth.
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
		for k in range(1, self.kmax):
			# Term index
			m = 2 * k - 1
			coeff = m * 0.5 * pi
			term = (4.0 / pi) * ((-1) ** (k - 1)) / m
			term *= numpy.cos(coeff * geom_factor)
			term *= numpy.exp(-(m**2) * (pi**2) * 0.25 * tv_factor)
			pression += term
		value[0] = self.p0 * pression

	def value_shape(self) -> Tuple[()]:
		"""Return the shape of the expression output.

		Returns:
			Tuple[()]: An empty tuple indicating a scalar output.

		"""
		return ()
