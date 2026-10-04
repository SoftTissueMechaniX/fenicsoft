# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

"""Module defining cell proliferation operators for biomechanical simulations.

This module contains the mathematical representation of cellular source terms,
typically representing growth or division rates within a given domain.
"""

from __future__ import annotations

from typing import Any

import dolfin
import dolfin_mech


class SaturatedProliferation(dolfin_mech.operators.Operator):
	r"""Operator representing the saturated proliferation (source term) of a cell population.

	This class defines the weak form for a linear source term, often used to
	model exponential growth or constant production rates of a concentration
	field :math:`\Phi_c`.

	Args:
	    phi_c (dolfin.Function): The cell volume fraction or concentration.
	    r (float | dolfin.Constant): The proliferation rate (source coefficient).
	    test_c (dolfin.TestFunction): The test function associated with the
	        concentration field.
	    measure (dolfin.Measure): The FEniCS measure used for integration
	        (e.g., ``dx``).

	Attributes:
	    measure (dolfin.Measure): The integration measure.
	    res_form (dolfin.Form): The resulting residual form:
	        :math:`R = -\int r \left(1-\frac{\Phi_c}{\Phi_{c_{max}}}\right) \Phi_c \psi \, d\Omega`.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		r: float | dolfin.Constant | dolfin.Function,
		phi_c_max: float | dolfin.Constant | dolfin.Function,
		test_c: Any,
		measure: dolfin.Measure,
	) -> None:
		"""Initializes the CellProliferation operator."""
		self.measure = measure
		# Steric Saturation Term
		saturation = 1.0 - (phi_c / phi_c_max)
		self.res_form = -r * saturation * phi_c * test_c * self.measure
