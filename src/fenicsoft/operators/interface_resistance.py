# coding=utf8

"""Interface resistance operator for microvascular barrier effects in ROSALY.

This module provides the InterfaceResistance class, which implements a
pressure-dependent flux constraint at the interface between a fluid lumen
and a porous medium.

"""

from typing import Any, Optional

import dolfin
from dolfin_mech import operators

################################################################################


class InterfaceResistance(operators.Operator):
	r"""Implement a hydraulic resistance at a surface interface.

	This operator models the 'barrier effect' of an endothelial monolayer
	by penalizing the fluid flux between the internal lumen and the
	porous hydrogel based on a resistance parameter.

	**Weak Formulation:**

	The residual contribution to the mass balance equation is:

	.. math::
	    R(p, q) = \int_{\partial \Omega_{int}} q \cdot \frac{p - P_{lum}}{R_{cell}} \, dS

	Args:
	    p_pore (dolfin.Function): The fluid pore pressure in the gel :math:`p`.
	    p_test (dolfin.TestFunction): The scalar test function :math:`q`.
	    p_lumen (Union[float, dolfin.Constant, core.TimeVaryingConstant]):
	        The pressure inside the microchannel :math:`P_{lum}`.
	    resistance (float): The hydraulic resistance of the cell layer
	        :math:`R_{cell}`.
	    measure (Optional[dolfin.Measure]): The integration measure for the
	        internal interface. Must be provided.

	Attributes:
	    measure (dolfin.Measure): The surface integration measure.
	    res_form (dolfin.Form): The UFL form representing the interface flux.

	"""

	def __init__(
		self,
		p_pore: Any,
		p_test: Any,
		p_lumen: Any,
		resistance: float,
		measure: Optional[dolfin.Measure] = None,
	) -> None:
		"""Initialize the operator with pressure fields and resistance value."""
		assert measure is not None, "You must provide an interface measure dS."
		assert resistance > 0, "Resistance must be strictly positive."

		self.measure = measure

		# Handle lumen pressure if passed as a raw float
		if isinstance(p_lumen, (float, int)):
			p_lum_const = dolfin.Constant(p_lumen)
		elif hasattr(p_lumen, "val"):  # For core.TimeVaryingConstant
			p_lum_const = p_lumen.val
		else:
			p_lum_const = p_lumen

		# Flux term: (p_pore - p_lumen) / R_cell
		# Positive flux means fluid entering the gel from the lumen
		self.res_form = ((p_pore - p_lum_const) / dolfin.Constant(resistance)) * p_test * self.measure
