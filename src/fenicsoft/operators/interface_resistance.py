# coding=utf8

r"""Interface resistance in :math:`R_p`: leakage flux through a cell layer between a lumen and the porous gel."""

from typing import Any, Optional

import dolfin
from dolfin_mech import operators

################################################################################


class InterfaceResistance(operators.Operator):
	r"""Surface term of the pressure row on the lumen interface :math:`\Gamma` (e.g. an endothelial monolayer).

	.. math::
		R_p \mathrel{+}= s \int_{\Gamma} \frac{p - P_{lum}}{R_{cell}}\, \delta p \, \mathrm{d}S

	Args:
	    p_pore: Pore pressure :math:`p` in the gel.
	    p_test: Test function :math:`\delta p`.
	    p_lumen: Lumen pressure :math:`P_{lum}` (float, ``dolfin.Constant`` or ``TimeVaryingConstant``).
	    resistance: Hydraulic resistance :math:`R_{cell} > 0` of the cell layer.
	    measure: Interface measure (required).
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Interface measure.
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		p_pore: Any,
		p_test: Any,
		p_lumen: Any,
		resistance: float,
		measure: Optional[dolfin.Measure] = None,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form; asserts ``measure`` is given and :math:`R_{cell} > 0`."""
		assert measure is not None, "You must provide an interface measure dS."
		assert resistance > 0, "Resistance must be strictly positive."

		self.measure = measure
		self.scale_factor = scale_factor

		# Handle lumen pressure if passed as a raw float
		if isinstance(p_lumen, (float, int)):
			p_lum_const = dolfin.Constant(p_lumen)
		elif hasattr(p_lumen, "val"):  # For core.TimeVaryingConstant
			p_lum_const = p_lumen.val
		else:
			p_lum_const = p_lumen

		# Flux term: (p_pore - p_lumen) / R_cell
		# Positive flux means fluid entering the gel from the lumen
		self.res_form = scale_factor * ((p_pore - p_lum_const) / dolfin.Constant(resistance)) * p_test * self.measure
