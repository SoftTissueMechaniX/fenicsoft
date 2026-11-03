# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Cell proliferation :math:`R_c`: linear source term (constant rate)."""

from __future__ import annotations

from typing import Any

import dolfin
import dolfin_mech


class Proliferation(dolfin_mech.operators.Operator):
	r"""Linear source term of the cell row.

	.. math::
		R_c \mathrel{+}= -s \int_{\Omega_0} r\, \Phi_c\, \delta\Phi_c \, \mathrm{d}V

	Args:
	    phi_c: Cell fraction :math:`\Phi_c`.
	    r: Proliferation rate :math:`r`.
	    test_c: Test function :math:`\delta\Phi_c`.
	    measure: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		r: float | dolfin.Constant | dolfin.Function,
		test_c: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		self.res_form = -scale_factor * r * phi_c * test_c * self.measure
