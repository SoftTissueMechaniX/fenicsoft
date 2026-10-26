# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Saturated cell proliferation :math:`R_c`: logistic source term."""

from __future__ import annotations

from typing import Any

import dolfin
import dolfin_mech


class SaturatedProliferation(dolfin_mech.operators.Operator):
	r"""Logistic source term of the cell row.

	.. math::
		R_c \mathrel{+}= -s \int_{\Omega_0} r \Big(1 - \frac{\Phi_c}{\Phi_c^{max}}\Big)
		\Phi_c\, \delta\Phi_c \, \mathrm{d}V

	The factor is not clamped: above :math:`\Phi_c^{max}` the source becomes a sink.

	Args:
	    phi_c: Cell fraction :math:`\Phi_c`.
	    r: Proliferation rate :math:`r`.
	    phi_c_max: Maximum cell fraction :math:`\Phi_c^{max}`.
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
		phi_c_max: float | dolfin.Constant | dolfin.Function,
		test_c: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		# Steric Saturation Term
		saturation = 1.0 - (phi_c / phi_c_max)
		self.res_form = -scale_factor * r * saturation * phi_c * test_c * self.measure
