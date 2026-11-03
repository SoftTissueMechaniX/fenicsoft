# coding=utf8

r"""Darcy term of the pressure row, in the reference configuration."""

from typing import Any

import dolfin
from dolfin_mech import operators

################################################################################


class DarcyGradient(operators.Operator):
	r"""Darcy diffusion term of the pressure row.

	.. math::
		R_p \mathrel{+}= s \int_{\Omega_0} \nabla\delta p \cdot (\mathbf{K}_l\, \nabla p) \, \mathrm{d}V

	Args:
	    function: Pressure :math:`p`.
	    test: Test function :math:`\delta p`.
	    conductivity: Hydraulic conductivity :math:`\mathbf{K}_l` (reference configuration).
	    dx: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		function: Any,
		test: Any,  # type: ignore
		conductivity: dolfin.as_tensor,  # type: ignore
		dx: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = dx  # typically dx(0) or full domain
		self.scale_factor = scale_factor

		# --- Gradients ---
		# Gradient w.r.t reference coordinates X
		grad_pl = dolfin.grad(function)
		grad_pl_test = dolfin.grad(test)

		# Flux term (Darcy flow in reference config)
		# Inner product: (grad_q)^T * K_l * grad_p
		self.res_form = scale_factor * dolfin.inner(grad_pl_test, dolfin.dot((conductivity), grad_pl)) * self.measure
