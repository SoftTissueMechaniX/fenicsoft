# coding=utf8

# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Triphasic fluid stress in :math:`R_u`, PK2 form: pressure acting on the non-cell part, :math:`(1-\phi_c)`."""

from typing import Any

import dolfin
from dolfin_mech import kinematics, operators

################################################################################


class FluidStress(operators.Operator):
	r"""Pressure term of the momentum row with cells, PK2 form.

	.. math::
		\mathbf{S}_f = -p\,(J - \Phi_c)\, \mathbf{C}^{-1}, \qquad
		R_u \mathrel{+}= s \int_{\Omega_0} \tfrac{1}{2}\, \mathbf{S}_f : \delta\mathbf{C} \, \mathrm{d}V, \qquad
		\delta\mathbf{C} = \nabla\delta\mathbf{u}^T \mathbf{F} + \mathbf{F}^T \nabla\delta\mathbf{u}

	Args:
	    kinematics: Kinematics exposing ``F``, ``J``, ``C_inv``.
	    function: Pressure :math:`p`.
	    phi_c: Cell fraction :math:`\Phi_c` (reference).
	    test: Displacement test function :math:`\delta\mathbf{u}`.
	    measure: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		kinematics: kinematics.Kinematics,
		function: Any,
		phi_c: Any,
		test: Any,  # type: ignore
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor

		s_fluid = -function * (kinematics.J - phi_c) * kinematics.C_inv

		d_f = dolfin.grad(test)
		d_c = d_f.T * kinematics.F + kinematics.F.T * d_f

		self.res_form = scale_factor * 0.5 * dolfin.inner(s_fluid, d_c) * self.measure
