# coding=utf8

# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

"""Fluid stress coupling operator for poroelasticity in ROSALY.

This module provides the FluidStress class, which implements the mechanical
interaction between pore fluid pressure and the solid skeleton when cells are considered.
"""

from typing import Any

import dolfin
from dolfin_mech import kinematics, operators

################################################################################


class FluidStress(operators.Operator):
	r"""Implement the mechanical contribution of fluid pressure on the solid skeleton.

	This operator adds the work done by the fluid pressure (pore pressure) to
	the solid equilibrium equation using a Second Piola-Kirchhoff formulation.

	**Constitutive Relation:**

	The fluid stress contribution to the Second Piola-Kirchhoff stress tensor is:

	.. math::
	   \mathbf{S}_f = -p(J - \Phi_c) \mathbf{C}^{-1}

	**Weak Formulation (Second Piola-Kirchhoff):**

	.. math::
	   R = \int_{\Omega_0} \frac{1}{2} \mathbf{S}_f : \delta \mathbf{C} \, dX

	with the variation of the right Cauchy-Green tensor:

	.. math::
	   \delta \mathbf{C} = \nabla_X \delta \mathbf{u}^T \cdot \mathbf{F}
	   + \mathbf{F}^T \cdot \nabla_X \delta \mathbf{u}

	Args:
	    kinematics (kinematics.Kinematics): Kinematics object containing :math:`\mathbf{F}, J, \mathbf{C}^{-1}`, etc.
	    function (Any): The fluid pressure function :math:`p`.
	    phi_c (Any): The cell fraction in reference configuration.
	    test (Any): The test function for displacement (:math:`\delta \mathbf{u}`).
	    measure (dolfin.Measure): The integration measure (:math:`dx`).
	    scale_factor (float): Multiplies the whole residual contribution. Defaults to ``1.0``
	        (backward compatible with every existing caller).

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    scale_factor (float): The scale factor actually used for this instance; stored so it
	        can be inspected or asserted against in tests.
	    res_form (dolfin.Form): The UFL form representing the fluid stress residual.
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
		"""Initialize the fluid stress operator."""
		self.measure = measure
		self.scale_factor = scale_factor

		s_fluid = -function * (kinematics.J - phi_c) * kinematics.C_inv

		d_f = dolfin.grad(test)
		d_c = d_f.T * kinematics.F + kinematics.F.T * d_f

		self.res_form = scale_factor * 0.5 * dolfin.inner(s_fluid, d_c) * self.measure
