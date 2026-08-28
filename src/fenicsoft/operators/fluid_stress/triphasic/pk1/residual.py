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
	the solid equilibrium equation, representing the coupling term where
	fluid pressure induces stress in the solid.

	**Constitutive Relation:**

	The fluid stress contribution to the total Cauchy stress is isotropic:

	.. math::
	    \boldsymbol{\sigma}_f = - (1-\phi_c) p \mathbf{I}

	**Weak Formulation (Piola Kirchhoff):**

	    The stress is :math:`\mathbf{P}_f = J \boldsymbol{\sigma}_f \mathbf{F}^{-T} = -p (J - \Phi_c)  \mathbf{F}^{-T}`.

	    .. math::
	        R = \int_{\Omega_0} -p (J - \Phi_c) \mathbf{F}^{-T} : \delta \mathbf{F} \, dX

	Args:
	    kinematics (dolfin_mech.Kinematics): Kinematics object containing :math:`F, J, C^{-1}`, etc.
	    function (Union[dolfin.Function, dolfin.Argument]): The fluid pressure
	        function :math:`p`.
	    Phi_c (dolfin.Function): The cell fraction in reference configuration.
	    test (dolfin.TestFunction): The test function for displacement (:math:`\delta U`).
	    measure (dolfin.Measure): The integration measure (:math:`dx`).

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    res_form (dolfin.Form): The UFL form representing the fluid stress residual.

	"""

	def __init__(
		self,
		kinematics: kinematics.Kinematics,
		function: Any,
		phi_c: Any,
		test: Any,  # type: ignore
		measure: dolfin.Measure,
	) -> None:
		"""Initialize the fluid stress operator."""
		self.measure = measure
		# P_fluid = -p * (J-phi_c) * F^(-T)
		# Residual = P_fluid : dF_test
		self.res_form = (
			-dolfin.inner(function * (kinematics.J - phi_c) * dolfin.inv(kinematics.F).T, dolfin.grad(test))
			* self.measure
		)
