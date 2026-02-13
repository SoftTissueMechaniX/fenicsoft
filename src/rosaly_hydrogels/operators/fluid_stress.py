# coding=utf8

"""Fluid stress coupling operator for poroelasticity in ROSALY.

This module provides the FluidStress class, which implements the mechanical
interaction between pore fluid pressure and the solid skeleton using either
First or Second Piola-Kirchhoff stress formulations.

Author:
    Thomas Lavigne (École Polytechnique, Palaiseau, France)
Date:
    2026
"""

from typing import Any

import dolfin
from dolfin_mech import Kinematics, Operator

################################################################################


class FluidStress(Operator):
	r"""Implement the mechanical contribution of fluid pressure on the solid skeleton.

	This operator adds the work done by the fluid pressure (pore pressure) to
	the solid equilibrium equation, representing the coupling term where
	fluid pressure induces stress in the solid.

	**Constitutive Relation:**

	The fluid stress contribution to the total Cauchy stress is isotropic:

	.. math::
	    \boldsymbol{\sigma}_f = -p \mathbf{I}

	**Weak Formulation:**

	The residual contribution depends on the chosen stress measure:

	1. **PK1 Formulation (First Piola-Kirchhoff):**
	    The stress is :math:`\mathbf{P}_f = J \boldsymbol{\sigma}_f \mathbf{F}^{-T} = -p J \mathbf{F}^{-T}`.

	    .. math::
	        R = \int_{\Omega_0} -p J \mathbf{F}^{-T} : \delta \mathbf{F} \, dX

	2. **PK2 Formulation (Second Piola-Kirchhoff):**
	    The stress is :math:`\mathbf{S}_f = \mathbf{F}^{-1} \mathbf{P}_f = -p J \mathbf{C}^{-1}`.

	    .. math::
	        R = \int_{\Omega_0} -p J \mathbf{C}^{-1} : \delta \mathbf{E} \, dX

	Args:
	    kinematics (dolfin_mech.Kinematics): Kinematics object containing :math:`F, J, C^{-1}`, etc.
	    function (Union[dolfin.Function, dolfin.Argument]): The fluid pressure
	        function :math:`p`.
	    displacement (dolfin.Function): The displacement function used for
	        differentiation.
	    test (dolfin.TestFunction): The test function for displacement (:math:`\delta U`).
	    measure (dolfin.Measure): The integration measure (:math:`dx`).
	    formulation (str): The stress formulation to use ("PK1" or "PK2").
	        Defaults to "PK1".

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    res_form (dolfin.Form): The UFL form representing the fluid stress residual.

	"""

	def __init__(
		self,
		kinematics: Kinematics,
		function: Any,
		displacement: Any,
		test: Any,  # type: ignore
		measure: dolfin.Measure,
		formulation: str = "PK1",
	) -> None:
		"""Initialize the fluid stress operator with the chosen formulation."""
		self.measure = measure
		if formulation == "PK1":
			# Derivative of F with respect to displacement test function
			dgradient_transform_test = dolfin.derivative(kinematics.F, displacement, test)
			# P_fluid = -p * J * F^(-T)
			# Residual = P_fluid : dF_test
			self.res_form = (
				-dolfin.inner(function * kinematics.J * dolfin.inv(kinematics.F).T, dgradient_transform_test)
				* self.measure
			)
		elif formulation == "PK2":
			# Derivative of Green-Lagrange strain E with respect to displacement
			dgreen_strain_test = dolfin.derivative(kinematics.E, displacement, test)
			self.res_form = -dolfin.inner(function * kinematics.J * kinematics.C_inv, dgreen_strain_test) * self.measure
		else:
			raise ValueError(f"Unknown formulation: {formulation}. Choose 'PK1' or 'PK2'.")
