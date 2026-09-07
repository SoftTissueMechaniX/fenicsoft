# coding=utf8

"""Fluid stress coupling operator for poroelasticity in ROSALY.

This module provides the FluidStress class, which implements the mechanical
interaction between pore fluid pressure and the solid skeleton using either
Second Piola-Kirchhoff stress formulations.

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
	    \boldsymbol{\sigma}_f = -p \mathbf{I}

	**Weak Formulation:**

	The residual contribution is:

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
		displacement: Any,
		test: Any,  # type: ignore
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		"""Initialize the fluid stress operator with the chosen formulation."""
		self.measure = measure
		self.scale_factor = scale_factor
		# Derivative of Green-Lagrange strain E with respect to displacement
		dgreen_strain_test = dolfin.derivative(kinematics.E, displacement, test)
		self.res_form = (
			-scale_factor * dolfin.inner(function * kinematics.J * kinematics.C_inv, dgreen_strain_test) * self.measure
		)
