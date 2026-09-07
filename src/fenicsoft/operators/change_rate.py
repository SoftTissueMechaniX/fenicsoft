# coding=utf8

"""Time-derivative operator for FEniCS-based mechanics simulations.

This module provides the ChangeRate class, which implements a discrete
time-derivative term for scalar fields in a weak formulation.

"""

################################################################################
###                                                                          ###
### Created by Thomas Lavigne, 2026                                          ###
###                                                                          ###
### École Polytechnique, Palaiseau, France                                   ###
###                                                                          ###
################################################################################

# from .Operator import Operator
from typing import Any, Optional

import dolfin
from dolfin_mech import core, operators

################################################################################


class ChangeRate(operators.Operator):
	r"""Implement a time-derivative term for a scalar field.

	This operator is typically used to enforce incompressibility or mass balance
	constraints by contributing the rate of change of a scalar function tested
	against a scalar test function to the residual.

	**Weak Formulation:**

	The residual form contribution is defined as:

	.. math::
	    R(f, q) = \int_{\Omega} q \frac{f - f_{n}}{\Delta t} \, dX

	Args:
	    function (Union[dolfin.Function, dolfin.Expression]): The current
	        scalar function (e.g., Jacobian :math:`J`).
	    function_old (Union[dolfin.Function, dolfin.Expression]): The scalar
	        function at the previous time step (e.g., :math:`f_n`).
	    test (dolfin.TestFunction): The scalar test function (e.g., pressure
	        test function :math:`q`).
	    dx (Optional[dolfin.Measure]): The integration measure.
	        Must be provided.
	    scale_factor (float): Multiplies the whole residual contribution. Defaults to ``1.0``
	        (backward compatible with every existing caller). Lets a caller inject a
	        block-specific normalization constant directly at the operator level -- e.g. to
	        make this term's magnitude consistent with a nondimensionalized problem's other
	        residual blocks -- without having to pre-scale ``function``/``function_old``/``dx``
	        themselves.

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    tv_dt (TimeVaryingConstant): Wrapper for the time step constant.
	    scale_factor (float): The scale factor actually used for this instance (see the
	        ``Args`` entry above); stored so it can be inspected or asserted against in tests.
	    res_form (dolfin.Form): The UFL form representing the residual
	        contribution.

	"""

	def __init__(
		self,
		function: Any,
		function_old: Any,
		test: Any,  # type: ignore
		dx: Optional[dolfin.Measure] = None,
		scale_factor: float = 1.0,
	) -> None:
		"""Initialize the operator with current and previous state functions."""
		assert dx is not None, "You must provide a global measure dx."

		self.measure = dx  # typically dx(id) or full domain
		self.scale_factor = scale_factor

		self.tv_dt = core.TimeVaryingConstant(0.0)
		dt = self.tv_dt.val

		# Volume change term (Compressibility/Mass balance)
		# (J - J_old) / dt corresponds to the rate of volume change of the skeleton
		self.res_form = scale_factor * ((function - function_old) / dt) * test * self.measure

	def set_dt(self, dt: float) -> None:
		"""Update the time step value in the weak form without recompilation.

		Args:
		    dt (float): The new time step size.

		"""
		# We assign the float value 'dt' to the dolfin.Constant 'self.dt'
		self.tv_dt.set_value(dt)
		# dolfin.info(f"Operator dt value is {float(self.dt)}")
