# coding=utf8

r"""Backward Euler rate term :math:`(f - f^n)/\Delta t` of a scalar field, tested by a scalar test function."""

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
	r"""Rate term of a scalar row (e.g. :math:`f = J` in the mass balance tested by :math:`\delta p`).

	.. math::
		R \mathrel{+}= s \int_{\Omega_0} \frac{f - f^n}{\Delta t}\, \delta p \, \mathrm{d}V

	Register it per step (``problem.add_operator(op, k_step=k)``): ``dolfin_mech`` calls :meth:`set_dt` on step
	operators only. Registered globally, it keeps :math:`\Delta t = 0` and the rate term divides by zero.

	Args:
	    function: Current value :math:`f`.
	    function_old: :math:`f^n`.
	    test: Scalar test function :math:`\delta p`.
	    dx: Integration measure (required).
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    tv_dt: :math:`\Delta t`, updated by :meth:`set_dt` (0 until then).
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		function: Any,
		function_old: Any,
		test: Any,  # type: ignore
		dx: Optional[dolfin.Measure] = None,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form (:math:`\Delta t = 0` until :meth:`set_dt`)."""
		assert dx is not None, "You must provide a global measure dx."

		self.measure = dx  # typically dx(id) or full domain
		self.scale_factor = scale_factor

		self.tv_dt = core.TimeVaryingConstant(0.0)
		dt = self.tv_dt.val

		# Volume change term (Compressibility/Mass balance)
		# (J - J_old) / dt corresponds to the rate of volume change of the skeleton
		self.res_form = scale_factor * ((function - function_old) / dt) * test * self.measure

	def set_dt(self, dt: float) -> None:
		r"""Update :math:`\Delta t` in the form without recompilation.

		Args:
		    dt: New time step.
		"""
		# We assign the float value 'dt' to the dolfin.Constant 'self.dt'
		self.tv_dt.set_value(dt)
		# dolfin.info(f"Operator dt value is {float(self.dt)}")
