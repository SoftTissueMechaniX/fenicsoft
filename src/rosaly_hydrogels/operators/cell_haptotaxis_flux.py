# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

"""Module for cell haptotaxis flux operators in biomechanical simulations.

This module provides the implementation of haptotactic movement, where cell
migration is driven by the gradient of an adhesive substrate concentration.
"""

from __future__ import annotations

from typing import Any, Union

import dolfin
import dolfin_mech


class CellHaptotaxisFlux(dolfin_mech.operators.Operator):
	r"""Operator representing the haptotactic flux of cells.

	This class models the directed movement of cells toward higher gradients of
	an immobile substrate :math:`\phi_s`. The flux is pulled back to the
	reference configuration using the inverse right Cauchy-Green tensor
	:math:`\mathbf{C}^{-1}`.

	The haptotactic flux is defined as:
	:math:`\mathbf{Q}_{hapt} = h_{\phi} \Phi_c \mathbf{C}^{-1} \nabla_X (\phi_s)`
	where :math:`\phi_s = \Phi_{s0} \rho_s / J`.

	Args:
		Phi_c (dolfin.Function): The cellular volume fraction in the
			reference configuration.
		problem (dolfin_mech.problems.Problem): The mechanics problem containing
			the kinematics (J, C_inv) and mesh information.
		h_phi (Union[float, dolfin.Constant]): The haptotactic sensitivity
			coefficient.
		Phi_s0 (Union[float, dolfin.Constant]): The initial substrate volume fraction.
		rho_s (Union[float, dolfin.Constant]): The substrate density.
		test (dolfin.Argument): The test function (TestFunction) associated with
			the concentration field.
		measure (dolfin.Measure): The FEniCS measure used for integration.

	Attributes:
		measure (dolfin.Measure): The integration measure.
		Q (dolfin.Form): The haptotactic flux vector expression.
		res_form (dolfin.Form): The resulting residual form for the weak formulation.

	Raises:
		ValueError: If the displacement degree is not handled correctly.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		problem: Any,
		h_phi: Union[float, dolfin.Constant],
		phi_s0: Union[float, dolfin.Constant],
		rho_s: Union[float, dolfin.Constant],
		test: Any,
		measure: dolfin.Measure,
	) -> None:
		"""Initalise operator."""
		self.measure = measure
		kin = problem.kinematics

		# phi_s = Phi_s0 / J
		v_cg1 = dolfin.FunctionSpace(problem.mesh, "CG", problem.displacement_degree - 1)
		j_inv_expr = 1.0 / problem.kinematics.J
		j_inv_smooth = dolfin.project(j_inv_expr, v_cg1)
		grad_phi_s = dolfin.grad(phi_s0 * rho_s * j_inv_smooth)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -dolfin.dot(self.Q, dolfin.grad(test)) * self.measure
