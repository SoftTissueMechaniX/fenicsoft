# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

"""Module for cell diffusion operators in a biomechanical context.

This module provides classes to define the diffusion flux and residual forms
for cellular concentrations within a deforming manifold, accounting for
kinematic transformations.
"""

from __future__ import annotations

from typing import Any

import dolfin
import dolfin_mech


class IsotropicDiffusion(dolfin_mech.operators.Operator):
	r"""Operator representing the diffusion of cells within a mechanical continuum.

	This class computes the diffusion flux vector :math:`\mathbf{Q}` based on
	the concentration gradient in the current configuration, pulled back to
	the reference configuration.

	The flux is defined as:
	:math:`\mathbf{Q} = -D_{\phi} J \mathbf{C}^{-1} \nabla (\Phi_c / J)`

	Args:
	    Phi_c (dolfin.Function): The cell volume fraction or concentration.
	    problem (dolfin_mech.problems.Problem): The mechanics problem containing
	        kinematic variables (J, C_inv).
	    D_phi (float | dolfin.Constant): The diffusion coefficient.
	    test (dolfin.TestFunction): The test function associated with the
	        concentration field.
	    measure (dolfin.Measure): The FEniCS measure used for integration.
	    scale_factor (float): Multiplies the whole residual contribution. Defaults to ``1.0``
	        (backward compatible with every existing caller). Lets a caller inject a
	        block-specific normalization constant directly at the operator level.

	Attributes:
	    measure (dolfin.Measure): The integration measure (e.g., ``dx``).
	    scale_factor (float): The scale factor actually used for this instance (see the
	        ``Args`` entry above); stored so it can be inspected or asserted against in tests.
	    Q (dolfin.Form): The diffusion flux vector expression.
	    res_form (dolfin.Form): The resulting residual form for the weak formulation.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		problem: Any,
		d_phi: float | dolfin.Constant,
		test: dolfin.Function,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Initializes the CellDiffusion operator.

		The flux is defined as:
		:math:`\mathbf{Q} = -D_{\phi} J \mathbf{C}^{-1} \nabla (\Phi_c / J)`

		Args:
		    phi_c (dolfin.Function): The cell volume fraction or concentration.
		    problem (dolfin_mech.problems.Problem): The mechanics problem containing
		        kinematic variables (J, C_inv).
		    d_phi (float | dolfin.Constant): The diffusion coefficient.
		    test (dolfin.TestFunction): The test function associated with the
		        concentration field.
		    measure (dolfin.Measure): The FEniCS measure used for integration.
		    scale_factor (float): Multiplies the whole residual contribution. Defaults to
		        ``1.0``. See the class docstring's own ``Args`` entry.
		"""
		self.measure = measure
		self.scale_factor = scale_factor
		kin = problem.kinematics

		self.Q = -d_phi * kin.J * kin.C_inv * dolfin.grad(phi_c / kin.J)

		self.res_form = -scale_factor * dolfin.dot(self.Q, dolfin.grad(test)) * self.measure
