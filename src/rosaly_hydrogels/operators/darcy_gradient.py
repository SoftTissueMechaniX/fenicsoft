# coding=utf8

"""Darcy flux operator for porous media flow in ROSALY.

This module provides the DarcyGradient class, implementing the spatial
diffusion term for fluid pressure in a Lagrangian description.

Author:
    Thomas Lavigne (École Polytechnique, Palaiseau, France)
Date:
    2026
"""

from typing import Any, Optional

import dolfin
from dolfin_mech import Operator

################################################################################


class DarcyGradient(Operator):
	r"""Implement the Darcy flux term for fluid flow in a porous medium.

	This operator contributes the spatial gradient term of Darcy's Law
	(diffusion) to the residual, formulated in the reference configuration.

	**Weak Formulation:**

	The residual form contribution :math:`R(p, q)` is defined as:

	.. math::
	    R(p, q) = \int_{\Omega_0} \nabla q :(\mathbf{K}_l \cdot \nabla p) \, dX

	Args:
	    function (Union[dolfin.Function, dolfin.Argument]): The trial function
	        for fluid pressure :math:`p`.
	    test (dolfin.TestFunction): The test function for fluid pressure :math:`q`.
	    conductivity (dolfin.as_tensor): The hydraulic conductivity tensor in
	        the reference configuration (:math:`\mathbf{K}_l`).
	    dx (Optional[dolfin.Measure]): The integration measure. Must be provided.

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    res_form (dolfin.Form): The UFL form representing the Darcy flux residual.

	"""

	def __init__(
		self,
		function: Any,
		test: Any,  # type: ignore
		conductivity: dolfin.as_tensor,  # type: ignore
		dx: Optional[dolfin.Measure] = None,
	) -> None:
		"""Initialize the Darcy gradient operator with conductivity and measure."""
		assert dx is not None, "You must provide a global measure dx."

		self.measure = dx  # typically dx(0) or full domain

		# --- Gradients ---
		# Gradient w.r.t reference coordinates X
		grad_pl = dolfin.grad(function)
		grad_pl_test = dolfin.grad(test)

		# Flux term (Darcy flow in reference config)
		# Inner product: (grad_q)^T * K_l * grad_p
		self.res_form = dolfin.inner(grad_pl_test, dolfin.dot((conductivity), grad_pl)) * self.measure
