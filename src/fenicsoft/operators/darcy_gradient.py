# coding=utf8

"""Darcy flux operator for porous media flow in ROSALY.

This module provides the DarcyGradient class, implementing the spatial
diffusion term for fluid pressure in a Lagrangian description.

"""

from typing import Any

import dolfin
from dolfin_mech import operators

################################################################################


class DarcyGradient(operators.Operator):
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
	    scale_factor (float): Multiplies the whole residual contribution. Defaults to ``1.0``
	        (backward compatible with every existing caller). Lets a caller inject a
	        block-specific normalization constant directly at the operator level, e.g. to make
	        this term's magnitude consistent with a nondimensionalized problem's other residual
	        blocks, without having to pre-scale ``conductivity`` itself.

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    scale_factor (float): The scale factor actually used for this instance (see the
	        ``Args`` entry above); stored so it can be inspected or asserted against in tests.
	    res_form (dolfin.Form): The UFL form representing the Darcy flux residual.

	"""

	def __init__(
		self,
		function: Any,
		test: Any,  # type: ignore
		conductivity: dolfin.as_tensor,  # type: ignore
		dx: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		"""Initialize the Darcy gradient operator with conductivity and measure."""
		self.measure = dx  # typically dx(0) or full domain
		self.scale_factor = scale_factor

		# --- Gradients ---
		# Gradient w.r.t reference coordinates X
		grad_pl = dolfin.grad(function)
		grad_pl_test = dolfin.grad(test)

		# Flux term (Darcy flow in reference config)
		# Inner product: (grad_q)^T * K_l * grad_p
		self.res_form = scale_factor * dolfin.inner(grad_pl_test, dolfin.dot((conductivity), grad_pl)) * self.measure
