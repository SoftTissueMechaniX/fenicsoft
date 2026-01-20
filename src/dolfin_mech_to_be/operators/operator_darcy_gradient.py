#coding=utf8

################################################################################
###                                                                          ###
### Created by Thomas Lavigne, 2026                                          ###
###                                                                          ###
### École Polytechnique, Palaiseau, France                                   ###
###                                                                          ###
################################################################################

import dolfin
import dolfin_mech as dmech
from .Operator import Operator
from typing import Optional, Any

################################################################################

class operator_darcy_gradient(Operator):
    """
    Implements the Darcy flux term for fluid flow in a porous medium.

    This operator contributes the spatial gradient term of Darcy's Law (diffusion) to the residual, formulated in the reference configuration (Lagrangian description).

    **Weak Formulation:**

    The residual form contribution :math:`R(p, q)` is defined as:

    $$
    R(p, q) = \int_{\Omega_0} \\nabla q \cdot \mathbf{K}_l \cdot \\nabla p \, dX
    $$

    Where:
        * :math:`p` is the fluid pressure (argument ``function``).
        * :math:`q` is the test function (argument ``test``).
        * :math:`\mathbf{K}_l` is the hydraulic conductivity tensor in the reference configuration.
        * :math:`\\nabla` denotes the gradient with respect to reference coordinates :math:`X`.

    :param function: The trial function for fluid pressure :math:`p`.
    :type function: dolfin.Function or dolfin.Argument
    :param test: The test function for fluid pressure :math:`q`.
    :type test: dolfin.TestFunction
    :param K_l: The hydraulic conductivity tensor in the reference configuration. 
                Commonly defined as :math:`\mathbf{K}_l = J \mathbf{F}^{-1} \mathbf{k} \mathbf{F}^{-T}`.
    :type K_l: dolfin.as_tensor
    :param dx: The integration measure (e.g., dolfin.dx). Must not be None.
    :type dx: Optional[dolfin.Measure]

    :ivar res_form: The UFL form representing the Darcy flux residual.
    """
    def __init__(self,
                function,
                test,
                conductivity: dolfin.as_tensor,
                dx: Optional[dolfin.Measure] = None
                ):
        
        assert dx is not None, "You must provide a global measure dx."

        self.measure = dx  # typically dx(0) or full domain
        
        # --- Gradients ---
        # Gradient w.r.t reference coordinates X
        grad_pl = dolfin.grad(function)
        grad_pl_test = dolfin.grad(test)

        # Flux term (Darcy flow in reference config)
        # Inner product: (grad_q)^T * K_l * grad_p
        self.res_form = dolfin.inner(
            grad_pl_test, 
            dolfin.dot((conductivity) , grad_pl)
        ) * self.measure