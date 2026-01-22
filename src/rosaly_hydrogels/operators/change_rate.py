#coding=utf8

################################################################################
###                                                                          ###
### Created by Thomas Lavigne, 2026                                          ###
###                                                                          ###
### École Polytechnique, Palaiseau, France                                   ###
###                                                                          ###
################################################################################

import dolfin
from dolfin_mech import Operator
# from .Operator import Operator
from typing import Optional

################################################################################

class ChangeRate(Operator):
    """
    Implements a time-derivative term for a scalar field, typically used to enforce incompressibility or mass balance constraints.

    This operator contributes the rate of change of a scalar function (e.g., Jacobian $J$) tested against a scalar test function (e.g., pressure $p$) to the residual.

    **Weak Formulation:**

    The residual form contribution is defined as:

    $$
    R(f, q) = \int_{\Omega} q \\frac{f - f_{n}}{\Delta t} \, dX
    $$

    Where:
        * :math:`f` is the scalar function (argument ``function``), typically the Jacobian :math:`J`.
        * :math:`f_n` is the function at the previous time step (argument ``function_old``).
        * :math:`q` is the test function (argument ``test``), typically the pressure test function.
        * :math:`\Delta t` is the time step size.

    :param function: The current scalar function (e.g., J).
    :type function: dolfin.Function or dolfin.Expression
    :param function_old: The scalar function at the previous time step (e.g., J_n).
    :type function_old: dolfin.Function or dolfin.Expression
    :param test: The test function (e.g., for pressure).
    :type test: dolfin.TestFunction
    :param dt: The time step size :math:`\Delta t`.
    :type dt: dolfin.Constant or float
    :param dx: The integration measure (e.g., dolfin.dx). Must not be None.
    :type dx: Optional[dolfin.Measure]

    :ivar res_form: The UFL form representing the residual contribution.
    """
    def __init__(self,
                function,
                function_old,
                test,
                dt: dolfin.Constant,
                dx: Optional[dolfin.Measure] = None
                ):
        
        assert dx is not None, "You must provide a global measure dx."

        self.measure = dx  # typically dx(id) or full domain
        
        if isinstance(dt, dolfin.Constant):
            self.dt = dt
        else:
            self.dt = dolfin.Constant(dt)
        
        # Volume change term (Compressibility/Mass balance)
        # (J - J_old) / dt corresponds to the rate of volume change of the skeleton
        self.res_form = ( (function - function_old) / self.dt) * test * self.measure

    def set_dt(self, dt):
        """
        Updates the time step value in the weak form without recompilation.
        """
        # We assign the float value 'dt' to the dolfin.Constant 'self.dt'
        self.dt.assign(dt)
        # dolfin.info(f"Operator dt value is {float(self.dt)}")