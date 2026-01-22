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
from typing import Optional, Any

################################################################################

class FluidStress(Operator):
    """
    Implements the mechanical contribution of the fluid pressure on the solid skeleton.

    This operator adds the work done by the fluid pressure (pore pressure) to the solid equilibrium equation. It represents the "coupling" term where fluid pressure induces stress in the solid.

    **Constitutive Relation:**
    
    The fluid stress contribution to the total Cauchy stress is isotropic:
    
    $$
    \\boldsymbol{\sigma}_f = -p \\mathbf{I}
    $$

    **Weak Formulation:**

    The residual contribution depends on the chosen stress measure:

    1. **PK1 Formulation (First Piola-Kirchhoff):**
        The stress is :math:`\\mathbf{P}_f = J \\boldsymbol{\sigma}_f \\mathbf{F}^{-T} = -p J \\mathbf{F}^{-T}`.
        
        $$
        R = \\int_{\\Omega_0} -p J \\mathbf{F}^{-T} : \\delta \\mathbf{F} \\, dX
        $$

    2. **PK2 Formulation (Second Piola-Kirchhoff):**
        The stress is :math:`\\mathbf{S}_f = \\mathbf{F}^{-1} \\mathbf{P}_f = -p J \\mathbf{C}^{-1}`.
        
        $$
        R = \\int_{\\Omega_0} -p J \\mathbf{C}^{-1} : \\delta \\mathbf{E} \\, dX
        $$

    :param kinematics: The kinematics object containing F, J, C_inv, etc.
    :type kinematics: dolfin_mech.Kinematics
    :param function: The fluid pressure function :math:`p`.
    :type function: dolfin.Function or dolfin.Argument
    :param displacement: The displacement function (used for differentiation).
    :type displacement: dolfin.Function
    :param test: The test function for displacement (delta U).
    :type test: dolfin.TestFunction
    :param measure: The integration measure (dx).
    :type measure: dolfin.Measure
    :param formulation: The stress formulation to use ("PK1" or "PK2"). Defaults to "PK1".
    :type formulation: str
    """
    # adapted from operator hyperelasticity
    def __init__(self,
                kinematics,
                function,
                displacement,
                test,
                measure,
                formulation = "PK1"):

        self.measure = measure
        if formulation == "PK1":
            # Derivative of F with respect to displacement test function
            dF_test = dolfin.derivative(kinematics.F, displacement, test)
            # P_fluid = -p * J * F^(-T)
            # Residual = P_fluid : dF_test
            self.res_form = - dolfin.inner(function * kinematics.J *dolfin.inv(kinematics.F).T, dF_test) * self.measure
        elif formulation == "PK2":
            # Derivative of Green-Lagrange strain E with respect to displacement
            dE_test = dolfin.derivative(kinematics.E, displacement, test)
            self.res_form = - dolfin.inner(function * kinematics.J * kinematics.C_inv, dE_test) * self.measure
        else:
            raise ValueError(f"Unknown formulation: {formulation}. Choose 'PK1' or 'PK2'.")
