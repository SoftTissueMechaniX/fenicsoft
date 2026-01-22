#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#
#

def get_longitudinal_modulus_young_poisson(E, nu):
    r"""Calculates the longitudinal modulus from Young's modulus and Poisson's ratio.

    The longitudinal modulus ($M$) is calculated using the following formula:

    .. math::

        M = \frac{E(1 - \nu)}{(1 + \nu)(1 - 2\nu)}

    Args:
        E: Young's modulus ($E$) of the material.
        nu: Poisson's ratio ($\nu$) of the material.

    Returns:
        The calculated longitudinal modulus.
    """
    return ( E * ( 1 - nu ) ) / ( ( 1 + nu ) * ( 1 - 2 * nu ) )