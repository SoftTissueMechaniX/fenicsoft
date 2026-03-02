"""Elasticity property calculations for ANR ROSALY.

This module provides functions to derive various mechanical properties and
elastic moduli required for finite element simulations.
"""


def get_longitudinal_modulus_young_poisson(young: float, nu: float) -> float:
	r"""Calculate the longitudinal modulus from Young's modulus and Poisson's ratio.

	The longitudinal modulus (:math:`M`), assuming E>0 and :math:`\nu \in [0,\,0.5]` is determined
	using the following formula:

	.. math::
	    M = \frac{E(1 - \nu)}{(1 + \nu)(1 - 2\nu)}

	Args:
	    young (float): Young's modulus (:math:`E`) of the material.
	    nu (float): Poisson's ratio (:math:`\nu`) of the material.

	Returns:
	    float: The calculated longitudinal modulus.

	Note:
	    This modulus, also known as the P-wave modulus, is used in
	    linear elasticity for constrained compression.

	"""
	return (young * (1 - nu)) / ((1 + nu) * (1 - 2 * nu))
