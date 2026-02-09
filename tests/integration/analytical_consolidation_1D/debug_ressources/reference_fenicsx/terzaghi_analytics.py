# ------------------------------------#
# Author:        Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Fund:          ANR ROSALY           #
# Date:          18-12-2025           #
# ------------------------------------#


def analytical_pressure_terzaghi(position, load, time, material, dimensions, kmax):
	"""
	Docstring for analytical_pressure_terzaghi

	:param position: Description
	:param load: Description
	:param time: Description
	:param material: Description
	:param kmax: Description
	"""
	import numpy

	cv = get_consolidation_coefficient(material)
	x, *_ = position
	t, tstart = time
	length = dimensions["Length"]
	pression = 0
	for k in range(1, kmax):
		pression += (
			4
			/ numpy.pi
			* (-1) ** (k - 1)
			/ (2 * k - 1)
			* numpy.cos((2 * k - 1) * 0.5 * numpy.pi * ((length - x) / length))
			* numpy.exp(-((2 * k - 1) ** 2) * 0.25 * numpy.pi**2 * cv * (t - tstart) / length**2)
		)
	pl = load * pression
	return pl


def get_longitudinal_modulus(params):
	"""
	Docstring for get_longitudinal_modulus

	:param params: Description
	"""

	young, poisson, *_ = params
	return (young * (1 - poisson)) / ((1 + poisson) * (1 - 2 * poisson))


def get_consolidation_coefficient(params):
	"""
	Docstring for get_longitudinal_modulus

	:param params: Description
	"""

	young, poisson, permeability, viscosity, *_ = params
	longitudinal_modulus = get_longitudinal_modulus(params)
	return longitudinal_modulus * permeability / viscosity
