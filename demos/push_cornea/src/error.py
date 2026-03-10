"""Module file for the "push_cornea" demo that handles the error computation."""

import numpy
from pandas import DataFrame


def compute_error_from_interpolated_data(test: DataFrame, ref: DataFrame) -> float:
	r"""Helper function to compute the error between two data sets.

	Linearly interpolates when the two points are not on the same pressure.

	.. math::
		E = \sqrt{ \sum_i \left(d_{test} \left(p_{ref, i}\right) - d_{ref} \left(p_{ref, i}\right)\right)^2}


	Args:
		test (DataFrame): data to compare
		ref (DataFrame): data to be compared to

	Returns: The computed error.
	"""
	res = 0

	ref_pressure = ref["internal_pressure"]
	ref_displacement = ref["apex_displacement"]

	assert len(ref_pressure) == len(ref_displacement)

	size = len(ref_pressure)

	for pressure, displacement in zip(test["internal_pressure"], test["apex_displacement"]):
		i = 0
		while i < size:
			if pressure < ref_pressure[i]:
				break
			i += 1

		if i == 0 or i == size:
			continue

		ref_p_lo: float = ref_pressure[i - 1]
		ref_p_hi: float = ref_pressure[i]

		ref_d_lo: float = ref_displacement[i - 1]
		ref_d_hi: float = ref_displacement[i]

		h = (pressure - ref_p_lo) / (ref_p_hi - ref_p_lo)

		interp_displacement = (1 - h) * ref_d_lo + h * ref_d_hi

		res += (displacement - interp_displacement) ** 2

	return numpy.sqrt(res)
