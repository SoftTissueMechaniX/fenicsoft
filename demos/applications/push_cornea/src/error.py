r"""Error between simulated and experimental pressure--apex displacement curves."""

import numpy
from pandas import DataFrame


def compute_error_from_interpolated_data(test: DataFrame, ref: DataFrame) -> float:
	r"""Discrete :math:`L^2` error on the test pressures, the reference being linearly interpolated.

	.. math::
		E = \sqrt{\sum_i \big(d_{test}(p_i) - d_{ref}(p_i)\big)^2}

	Test points outside the reference pressure range are skipped.

	Args:
	    test: Simulated data (``internal_pressure``, ``apex_displacement``).
	    ref: Reference data, sorted by increasing pressure.

	Returns:
	    :math:`E`.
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
