# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            27-10-2026         #
# ----------------------------------- #

r"""Time inputs of the integrator in solve time :math:`\hat t = t/t_0`.

Steps (duration, ``dt`` bounds, plateau floor, write period) in s are divided by :math:`t_0`; a write period given
as a number of substeps is unchanged. Results are Python ``float``: ``dolfin_mech``'s
``TimeVaryingConstant.set_value`` ignores NumPy scalars, so a ``numpy.float64`` :math:`\Delta t` would leave every
``set_dt`` at 0.
"""

import dataclasses
from typing import TypeVar

from fenicsoft.integration import TimeInterval

from .characteristic_scales import CharacteristicScales

STEP_TIME_FIELDS: tuple[str, ...] = ("duration", "init_dt", "min_dt", "max_dt", "min_simu_seconds")
"""Time fields of a :class:`fenicsoft.integration.Step`; absent or ``None`` fields are left as they are."""

T_Step = TypeVar("T_Step")


def nondimensionalize_step(step: T_Step, scales: CharacteristicScales) -> T_Step:
	r"""``step`` in :math:`\hat t`: time fields (:data:`STEP_TIME_FIELDS`) and a :class:`TimeInterval` ``write_period``.

	Each is divided by :math:`t_0`, as ``float``. An ``int`` ``write_period`` (substeps) is unchanged.

	Args:
	    step: Frozen dataclass step, in s (:class:`fenicsoft.integration.Step` or a subclass; other fields, e.g.
	        ``activation`` of :class:`~fenicsoft.materials.cell.active.activation.ActivatedStep`, kept).
	    scales: :math:`t_0`.

	Returns:
	    A copy of ``step`` in :math:`\hat t`.
	"""
	values = {k: getattr(step, k) for k in STEP_TIME_FIELDS if getattr(step, k, None) is not None}
	scaled: dict[str, object] = {k: float(scales.nondimensionalize_time(v)) for k, v in values.items()}
	write_period = getattr(step, "write_period", None)
	if isinstance(write_period, TimeInterval):
		scaled["write_period"] = TimeInterval(float(scales.nondimensionalize_time(write_period.seconds)))
	return dataclasses.replace(step, **scaled)  # type: ignore[type-var]
