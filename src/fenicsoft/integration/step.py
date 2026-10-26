r"""Load-step definition."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Step:
	r"""Duration and time-step bounds of one load step.

	Attributes:
	    duration: Step duration.
	    min_dt: Minimal time step.
	    init_dt: Initial time step.
	    max_dt: Maximal time step reached by the adaptive acceleration. ``None`` keeps the ``dolfin_mech`` default
	        ``dt_max = dt_ini``, which silently disables acceleration: pass a value ``> init_dt`` to let ``dt`` grow.
	    min_simu_seconds: Simulated time after the step start before a plateau exit is checked
	        (:class:`~fenicsoft.integration.DecimatedTimeIntegrator`, module docstring). ``None`` disables it.
	        Not a ``dolfin_mech`` field: copy it on the ``dolfin_mech`` step after ``problem.add_step(...)``
	        (``problem.steps[k].min_simu_seconds = step.min_simu_seconds``).
	"""

	duration: float
	min_dt: float
	init_dt: float
	max_dt: Optional[float] = None
	min_simu_seconds: Optional[float] = None

	def __post_init__(self) -> None:
		r"""Validate ``min_simu_seconds`` is strictly positive when given (other fields are not checked).

		Raises:
		    ValueError: If ``min_simu_seconds`` is given but not strictly positive.
		"""
		if self.min_simu_seconds is not None and self.min_simu_seconds <= 0:
			raise ValueError(f"min_simu_seconds must be strictly positive when given, got {self.min_simu_seconds}.")
