r"""Load-step definition and its registration on a ``dolfin_mech`` problem.

:func:`add_step` / :func:`add_steps` create the ``dolfin_mech`` step **and** copy the fields ``dolfin_mech`` does not
know (``min_simu_seconds``), so no script copies them by hand.
"""

from dataclasses import dataclass
from typing import Any, Optional, Sequence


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
	        For held steps only: ignored on a step whose constraints or operators ramp a ``TimeVaryingConstant``,
	        and an exit leaves a time gap up to the planned :math:`t_{fin}`.
	        Not a ``dolfin_mech`` field: :func:`add_step` / :func:`add_steps` copy it on the ``dolfin_mech`` step.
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


def add_step(problem: Any, step: Step) -> int:
	r"""Append ``step`` to ``problem.steps``, on :math:`[t_{ini}, t_{ini} + \Delta t]` (:math:`t_{ini}`: last end).

	``dolfin_mech``'s ``problem.add_step`` with ``Deltat``, ``dt_ini``, ``dt_min``, ``dt_max``; then
	``min_simu_seconds`` is set on the created step (``None`` included: plateau exit off).

	Args:
	    problem: ``dolfin_mech`` problem.
	    step: Step, in the problem's time units (s, or :math:`t_0` if scaled).

	Returns:
	    Index :math:`k` of the new step in ``problem.steps``.
	"""
	k_step = problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt, dt_max=step.max_dt)
	problem.steps[k_step].min_simu_seconds = step.min_simu_seconds
	return k_step


def add_steps(problem: Any, steps: Sequence[Step]) -> list[int]:
	r"""Append every step in order (:func:`add_step`).

	Args:
	    problem: ``dolfin_mech`` problem.
	    steps: Steps, in the problem's time units.

	Returns:
	    Indices of the new steps in ``problem.steps``.
	"""
	return [add_step(problem, step) for step in steps]
