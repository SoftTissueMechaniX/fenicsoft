r"""Load-step definition and its registration on a ``dolfin_mech`` problem.

:func:`add_step` / :func:`add_steps` create the ``dolfin_mech`` step **and** copy the fields ``dolfin_mech`` does not
know (``min_simu_seconds``, ``write_period``), so no script copies them by hand.

Each step carries its own XDMF write period (as :class:`~fenicsoft.materials.cell.active.activation.ActivatedStep`
carries its own activation): no list matched to ``problem.steps`` by position, so adding, removing or reordering a
step cannot shift a period onto the wrong step.
"""

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union


@dataclass(frozen=True)
class TimeInterval:
	r"""Write period in simulated time: keep :math:`t` iff :math:`t - t_{last} \ge` ``seconds``.

	Attributes:
	    seconds: Minimum simulated time between two kept frames (> 0, solve units).
	"""

	seconds: float

	def __post_init__(self) -> None:
		r"""Validate ``seconds`` is strictly positive.

		Raises:
		    ValueError: If ``seconds`` is not strictly positive.
		"""
		if self.seconds <= 0:
			raise ValueError(f"TimeInterval.seconds must be strictly positive, got {self.seconds}.")


WritePeriod = Union[int, TimeInterval]
r"""XDMF write period of one step: ``int`` :math:`p \ge 1` (substeps) or :class:`TimeInterval` (simulated time)."""


def check_write_period(write_period: Any) -> None:
	r"""Check ``write_period`` is an ``int`` :math:`\ge 1` or a :class:`TimeInterval`.

	Args:
	    write_period: Candidate period.

	Raises:
	    TypeError: Neither an ``int`` (``bool`` excluded) nor a :class:`TimeInterval`.
	    ValueError: An ``int`` :math:`< 1`.
	"""
	if isinstance(write_period, TimeInterval):
		return
	if not isinstance(write_period, int) or isinstance(write_period, bool):
		raise TypeError(f"write_period must be an int or a TimeInterval, got {write_period!r}.")
	if write_period < 1:
		raise ValueError(f"write_period must be a positive integer, got {write_period}.")


@dataclass(frozen=True)
class Step:
	r"""Duration, time-step bounds and XDMF write period of one load step.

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
	    write_period: XDMF output decimation of this step (:class:`~fenicsoft.integration.DecimatedTimeIntegrator`):
	        ``int`` :math:`p` keeps one substep out of :math:`p` (for a ~constant ``dt``), :class:`TimeInterval`
	        keeps one frame at least every ``seconds`` of simulated time (for an adaptive ``dt``). Defaults to 1
	        (every substep). Not a ``dolfin_mech`` field: copied like ``min_simu_seconds``.
	"""

	duration: float
	min_dt: float
	init_dt: float
	max_dt: Optional[float] = None
	min_simu_seconds: Optional[float] = None
	write_period: WritePeriod = 1

	def __post_init__(self) -> None:
		r"""Validate ``min_simu_seconds`` (strictly positive when given) and ``write_period`` (other fields unchecked).

		Raises:
		    ValueError: ``min_simu_seconds`` given but not strictly positive, or integer ``write_period`` :math:`< 1`.
		    TypeError: ``write_period`` neither an ``int`` nor a :class:`TimeInterval`.
		"""
		if self.min_simu_seconds is not None and self.min_simu_seconds <= 0:
			raise ValueError(f"min_simu_seconds must be strictly positive when given, got {self.min_simu_seconds}.")
		check_write_period(self.write_period)


def add_step(problem: Any, step: Step) -> int:
	r"""Append ``step`` to ``problem.steps``, on :math:`[t_{ini}, t_{ini} + \Delta t]` (:math:`t_{ini}`: last end).

	``dolfin_mech``'s ``problem.add_step`` with ``Deltat``, ``dt_ini``, ``dt_min``, ``dt_max``; then
	``min_simu_seconds`` (``None`` included: plateau exit off) and ``write_period`` are set on the created step.

	Args:
	    problem: ``dolfin_mech`` problem.
	    step: Step, in the problem's time units (s, or :math:`t_0` if scaled).

	Returns:
	    Index :math:`k` of the new step in ``problem.steps``.
	"""
	k_step = problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt, dt_max=step.max_dt)
	problem.steps[k_step].min_simu_seconds = step.min_simu_seconds
	problem.steps[k_step].write_period = step.write_period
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
