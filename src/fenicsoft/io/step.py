"""Step constructor."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Step:
	"""Temporal phases defining duration and time-step constraints.

	Attributes:
		duration (float): step duration.
		min_dt (float): minimal time step.
		init_dt (float): initial time step.
		max_dt (Optional[float]): Ceiling ``dolfin_mech.core.TimeIntegrator``'s own adaptive
			acceleration (``accel_coeff``, gated on ``n_iter <= n_iter_for_accel``) is allowed
			to grow ``dt`` towards. Defaults to ``None``, which leaves
			``dolfin_mech.core.step.Step``'s own default in place -- ``dt_max = dt_ini`` -- so
			every existing caller that does not pass this field keeps its exact prior behavior.
			That default is a silent trap, though: it makes acceleration a no-op (``dt`` is
			immediately clamped back down to ``init_dt`` the moment it tries to grow), which is
			easy to miss since nothing raises or warns about it. Pass an explicit value strictly
			greater than ``init_dt`` to let a long step actually speed up once convergence is
			comfortable.
		min_simu_seconds (Optional[float]): Floor, in simulated seconds elapsed since this step's
			own start, before a plateau-triggered early exit (see
			``fenicsoft.integration.DecimatedTimeIntegrator``'s own module docstring, section "Early exit on
			a plateaued step") is even considered for this step. Defaults to ``None``, which
			disables early-exit entirely for this step -- every existing caller that does not pass
			this field keeps its exact prior behavior (the step always runs all the way to its own
			``t_fin``, exactly as ``dolfin_mech.core.TimeIntegrator.integrate`` has always done).
			This field only reaches ``DecimatedTimeIntegrator.integrate`` once copied onto the
			actual ``dolfin_mech.core.step.Step`` instance this config produces --
			``dolfin_mech.problems.Problem.add_step`` itself has no ``min_simu_seconds`` parameter
			(it is not a ``dolfin_mech`` concept), so a demo script that wants this feature must set
			it as a plain post-construction attribute right after its own ``problem.add_step(...)``
			call, e.g. ``problem.steps[k_step].min_simu_seconds = step.min_simu_seconds`` -- see
			that integrator's own module docstring for the full wiring example and rationale.
	"""

	duration: float
	min_dt: float
	init_dt: float
	max_dt: Optional[float] = None
	min_simu_seconds: Optional[float] = None

	def __post_init__(self) -> None:
		"""Validate ``min_simu_seconds`` is strictly positive when provided.

		No other field is validated here (matching this class's own pre-existing convention: only
		``min_simu_seconds``, the field introduced alongside this validation, is checked).

		Raises:
			ValueError: If ``min_simu_seconds`` is given but not strictly positive.
		"""
		if self.min_simu_seconds is not None and self.min_simu_seconds <= 0:
			raise ValueError(f"min_simu_seconds must be strictly positive when given, got {self.min_simu_seconds}.")
