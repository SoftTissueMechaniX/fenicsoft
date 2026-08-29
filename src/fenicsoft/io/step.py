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
	"""

	duration: float
	min_dt: float
	init_dt: float
	max_dt: Optional[float] = None
