"""Step constructor."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
	"""Temporal phases defining duration and time-step constraints.

	Attributes:
		duration (float): step duration.
		min_dt (float): minimal time step.
		init_dt (float): initial time step.
	"""

	duration: float
	min_dt: float
	init_dt: float
