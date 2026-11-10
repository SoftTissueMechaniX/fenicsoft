r"""Time integration: load steps and the ``dolfin_mech`` time integrator.

:mod:`.decimated_time_integrator`: ``dolfin_mech`` time integrator with throttled XDMF output (per substep count
or simulated time), an optional early exit on a plateaued step (:func:`.is_subsol_stagnant`), selected XDMF fields
and logs on rank 0 only.

:mod:`.step`: load-step definition (duration, time increments, plateau floor, XDMF write period
:class:`.TimeInterval` or substep count) and :func:`.add_step` / :func:`.add_steps`, which register it on a
``dolfin_mech`` problem.

Note:
    Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
"""

from .decimated_time_integrator import (
	DecimatedTimeIntegrator,
	is_subsol_stagnant,
	should_write_at_call,
	step_has_ramp,
)
from .step import Step, TimeInterval, WritePeriod, add_step, add_steps, check_write_period

__all__ = [
	"DecimatedTimeIntegrator",
	"Step",
	"TimeInterval",
	"WritePeriod",
	"add_step",
	"add_steps",
	"check_write_period",
	"is_subsol_stagnant",
	"should_write_at_call",
	"step_has_ramp",
]
