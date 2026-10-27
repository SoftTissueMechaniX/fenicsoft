r"""Time integration: load steps and the ``dolfin_mech`` time integrator.

:mod:`.decimated_time_integrator`: ``dolfin_mech`` time integrator with throttled XDMF output (per substep count
or simulated time), an optional early exit on a plateaued step, selected XDMF fields and logs on rank 0 only.

:mod:`.step`: load-step definition (duration, time increments, plateau floor).

Note:
    Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
"""

from .decimated_time_integrator import DecimatedTimeIntegrator, TimeInterval, should_write_at_call
from .step import Step

__all__ = [
	"DecimatedTimeIntegrator",
	"Step",
	"TimeInterval",
	"should_write_at_call",
]
