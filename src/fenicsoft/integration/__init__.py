"""Time-integration utilities: throttled XDMF output and an optional plateau early-exit.

This package wraps ``dolfin_mech.core.TimeIntegrator`` with two opt-in features that
``dolfin_mech`` itself does not provide -- see :mod:`.decimated_time_integrator`'s own module
docstring for the full rationale and worked examples:

* Write throttling: keep one XDMF field-solution frame out of every ``write_period`` converged
  substeps (or at least every ``TimeInterval.seconds`` of simulated time), instead of writing
  every substep unconditionally.
* An optional early exit once a step has physically plateaued (:attr:`Step.min_simu_seconds`,
  ``fenicsoft.io.Step``), so a long adaptive-time-stepping hold does not keep running once nothing
  is changing any further.

Note:
    Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
"""

from .decimated_time_integrator import DecimatedTimeIntegrator, TimeInterval, should_write_at_call

__all__ = [
	"DecimatedTimeIntegrator",
	"TimeInterval",
	"should_write_at_call",
]
