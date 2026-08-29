"""Throttled-XDMF-output variant of ``dolfin_mech.core.TimeIntegrator``.

Why this exists: ``dolfin_mech.core.TimeIntegrator.integrate`` writes one XDMF/HDF5 frame
(``self.xdmf_file_sol.write(t)``) on *every* converged substep, unconditionally -- there is no
writing-period option anywhere in ``dolfin_mech`` itself (confirmed by reading
``dolfin_mech.core.timeintegrator.TimeIntegrator.integrate``'s own source directly: the write
call sits right inside the ``if solver_success:`` branch, with no periodicity check at all).
For a long adaptive-time-stepping hold at a conservative, non-accelerating ``dt`` (see
``fenicsoft.io.Step.max_dt``'s own docstring for why acceleration can silently fail to kick in),
that is one frame roughly every ``init_dt`` seconds of simulated time for the whole run --
thousands of frames, and a correspondingly huge results ``.xdmf``/``.h5`` pair.

Rather than patching ``dolfin_mech`` itself (a separate, pip-installed package), this module
throttles output one layer out: :class:`PeriodicTimeIntegrator` builds the exact same base
``TimeIntegrator``, then wraps *only* its XDMF field-solution writer (``self.xdmf_file_sol``) in
a small proxy that forwards every ``write_period``-th call and silently drops the rest. Nothing
about ``integrate``'s own solve/accel/decel loop is touched or re-implemented, so this stays
correct across upstream ``dolfin_mech`` changes as long as it keeps calling
``self.xdmf_file_sol.write(t)``/``self.xdmf_file_sol.close()`` -- a two-method contract that has
been stable across this library's own history.

Note:
    The exact *final* converged state of every registered subsol is always available
    regardless of ``write_period``, via each demo's own ``checkpoint_solution``-style
    end-of-run checkpoint write (the actual input ``cut_to_core_*.py`` scripts read) -- that is
    a completely separate write path from the ``TimeIntegrator``'s own per-substep XDMF time
    series this module throttles, so a coarse ``write_period`` never risks losing the one frame
    that matters most for chaining stages together.
"""

from typing import Any

import dolfin_mech


def should_write_at_call(call_index: int, period: int) -> bool:
	"""Decide whether the ``call_index``-th call to a periodic writer should actually write.

	Dolfin-free, pure-integer logic factored out of :class:`_PeriodicXDMFFile` so it can be
	unit-tested with no FEniCS/``dolfin_mech`` install at all. Always keeps the very first call
	(``call_index == 1``: the initial :math:`t=0` frame, written by
	``dolfin_mech.core.TimeIntegrator.__init__`` itself -- before :class:`PeriodicTimeIntegrator`
	even attaches its wrapper, so it is never subject to throttling in the first place, but this
	function still keeps it if ever called directly with ``call_index=1``), then one call every
	``period`` calls after that.

	Args:
	    call_index (int): 1-based count of calls made so far (the value *after* incrementing for
	        the current call).
	    period (int): Write every ``period``-th call. Must be a positive integer.

	Returns:
	    bool: True if this call should actually write.

	Raises:
	    ValueError: If ``period`` is not a positive integer.
	"""
	if period < 1:
		raise ValueError(f"period must be a positive integer, got {period}.")
	return call_index == 1 or (call_index - 1) % period == 0


class _PeriodicXDMFFile:
	"""Proxy around a ``dolfin_mech.core.xdmffile.XDMFFile``-like writer.

	Forwards every ``period``-th :meth:`write` call to the wrapped file and drops the rest,
	so a long adaptive-time-stepping run does not write one XDMF/HDF5 frame per converged
	substep. See this module's own docstring for why the throttling happens here (wrapping the
	file object ``TimeIntegrator`` already holds) rather than inside ``dolfin_mech`` itself.
	"""

	def __init__(self, xdmf_file: Any, period: int) -> None:
		"""Wrap an already-constructed XDMF file writer.

		Args:
		    xdmf_file (Any): The real writer (``TimeIntegrator.xdmf_file_sol``, already opened
		        and already holding its own initial :math:`t=0` write).
		    period (int): Write every ``period``-th call to :meth:`write` (see
		        :func:`should_write_at_call`).
		"""
		self._xdmf_file = xdmf_file
		self._period = period
		self._call_count = 0

	def write(self, t: float) -> None:
		"""Forward to the wrapped file's own ``write``, only every ``period``-th call.

		Args:
		    t (float): The current simulation time, forwarded unchanged whenever this call is
		        actually written through.
		"""
		self._call_count += 1
		if should_write_at_call(self._call_count, self._period):
			self._xdmf_file.write(t)

	def close(self) -> None:
		"""Close the wrapped file."""
		self._xdmf_file.close()


class PeriodicTimeIntegrator(dolfin_mech.core.TimeIntegrator):
	"""``dolfin_mech.core.TimeIntegrator`` with a throttled XDMF field-solution writer.

	Every constructor argument is forwarded unchanged to
	``dolfin_mech.core.TimeIntegrator.__init__`` -- the log file, ``.sta`` statistics table,
	QOI ``.dat`` file, and VTU/XML output (if enabled) are entirely unaffected; only the XDMF
	field-solution file (``write_sol``) is throttled. ``write_period=1`` (the default)
	reproduces the base class's own behavior exactly, so swapping
	``dolfin_mech.core.TimeIntegrator`` for this class is a no-op until ``write_period`` is
	actually raised above 1.

	Args:
	    *args (Any): Forwarded to ``dolfin_mech.core.TimeIntegrator.__init__``.
	    write_period (int): Keep one XDMF field-solution frame out of every ``write_period``
	        converged substeps (plus the very first, :math:`t=0` frame, always kept regardless).
	    **kwargs (Any): Forwarded to ``dolfin_mech.core.TimeIntegrator.__init__``.
	"""

	def __init__(self, *args: Any, write_period: int = 1, **kwargs: Any) -> None:
		"""Build the base integrator, then wrap its XDMF file writer if throttling is requested."""
		super().__init__(*args, **kwargs)
		if self.write_sol and write_period > 1:
			self.xdmf_file_sol = _PeriodicXDMFFile(self.xdmf_file_sol, write_period)
