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
a small proxy (:class:`_PeriodicXDMFFile`) that forwards a subset of calls and silently drops the
rest. Nothing about ``integrate``'s own solve/accel/decel loop is touched or re-implemented, so
this stays correct across upstream ``dolfin_mech`` changes as long as it keeps calling
``self.xdmf_file_sol.write(t)``/``self.xdmf_file_sol.close()`` -- a two-method contract that has
been stable across this library's own history -- plus reading ``self.step`` (already the
mechanism :class:`PeriodicTimeIntegrator` relies on to know which registered load step is
currently active: ``integrate`` sets it to ``problem.steps[k_step - 1]`` at the top of every
step's own substep loop, strictly before any write call made within that step) and ``self.step``'s
own ``t_fin`` (used only to detect a step's last converged substep, below).

``write_period`` can be given, per step, as either of two fundamentally different kinds of unit:

* A plain ``int`` -- keep one frame out of every ``write_period`` *converged substeps*. This is
  the natural choice for a step where ``dt`` is (or is expected to be) roughly constant across
  the whole step -- e.g. a step with no ``max_dt`` set at all (module docstring of
  ``fenicsoft.io.Step``: ``dt`` then never accelerates past ``init_dt``, so a fixed substep count
  really does correspond to a fixed amount of simulated time).
* A :class:`TimeInterval` -- keep one frame at least every ``TimeInterval.seconds`` of *simulated*
  time, regardless of how many (or how few) substeps that takes. This is the right choice for any
  step where ``dt`` itself is *not* held constant -- typically one under
  ``dolfin_mech.core.TimeIntegrator``'s own adaptive acceleration/deceleration -- where a fixed
  substep-count period corresponds to a different, and potentially wildly different, amount of
  simulated time depending on where in the accel/decel cycle a given substep happens to fall: a
  substep-count period of 100 with ``dt`` ranging from 30 s (start of the step) to 500 s (fully
  accelerated) keeps one frame roughly every 3000 s early on but roughly every 50000 s later --
  more than a 16x swing in the actual temporal resolution of the saved time series, for the exact
  same nominal "period". :class:`TimeInterval` fixes that by working in simulated seconds
  directly, independent of however many substeps ``dt`` acceleration/deceleration happens to take
  to cover that time.

Either kind of period can be given as a single value (applied uniformly to every registered load
step) or as a ``Sequence`` with exactly one entry per step (:attr:`dolfin_mech.problems.Problem.steps`,
in the same order) -- and the two kinds of period can be freely mixed across steps in the same
sequence: e.g. ``write_period=(1, TimeInterval(900.0))`` for a short, constant-``dt`` ramp kept in
full followed by a long, accelerating hold sampled every 900 simulated seconds. The decimation
*state* (call counter for an ``int`` period, last-written time for a :class:`TimeInterval`) is
tracked per proxy call and reset at every step boundary, so a step's own period always starts
counting fresh -- it is never phase-shifted by whatever state the previous step happened to leave
behind.

Whatever the applicable period (and whichever kind), a step's own *last* converged substep (``t``
matching ``self.step.t_fin``, the same comparison ``dolfin_mech.core.TimeIntegrator.integrate``
itself uses internally to know a step has finished) is always written, never decimated away.
Without this, a coarse period on a long hold could easily miss that step's own final state by
chance (neither an integer period's substep count nor a ``TimeInterval``'s elapsed-time count need
divide the step's own total exactly), which matters in practice: it is the one frame that shows
the state the *next* step (or the next stage, via ``cut_to_core_*.py``) actually continues from,
distinct from -- and in addition to -- the true end-of-run final state, which is always separately
available regardless of ``write_period`` via each demo's own ``checkpoint_solution``-style
checkpoint write (see the note below).

Note:
    The exact *final* converged state of every registered subsol is always available
    regardless of ``write_period``, via each demo's own ``checkpoint_solution``-style
    end-of-run checkpoint write (the actual input ``cut_to_core_*.py`` scripts read) -- that is
    a completely separate write path from the ``TimeIntegrator``'s own per-substep XDMF time
    series this module throttles, so a coarse ``write_period`` never risks losing the one frame
    that matters most for chaining stages together. The per-step "always write the step's own
    last substep" guarantee above is a *different*, complementary safeguard: it keeps every
    intermediate step's own end-of-step frame visible in the XDMF time series itself (for
    plotting/inspection), not just in that one separate checkpoint file.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import dolfin_mech

#: Absolute tolerance for matching a write call's own time against the currently active step's
#: ``t_fin``, to detect that step's last converged substep. Matches
#: ``dolfin_mech.core.TimeIntegrator.integrate``'s own internal ``dolfin.near(t, self.step.t_fin,
#: eps=1e-9)`` comparison exactly, so "this is the step's last substep" is decided by the same
#: criterion the integrator itself already uses -- not a separately tuned threshold.
_STEP_END_ABS_TOL = 1e-9


@dataclass(frozen=True)
class TimeInterval:
	"""A write period expressed in simulated seconds, rather than converged-substep count.

	Pass this (instead of a plain ``int``) wherever ``write_period`` is accepted, for any step
	where ``dt`` itself is not held (roughly) constant -- typically a step under
	``dolfin_mech.core.TimeIntegrator``'s own adaptive acceleration/deceleration (see
	``fenicsoft.io.Step.max_dt``). There, a fixed *substep-count* period corresponds to a
	different amount of *simulated* time depending on where in the accel/decel cycle a given
	substep falls; a fixed number of *simulated seconds* does not have that problem, whatever
	``dt`` happens to be doing at the time. See this module's own docstring for the full
	rationale and a worked numeric example.

	Attributes:
	    seconds (float): Minimum simulated-time gap, in seconds, between two kept frames. A
	        frame is still always kept regardless once it lands on the currently active step's
	        own last converged substep (see :class:`_PeriodicXDMFFile`).
	"""

	seconds: float

	def __post_init__(self) -> None:
		"""Validate ``seconds`` is strictly positive.

		Raises:
		    ValueError: If ``seconds`` is not strictly positive.
		"""
		if self.seconds <= 0:
			raise ValueError(f"TimeInterval.seconds must be strictly positive, got {self.seconds}.")


#: One step's own write period: either an int (substep-count-based) or a :class:`TimeInterval`
#: (simulated-time-based). See this module's own docstring for when to use which.
_StepPeriod = Union[int, TimeInterval]


def should_write_at_call(call_index: int, period: int) -> bool:
	"""Decide whether the ``call_index``-th call to a periodic writer should actually write.

	Dolfin-free, pure-integer logic for the substep-*count*-based case only (a
	:class:`TimeInterval` period is decided directly in :class:`_PeriodicXDMFFile.write`, by
	comparing elapsed simulated time instead), factored out here so it can be unit-tested with no
	FEniCS/``dolfin_mech`` install at all. Always keeps the very first call (``call_index == 1``:
	the initial :math:`t=0` frame, written by ``dolfin_mech.core.TimeIntegrator.__init__`` itself
	-- before :class:`PeriodicTimeIntegrator` even attaches its wrapper, so it is never subject to
	throttling in the first place, but this function still keeps it if ever called directly with
	``call_index=1``), then one call every ``period`` calls after that. This is purely the
	*periodic* decimation rule -- it knows nothing about a step's own last substep, which
	:class:`_PeriodicXDMFFile` enforces separately (see that class's own docstring).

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

	Applies a write period that is either uniform (a single ``int``/:class:`TimeInterval`, the
	same for every registered load step) or per-step (a ``Sequence``, one entry per step -- ints
	and :class:`TimeInterval` freely mixed -- in the same order as
	``time_integrator.problem.steps``) -- see this module's own docstring. Whichever period
	applies, this proxy additionally *always* forwards the call that lands on the currently
	active step's own last converged substep (``t`` matching ``step.t_fin`` within
	:data:`_STEP_END_ABS_TOL`), regardless of what the period-based decision would otherwise say
	-- so a coarse period can never silently drop a step's own final frame.

	The decimation state resets whenever the currently active step changes (detected by identity
	against ``time_integrator.problem.steps``): the substep counter resets to zero for an ``int``
	period, and the last-written time resets to "never" for a :class:`TimeInterval` period -- so
	each step's own period always starts counting fresh from its own first substep, never
	influenced by whatever state the previous step left behind.
	"""

	def __init__(
		self, xdmf_file: Any, write_period: Union[_StepPeriod, Sequence[_StepPeriod]], time_integrator: Any
	) -> None:
		"""Wrap an already-constructed XDMF file writer.

		Args:
		    xdmf_file (Any): The real writer (``TimeIntegrator.xdmf_file_sol``, already opened
		        and already holding its own initial :math:`t=0` write).
		    write_period (Union[_StepPeriod, Sequence[_StepPeriod]]): A single period applied to
		        every step, or one period per step (``len(time_integrator.problem.steps)``
		        entries, same order) -- each entry an ``int`` or a :class:`TimeInterval`.
		    time_integrator (Any): The owning integrator -- read-only, consulted to discover which
		        of ``problem.steps`` is currently active (``time_integrator.step``) and that
		        step's own ``t_fin``.
		"""
		self._xdmf_file = xdmf_file
		self._time_integrator = time_integrator
		n_steps = len(time_integrator.problem.steps)
		self._periods_by_step: List[_StepPeriod] = (
			[write_period] * n_steps if isinstance(write_period, (int, TimeInterval)) else list(write_period)
		)
		self._call_count = 0
		self._last_written_t: Optional[float] = None
		self._last_step_index: Optional[int] = None

	def _current_step_index(self) -> int:
		"""Position, by identity, of the currently active step within ``problem.steps``."""
		return self._time_integrator.problem.steps.index(self._time_integrator.step)

	def write(self, t: float) -> None:
		"""Forward to the wrapped file's own ``write``, throttled by the current step's own period.

		Always forwards regardless of the period when ``t`` is the currently active step's own
		last converged substep (module docstring).

		Args:
		    t (float): The current simulation time, forwarded unchanged whenever this call is
		        actually written through.
		"""
		step_index = self._current_step_index()
		if step_index != self._last_step_index:
			self._call_count = 0
			self._last_written_t = None
			self._last_step_index = step_index
		self._call_count += 1

		current_step = self._time_integrator.step
		is_last_substep_of_step = abs(t - current_step.t_fin) <= _STEP_END_ABS_TOL
		period = self._periods_by_step[step_index]

		if isinstance(period, TimeInterval):
			should_write = self._last_written_t is None or (t - self._last_written_t) >= period.seconds
		else:
			should_write = should_write_at_call(self._call_count, period)

		if is_last_substep_of_step or should_write:
			self._xdmf_file.write(t)
			self._last_written_t = t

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
	actually changed -- in the default case every substep, including trivially every step's own
	last one, is already kept, so :class:`_PeriodicXDMFFile` is not even constructed.

	Args:
	    *args (Any): Forwarded to ``dolfin_mech.core.TimeIntegrator.__init__``.
	    write_period (Union[_StepPeriod, Sequence[_StepPeriod]]): Either a single value -- an
	        ``int`` (keep one frame out of every ``write_period`` converged substeps, uniformly
	        for the whole run) or a :class:`TimeInterval` (keep one frame at least every
	        ``TimeInterval.seconds`` of simulated time, uniformly for the whole run) -- or a
	        ``Sequence`` with exactly one entry per registered load step (``problem.steps``, same
	        order), ints and :class:`TimeInterval` freely mixed, letting e.g. a constant-``dt``
	        step be kept by substep count while an accelerating/decelerating one is kept by
	        simulated time instead. Either way, a step's own last converged substep is always kept
	        regardless of the applicable period (see :class:`_PeriodicXDMFFile`, and this module's
	        own docstring for when to use which kind of period).
	    **kwargs (Any): Forwarded to ``dolfin_mech.core.TimeIntegrator.__init__``.

	Raises:
	    TypeError: If ``write_period`` is given as a sequence containing an entry that is
	        neither an ``int`` nor a :class:`TimeInterval`.
	    ValueError: If ``write_period`` is given as a sequence whose length does not match
	        ``len(problem.steps)``, or that contains a non-positive integer entry.
	"""

	def __init__(self, *args: Any, write_period: Union[_StepPeriod, Sequence[_StepPeriod]] = 1, **kwargs: Any) -> None:
		"""Build the base integrator, then wrap its XDMF file writer if throttling is requested."""
		super().__init__(*args, **kwargs)
		if not self.write_sol:
			return

		if isinstance(write_period, (int, TimeInterval)):
			if isinstance(write_period, int) and write_period <= 1:
				return
			self.xdmf_file_sol = _PeriodicXDMFFile(self.xdmf_file_sol, write_period, self)
			return

		# Annotated as List[Any] (not List[_StepPeriod]) deliberately: write_period's own type hint
		# is not enforced at runtime, so an untyped or dynamically-constructed caller can still pass
		# a sequence containing something other than an int/TimeInterval -- the isinstance checks
		# just below are real runtime validation of that, not a redundant static-type restatement.
		periods: List[Any] = list(write_period)
		n_steps = len(self.problem.steps)
		if len(periods) != n_steps:
			raise ValueError(
				f"write_period, given as a per-step sequence, must have exactly one entry per "
				f"registered load step (len(problem.steps)={n_steps}); got {len(periods)} entries."
			)
		if not all(isinstance(period, (int, TimeInterval)) for period in periods):
			raise TypeError(f"Every per-step write_period entry must be an int or a TimeInterval; got {periods}.")
		if any(isinstance(period, int) and period < 1 for period in periods):
			raise ValueError(f"Every per-step integer write_period entry must be a positive integer; got {periods}.")
		if any(isinstance(period, TimeInterval) or period > 1 for period in periods):
			self.xdmf_file_sol = _PeriodicXDMFFile(self.xdmf_file_sol, periods, self)
