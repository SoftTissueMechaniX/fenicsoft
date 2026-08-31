"""Unit tests for the periodic-write XDMF throttling helpers.

What is tested here is the pure decimation logic (:func:`should_write_at_call`), the
:class:`TimeInterval` value type, the proxy that applies either kind of period
(:class:`_PeriodicXDMFFile`, uniform or per-step, ints and :class:`TimeInterval` freely mixed,
plus the "always keep a step's own last substep" guarantee), and
:class:`PeriodicTimeIntegrator.__init__`'s own write_period-to-proxy branching logic -- using a
trivial fake writer instead of a real ``dolfin_mech.core.xdmffile.XDMFFile``, and a trivial fake
time integrator instead of a real one.

``PeriodicTimeIntegrator`` itself subclasses ``dolfin_mech.core.TimeIntegrator``, whose own real
``__init__`` needs a genuine ``Problem``/``NonlinearSolver``/mesh -- out of scope here. Rather than
skipping ``PeriodicTimeIntegrator.__init__`` entirely, the tests below monkeypatch
``dolfin_mech.core.TimeIntegrator.__init__`` itself with a trivial stub that sets only the three
attributes ``PeriodicTimeIntegrator.__init__`` actually reads (``problem``, ``write_sol``,
``xdmf_file_sol``): enough to exercise every branch of its own logic (scalar vs. per-step
``write_period``, ints and :class:`TimeInterval` freely mixed, every ``ValueError``/``TypeError``
case, and the ``write_sol``-falsy early return) without any FEniCS/PETSc dependency, restored
automatically at the end of each test.
"""

from typing import Any

import dolfin_mech
import pytest

from fenicsoft.io.periodic_time_integrator import (
	PeriodicTimeIntegrator,
	TimeInterval,
	_PeriodicXDMFFile,
	should_write_at_call,
)


class _FakeXdmfFile:
	"""Minimal stand-in for ``dolfin_mech.core.xdmffile.XDMFFile``: records calls, writes nothing."""

	def __init__(self) -> None:
		"""Start with an empty call log."""
		self.written_times: list = []
		self.closed = False

	def write(self, t: float) -> None:
		"""Record the time this call was made with."""
		self.written_times.append(t)

	def close(self) -> None:
		"""Record that this file was closed."""
		self.closed = True


class _FakeStep:
	"""Minimal stand-in for ``dolfin_mech.core.step.Step``.

	Carries only ``t_fin``, read by :class:`_PeriodicXDMFFile` to detect a step's own last
	converged substep.
	"""

	def __init__(self, t_fin: float) -> None:
		"""Register this step's own final time."""
		self.t_fin = t_fin


class _FakeProblem:
	"""Minimal stand-in exposing only ``steps``, the fixed list ``_PeriodicXDMFFile`` indexes into."""

	def __init__(self, steps: list) -> None:
		"""Register the fixed, ordered list of step objects."""
		self.steps = steps


class _FakeTimeIntegrator:
	"""Minimal stand-in for the owning ``TimeIntegrator``.

	Exposes exactly what :class:`_PeriodicXDMFFile` reads: ``problem.steps`` (the fixed, ordered
	list of macro-step objects, indexed by identity) and ``step`` (whichever one is "current"),
	the latter settable between calls to simulate
	``dolfin_mech.core.TimeIntegrator.integrate``'s own step transitions.
	"""

	def __init__(self, steps: list) -> None:
		"""Register the fixed step list and start with the first one active."""
		self.problem = _FakeProblem(steps)
		self.step = steps[0]


def test_should_write_at_call_always_keeps_the_first_call() -> None:
	"""Call index 1 is always kept, regardless of period."""
	assert should_write_at_call(call_index=1, period=5) is True
	assert should_write_at_call(call_index=1, period=1) is True


def test_should_write_at_call_period_one_keeps_every_call() -> None:
	"""period=1 reproduces the base class's own behavior exactly: every call is kept."""
	assert [should_write_at_call(call_index=i, period=1) for i in range(1, 8)] == [True] * 7


def test_should_write_at_call_decimates_by_period() -> None:
	"""period=3 keeps calls 1, 4, 7, 10, ... -- one call index out of every three, plus the first."""
	kept = [i for i in range(1, 13) if should_write_at_call(call_index=i, period=3)]
	assert kept == [1, 4, 7, 10]


def test_should_write_at_call_rejects_non_positive_period() -> None:
	"""A period below 1 is meaningless (nothing would ever repeat) and must raise."""
	with pytest.raises(ValueError):
		should_write_at_call(call_index=1, period=0)


def test_time_interval_rejects_non_positive_seconds() -> None:
	"""seconds=0 or seconds<0 is meaningless (every call would qualify as "elapsed enough")."""
	with pytest.raises(ValueError):
		TimeInterval(seconds=0.0)
	with pytest.raises(ValueError):
		TimeInterval(seconds=-5.0)


def test_time_interval_accepts_strictly_positive_seconds() -> None:
	"""A strictly positive value is stored unchanged."""
	assert TimeInterval(seconds=900.0).seconds == 900.0


def test_periodic_xdmf_file_forwards_first_and_every_period_write() -> None:
	"""Keeps the first write and every period-th one after, on a single-step fake run.

	``t_fin`` is set far beyond every ``t`` used here, so the "always keep the step's own last
	substep" guarantee never fires -- this test isolates the pure periodic behavior.
	"""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0)])
	proxy = _PeriodicXDMFFile(fake_file, write_period=3, time_integrator=fake_integrator)

	for t in range(1, 11):  # 10 calls: t=1..10, mimicking 10 converged substeps.
		proxy.write(float(t))

	assert fake_file.written_times == [1.0, 4.0, 7.0, 10.0]


def test_periodic_xdmf_file_period_one_writes_every_call() -> None:
	"""period=1 forwards every call unchanged -- the no-throttling default."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0)])
	proxy = _PeriodicXDMFFile(fake_file, write_period=1, time_integrator=fake_integrator)

	for t in range(1, 4):
		proxy.write(float(t))

	assert fake_file.written_times == [1.0, 2.0, 3.0]


def test_periodic_xdmf_file_close_delegates_to_wrapped_file() -> None:
	"""close() closes the underlying (real) file, not just the proxy."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0)])
	proxy = _PeriodicXDMFFile(fake_file, write_period=5, time_integrator=fake_integrator)

	proxy.close()

	assert fake_file.closed is True


def test_periodic_xdmf_file_always_writes_the_last_substep_of_a_step_even_if_the_period_would_skip_it() -> None:
	"""A step's own last converged substep is always kept, even when the period alone would drop it.

	8 substeps at period=3 would naturally keep only call indices 1, 4, 7 -- call index 8 (the
	step's own last substep, t == t_fin) would otherwise be silently dropped.
	"""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=8.0)])
	proxy = _PeriodicXDMFFile(fake_file, write_period=3, time_integrator=fake_integrator)

	for t in range(1, 9):  # 8 calls: t=1..8, t=8.0 == t_fin.
		proxy.write(float(t))

	assert fake_file.written_times == [1.0, 4.0, 7.0, 8.0]


def test_periodic_xdmf_file_uses_current_steps_own_period_and_forces_each_steps_own_last_substep() -> None:
	"""Per-step periods apply correctly across a step boundary, each step's own last substep kept.

	Mimics this project's own ramp-then-hold demo pattern: a short step kept in full (period=1)
	followed by a longer step decimated by period=5, whose own last substep (call index 12, not
	naturally kept at period=5) must still be forced through.
	"""
	fake_file = _FakeXdmfFile()
	step_a = _FakeStep(t_fin=5.0)
	step_b = _FakeStep(t_fin=17.0)
	fake_integrator = _FakeTimeIntegrator([step_a, step_b])
	proxy = _PeriodicXDMFFile(fake_file, write_period=[1, 5], time_integrator=fake_integrator)

	for t in range(1, 6):  # step A: 5 substeps, period=1 -> every call kept.
		proxy.write(float(t))

	fake_integrator.step = step_b
	for t in range(6, 18):  # step B: 12 substeps (t=6..17), period=5.
		proxy.write(float(t))

	# Step A: [1, 2, 3, 4, 5] (all kept). Step B: naturally kept at its own call indices 1, 6, 11
	# (t=6, 11, 16); call index 12 (t=17, the step's own last substep) is forced through too.
	assert fake_file.written_times == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 11.0, 16.0, 17.0]


def test_periodic_xdmf_file_resets_call_count_at_step_boundary() -> None:
	"""Switching steps resets the decimation counter.

	Without the reset, a short step following a long one could inherit an arbitrary call-count
	phase and lose its own very first substep to the previous step's decimation cycle.
	"""
	fake_file = _FakeXdmfFile()
	step_a = _FakeStep(t_fin=3.0)
	step_b = _FakeStep(t_fin=6.0)
	fake_integrator = _FakeTimeIntegrator([step_a, step_b])
	proxy = _PeriodicXDMFFile(fake_file, write_period=[5, 5], time_integrator=fake_integrator)

	for t in range(1, 4):  # 3 calls in step A at period=5: call index 1 (t=1) kept by period,
		proxy.write(float(t))  # call index 3 (t=3) forced as step A's own last substep.
	fake_integrator.step = step_b
	for t in range(4, 7):  # 3 more calls, now step B: counter restarts, so t=4 is kept too.
		proxy.write(float(t))

	assert fake_file.written_times == [1.0, 3.0, 4.0, 6.0]


def test_periodic_xdmf_file_rejects_mismatched_per_step_length() -> None:
	"""A per-step sequence not matching ``problem.steps`` in length is a caller error, not silently truncated/padded."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1.0), _FakeStep(t_fin=2.0)])

	with pytest.raises(IndexError):
		proxy = _PeriodicXDMFFile(fake_file, write_period=[3], time_integrator=fake_integrator)
		fake_integrator.step = fake_integrator.problem.steps[1]
		proxy.write(2.0)


def test_periodic_xdmf_file_time_interval_decimates_by_elapsed_simulated_time_under_uneven_dt() -> None:
	"""A :class:`TimeInterval` period tracks elapsed *simulated* time, not call count.

	Proven here with a genuinely uneven sequence of ``dt`` values (30, 60, 110, 150, 30, 80, 40),
	mimicking a step under acceleration/deceleration where a substep-count period would be
	meaningless. Kept whenever at least 100 s have elapsed since the last kept frame, plus the
	step's own last substep (t=500, forced through even though only 40 s elapsed since the
	previous kept frame).
	"""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=500.0)])
	proxy = _PeriodicXDMFFile(fake_file, write_period=TimeInterval(100.0), time_integrator=fake_integrator)

	for t in (30.0, 90.0, 200.0, 350.0, 380.0, 460.0, 500.0):
		proxy.write(t)

	# t=30: first call, always kept. t=90: only 60s elapsed, skipped. t=200: 170s elapsed, kept.
	# t=350: 150s elapsed, kept. t=380: 30s elapsed, skipped. t=460: 110s elapsed, kept.
	# t=500: only 40s elapsed (would be skipped), but it is the step's own last substep -> forced.
	assert fake_file.written_times == [30.0, 200.0, 350.0, 460.0, 500.0]


def test_periodic_xdmf_file_mixes_int_and_time_interval_periods_across_steps() -> None:
	"""Ints and :class:`TimeInterval` freely mix in a per-step sequence, each with its own state.

	Step A (period=1, substep-count-based) keeps every call. Step B
	(period=``TimeInterval(50.0)``, simulated-time-based) decimates by elapsed time, resetting its
	own "last written" state fresh at the step boundary rather than inheriting anything from A.
	"""
	fake_file = _FakeXdmfFile()
	step_a = _FakeStep(t_fin=3.0)
	step_b = _FakeStep(t_fin=200.0)
	fake_integrator = _FakeTimeIntegrator([step_a, step_b])
	proxy = _PeriodicXDMFFile(fake_file, write_period=[1, TimeInterval(50.0)], time_integrator=fake_integrator)

	for t in (1.0, 2.0, 3.0):  # step A: period=1, every call kept.
		proxy.write(t)

	fake_integrator.step = step_b
	for t in (10.0, 40.0, 70.0, 120.0, 190.0, 200.0):  # step B: TimeInterval(50.0).
		proxy.write(t)

	# Step A: [1, 2, 3] (all kept). Step B: t=10 (first, kept), t=40 (30s elapsed, skipped),
	# t=70 (60s elapsed, kept), t=120 (50s elapsed, kept), t=190 (70s elapsed, kept),
	# t=200 (only 10s elapsed, but the step's own last substep -> forced).
	assert fake_file.written_times == [1.0, 2.0, 3.0, 10.0, 70.0, 120.0, 190.0, 200.0]


def _patch_base_time_integrator_init(
	monkeypatch: pytest.MonkeyPatch, xdmf_file: "_FakeXdmfFile", write_sol: bool = True
) -> None:
	"""Replace ``dolfin_mech.core.TimeIntegrator.__init__`` with a trivial stub, for this test only.

	See this module's own docstring for why: it lets :class:`PeriodicTimeIntegrator`'s own
	``__init__`` branching logic run for real, against a real ``dolfin_mech.core.TimeIntegrator``
	subclass, with no FEniCS/PETSc dependency. ``monkeypatch`` restores the real ``__init__``
	automatically once the test using it returns.

	Args:
	    monkeypatch (pytest.MonkeyPatch): The test's own fixture, doing the actual patch/restore.
	    xdmf_file (_FakeXdmfFile): The fake writer ``self.xdmf_file_sol`` is set to -- kept by the
	        caller so it can assert on ``written_times``/``closed`` even after
	        :class:`PeriodicTimeIntegrator` wraps it in a :class:`_PeriodicXDMFFile` proxy.
	    write_sol (bool): Value to set ``self.write_sol`` to (True unless a test needs to exercise
	        the "no XDMF output requested at all" early return).
	"""

	def fake_init(self: Any, problem: Any, **kwargs: Any) -> None:
		self.problem = problem
		self.write_sol = write_sol
		self.xdmf_file_sol = xdmf_file

	monkeypatch.setattr(dolfin_mech.core.TimeIntegrator, "__init__", fake_init)


def test_periodic_time_integrator_default_write_period_does_not_wrap(monkeypatch: pytest.MonkeyPatch) -> None:
	"""write_period=1 (the default) leaves the base class's own writer completely untouched."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=2.0)])

	integrator = PeriodicTimeIntegrator(problem=problem)

	assert integrator.xdmf_file_sol is fake_file


def test_periodic_time_integrator_scalar_period_above_one_throttles_writes(monkeypatch: pytest.MonkeyPatch) -> None:
	"""A uniform int write_period above 1 wraps the writer and throttles substep writes accordingly."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step = _FakeStep(t_fin=1000.0)
	problem = _FakeProblem([step])

	integrator = PeriodicTimeIntegrator(problem=problem, write_period=3)
	integrator.step = step
	for t in range(1, 8):
		integrator.xdmf_file_sol.write(float(t))

	assert fake_file.written_times == [1.0, 4.0, 7.0]


def test_periodic_time_integrator_scalar_time_interval_throttles_writes(monkeypatch: pytest.MonkeyPatch) -> None:
	"""A uniform :class:`TimeInterval` write_period wraps the writer and decimates by elapsed time.

	Unlike a scalar int, this always wraps regardless of the interval's value, since even a very
	short interval must still track elapsed time rather than call count.
	"""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step = _FakeStep(t_fin=500.0)
	problem = _FakeProblem([step])

	integrator = PeriodicTimeIntegrator(problem=problem, write_period=TimeInterval(100.0))
	integrator.step = step
	for t in (30.0, 90.0, 200.0, 350.0, 380.0, 460.0, 500.0):
		integrator.xdmf_file_sol.write(t)

	assert fake_file.written_times == [30.0, 200.0, 350.0, 460.0, 500.0]


def test_periodic_time_integrator_per_step_sequence_applies_ramp_then_plateau(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	"""A per-step write_period sequence reproduces this project's own ramp/plateau demo pattern.

	Also confirms the plateau's own last converged substep is forced through even though it does
	not land on a period=5 boundary -- the same guarantee :class:`_PeriodicXDMFFile` provides,
	now exercised through the real :class:`PeriodicTimeIntegrator` construction path.
	"""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step_ramp = _FakeStep(t_fin=5.0)
	step_hold = _FakeStep(t_fin=13.0)
	problem = _FakeProblem([step_ramp, step_hold])

	integrator = PeriodicTimeIntegrator(problem=problem, write_period=[1, 5])
	integrator.step = step_ramp
	for t in range(1, 6):  # ramp: 5 substeps, period=1 -> every call kept.
		integrator.xdmf_file_sol.write(float(t))
	integrator.step = step_hold
	for t in range(6, 14):  # hold: 8 substeps (t=6..13), period=5.
		integrator.xdmf_file_sol.write(float(t))

	# Ramp: all 5 kept. Hold: naturally kept at its own call indices 1, 6 (t=6, 11); call index 8
	# (t=13, the hold's own last substep) is forced through even though period=5 would skip it.
	assert fake_file.written_times == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 11.0, 13.0]


def test_periodic_time_integrator_per_step_sequence_mixes_int_and_time_interval(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	"""A per-step sequence may mix a substep-count ``int`` with a :class:`TimeInterval`.

	This is exactly the fix requested for a ramp (constant ``dt``, kept in full by substep count)
	followed by an accel/decel hold (kept by elapsed simulated time instead).
	"""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step_ramp = _FakeStep(t_fin=3.0)
	step_hold = _FakeStep(t_fin=200.0)
	problem = _FakeProblem([step_ramp, step_hold])

	integrator = PeriodicTimeIntegrator(problem=problem, write_period=[1, TimeInterval(50.0)])
	integrator.step = step_ramp
	for t in (1.0, 2.0, 3.0):
		integrator.xdmf_file_sol.write(t)
	integrator.step = step_hold
	for t in (10.0, 40.0, 70.0, 120.0, 190.0, 200.0):
		integrator.xdmf_file_sol.write(t)

	assert fake_file.written_times == [1.0, 2.0, 3.0, 10.0, 70.0, 120.0, 190.0, 200.0]


def test_periodic_time_integrator_per_step_sequence_all_ones_does_not_wrap(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	"""A per-step sequence with every entry equal to 1 needs no throttling, so the writer is left unwrapped."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0), _FakeStep(t_fin=2.0)])

	integrator = PeriodicTimeIntegrator(problem=problem, write_period=[1, 1])

	assert integrator.xdmf_file_sol is fake_file


def test_periodic_time_integrator_rejects_mismatched_per_step_length(monkeypatch: pytest.MonkeyPatch) -> None:
	"""A per-step sequence not matching len(problem.steps) is rejected with a clear ValueError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0), _FakeStep(t_fin=2.0)])

	with pytest.raises(ValueError, match="one entry per"):
		PeriodicTimeIntegrator(problem=problem, write_period=[1, 2, 3])


def test_periodic_time_integrator_rejects_non_positive_per_step_entry(monkeypatch: pytest.MonkeyPatch) -> None:
	"""A per-step sequence containing a non-positive integer entry is rejected with a clear ValueError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0), _FakeStep(t_fin=2.0)])

	with pytest.raises(ValueError, match="positive integer"):
		PeriodicTimeIntegrator(problem=problem, write_period=[1, 0])


def test_periodic_time_integrator_rejects_invalid_per_step_entry_type(monkeypatch: pytest.MonkeyPatch) -> None:
	"""A per-step sequence entry that is neither an int nor a TimeInterval is rejected with a clear TypeError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0), _FakeStep(t_fin=2.0)])

	with pytest.raises(TypeError, match="int or a TimeInterval"):
		PeriodicTimeIntegrator(problem=problem, write_period=[1, "every 100 seconds"])


def test_periodic_time_integrator_skips_wrapping_when_write_sol_is_falsy(monkeypatch: pytest.MonkeyPatch) -> None:
	"""No XDMF field-solution output at all (write_sol falsy) means nothing to throttle."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file, write_sol=False)
	problem = _FakeProblem([_FakeStep(t_fin=1.0)])

	integrator = PeriodicTimeIntegrator(problem=problem, write_period=50)

	assert integrator.xdmf_file_sol is fake_file
