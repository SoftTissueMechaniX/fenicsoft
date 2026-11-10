r"""Unit tests for :mod:`fenicsoft.integration.decimated_time_integrator`: XDMF write decimation and plateau exit.

``dolfin_mech.core.TimeIntegrator.__init__`` is monkeypatched with a minimal stub
(:func:`_patch_base_time_integrator_init`) or a fuller one (:func:`_patch_full_time_integrator_init`) so that
``__init__`` and ``integrate()`` run against plain-Python fakes, with no real problem, mesh or Newton solve.
"""

from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence, Tuple

import dolfin
import dolfin_mech
import pytest

import fenicsoft.integration
from fenicsoft.integration.decimated_time_integrator import (
	_DEFAULT_PLATEAU_RELATIVE_ERROR,  # type: ignore
	DecimatedTimeIntegrator,
	TimeInterval,
	_DecimatedXDMFFile,  # type: ignore
	is_subsol_stagnant,
	should_write_at_call,
	step_has_ramp,
)


class _FakeXdmfFile:
	r"""Fake XDMF writer: records written times and closing."""

	def __init__(self) -> None:
		r"""Start with an empty call log."""
		self.written_times: list[Any] = []
		self.closed = False

	def write(self, t: float) -> None:
		r"""Record ``t``."""
		self.written_times.append(t)

	def close(self) -> None:
		r"""Record that the file was closed."""
		self.closed = True


class _FakeStep:
	r"""Fake ``dolfin_mech.core.step.Step`` (plus ``min_simu_seconds``, ``write_period`` of ``integration.Step``)."""

	def __init__(
		self,
		t_fin: float,
		t_ini: float = 0.0,
		dt_ini: float = 1.0,
		dt_min: float = 1e-6,
		dt_max: Optional[float] = None,
		operators: Optional[list[Any]] = None,
		constraints: Optional[list[Any]] = None,
		min_simu_seconds: Optional[float] = None,
		write_period: Any = 1,
	) -> None:
		r"""Store the step timing bounds, operators, constraints and write period.

		Args:
		    t_fin: Final simulated time of the step.
		    t_ini: Initial simulated time.
		    dt_ini: Initial substep size.
		    dt_min: Lower bound of the adaptive ``dt``.
		    dt_max: Upper bound of the adaptive ``dt``; defaults to ``dt_ini`` (no acceleration headroom).
		    operators: Time-dependent operators (default empty).
		    constraints: Step constraints (default empty).
		    min_simu_seconds: Plateau-exit setting; None disables it.
		    write_period: XDMF write period (not validated, to test the integrator checks).
		"""
		self.t_fin = t_fin
		self.t_ini = t_ini
		self.dt_ini = dt_ini
		self.dt_min = dt_min
		self.dt_max = dt_max if dt_max is not None else dt_ini
		self.operators = operators if operators is not None else []
		self.constraints = constraints if constraints is not None else []
		self.min_simu_seconds = min_simu_seconds
		self.write_period = write_period


class _FakeVector(list[Any]):
	r"""Fake PETSc vector: a list, so ``.vector()[:] = ...`` mutates in place."""


class _FakeFunc:
	r"""Fake ``dolfin.Function`` exposing only ``.vector()``."""

	def __init__(self, values: list[Any]) -> None:
		r"""Wrap ``values`` in one :class:`_FakeVector`."""
		self._vector = _FakeVector(values)

	def vector(self) -> "_FakeVector":
		r"""Return the same vector object on every call."""
		return self._vector


class _FakeInelasticBehavior:
	r"""Fake internal inelastic behavior: records updates and restores."""

	def __init__(self) -> None:
		r"""Start with empty call logs."""
		self.updated_at: list[Any] = []
		self.restored = 0

	def update_internal_variables_at_t(self, t: float) -> None:
		r"""Record ``t``."""
		self.updated_at.append(t)

	def restore_old_value(self) -> None:
		r"""Count a restore (failed substep)."""
		self.restored += 1


class _FakeConstraint:
	r"""Fake step constraint: records set values and restores."""

	def __init__(self) -> None:
		r"""Start with empty call logs."""
		self.set_at: list[Any] = []
		self.restored = 0

	def set_value_at_t_step(self, t_step: float) -> None:
		r"""Record ``t_step``."""
		self.set_at.append(t_step)

	def restore_old_value(self) -> None:
		r"""Count a restore (failed substep)."""
		self.restored += 1


class _FakeSolver:
	r"""Fake ``NonlinearSolver`` returning scripted ``(success, n_iter)`` outcomes."""

	def __init__(self, outcomes: Sequence[Tuple[bool, int]]) -> None:
		r"""Store the outcome script; its last entry repeats once exhausted.

		Args:
		    outcomes: One ``(success, n_iter)`` pair per ``solve`` call.
		"""
		self._outcomes = list(outcomes)
		self._n_calls = 0
		self.constraints: list[Any] = []

	def solve(self, k_step: int, k_t: int, dt: float, t: float) -> Tuple[bool, int]:
		r"""Return the next scripted outcome."""
		index = min(self._n_calls, len(self._outcomes) - 1)
		self._n_calls += 1
		return self._outcomes[index]


class _FakePrinter:
	r"""Fake ``Printer``: tracks depth and records ``print_str`` messages."""

	def __init__(self) -> None:
		r"""Start at depth 0 with no messages."""
		self.depth = 0
		self.messages: list[Any] = []

	def inc(self) -> None:
		r"""Increase the depth."""
		self.depth += 1

	def dec(self) -> None:
		r"""Decrease the depth."""
		self.depth -= 1

	def print_var(self, name: str, value: Any, *args: Any, **kwargs: Any) -> None:
		r"""No-op."""

	def print_str(self, text: str) -> None:
		r"""Record ``text``."""
		self.messages.append(text)


class _FakeTablePrinter:
	r"""Fake ``TablePrinter``: records every row."""

	def __init__(self) -> None:
		r"""Start with no rows."""
		self.rows: list[Any] = []

	def write_line(self, row: list[Any]) -> None:
		r"""Record a ``[k_step, k_t, dt, t, t_step, n_iter, success]`` row."""
		self.rows.append(row)


class _FakeProblem:
	r"""Fake problem exposing what ``DecimatedTimeIntegrator`` reads on ``self.problem``.

	Tests keep ``len(subsols) <= 1`` so that ``dolfin.assign`` is not reached, except the one that monkeypatches it.
	"""

	def __init__(
		self,
		steps: list[Any],
		subsols: Optional[list[Any]] = None,
		constraints: Optional[list[Any]] = None,
		inelastic_behaviors_internal: Optional[list[Any]] = None,
		qois: Optional[list[Any]] = None,
		sol_func: Optional["_FakeFunc"] = None,
		sol_old_func: Optional["_FakeFunc"] = None,
	) -> None:
		r"""Store the steps and collaborators; all optional ones default to empty or trivial."""
		self.steps = steps
		self.subsols = subsols if subsols is not None else []
		self.constraints = constraints if constraints is not None else []
		self.inelastic_behaviors_internal = (
			inelastic_behaviors_internal if inelastic_behaviors_internal is not None else []
		)
		self.qois = qois if qois is not None else []
		self.sol_func = sol_func if sol_func is not None else _FakeFunc([0.0])
		self.sol_old_func = sol_old_func if sol_old_func is not None else _FakeFunc([0.0])

	def set_variational_formulation(self, k_step: int) -> None:
		r"""No-op."""

	def update_fois(self) -> None:
		r"""No-op."""

	def update_qois(self, dt: float, k_step: int) -> None:
		r"""No-op (tests use ``write_qois=False``)."""

	def get_subsols_func_old_lst(self) -> list[Any]:
		r"""Return the subsol placeholders."""
		return list(self.subsols)

	def get_subsols_func_lst(self) -> list[Any]:
		r"""Return the subsol placeholders."""
		return list(self.subsols)


class _FakeTimeIntegrator:
	r"""Fake owner of :class:`_DecimatedXDMFFile`: ``problem.steps`` and a settable current ``step``."""

	def __init__(self, steps: list[Any]) -> None:
		r"""Store the steps; the first one is current."""
		self.problem = _FakeProblem(steps)
		self.step = steps[0]


def test_should_write_at_call_always_keeps_the_first_call() -> None:
	r"""Call 1 is always kept."""
	assert should_write_at_call(call_index=1, period=5) is True
	assert should_write_at_call(call_index=1, period=1) is True


def test_should_write_at_call_period_one_keeps_every_call() -> None:
	r"""Period = 1 keeps every call."""
	assert [should_write_at_call(call_index=i, period=1) for i in range(1, 8)] == [True] * 7


def test_should_write_at_call_decimates_by_period() -> None:
	r"""Period = 3 keeps calls 1, 4, 7, 10."""
	kept = [i for i in range(1, 13) if should_write_at_call(call_index=i, period=3)]
	assert kept == [1, 4, 7, 10]


def test_should_write_at_call_rejects_non_positive_period() -> None:
	r"""Period = 0 raises ValueError."""
	with pytest.raises(ValueError):
		should_write_at_call(call_index=1, period=0)


def test_time_interval_rejects_non_positive_seconds() -> None:
	r"""TimeInterval with seconds <= 0 raises ValueError."""
	with pytest.raises(ValueError):
		TimeInterval(seconds=0.0)
	with pytest.raises(ValueError):
		TimeInterval(seconds=-5.0)


def test_time_interval_accepts_strictly_positive_seconds() -> None:
	r"""A positive TimeInterval is stored unchanged."""
	assert TimeInterval(seconds=900.0).seconds == 900.0


def test_periodic_xdmf_file_forwards_first_and_every_period_write() -> None:
	r"""Period = 3 over t = 1..10 writes 1, 4, 7, 10."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0, write_period=3)])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	for t in range(1, 11):  # 10 calls: t=1..10, mimicking 10 converged substeps.
		proxy.write(float(t))

	assert fake_file.written_times == [1.0, 4.0, 7.0, 10.0]


def test_periodic_xdmf_file_period_one_writes_every_call() -> None:
	r"""Period = 1 writes every call."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0, write_period=1)])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	for t in range(1, 4):
		proxy.write(float(t))

	assert fake_file.written_times == [1.0, 2.0, 3.0]


def test_periodic_xdmf_file_close_delegates_to_wrapped_file() -> None:
	r"""close() closes the wrapped file."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0, write_period=5)])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	proxy.close()

	assert fake_file.closed is True


def test_periodic_xdmf_file_always_writes_the_last_substep_of_a_step_even_if_the_period_would_skip_it() -> None:
	r"""The last substep of a step (t = t_fin) is written even off-period: 1, 4, 7, 8."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=8.0, write_period=3)])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	for t in range(1, 9):  # 8 calls: t=1..8, t=8.0 == t_fin.
		proxy.write(float(t))

	assert fake_file.written_times == [1.0, 4.0, 7.0, 8.0]


def test_periodic_xdmf_file_uses_current_steps_own_period_and_forces_each_steps_own_last_substep() -> None:
	r"""Step periods 1 then 5 apply per step and each step's last substep is written."""
	fake_file = _FakeXdmfFile()
	step_a = _FakeStep(t_fin=5.0, write_period=1)
	step_b = _FakeStep(t_fin=17.0, write_period=5)
	fake_integrator = _FakeTimeIntegrator([step_a, step_b])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	for t in range(1, 6):  # step A: 5 substeps, period=1 -> every call kept.
		proxy.write(float(t))

	fake_integrator.step = step_b
	for t in range(6, 18):  # step B: 12 substeps (t=6..17), period=5.
		proxy.write(float(t))

	# Step A: [1, 2, 3, 4, 5] (all kept). Step B: naturally kept at its own call indices 1, 6, 11
	# (t=6, 11, 16); call index 12 (t=17, the step's own last substep) is forced through too.
	assert fake_file.written_times == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 11.0, 16.0, 17.0]


def test_periodic_xdmf_file_resets_call_count_at_step_boundary() -> None:
	r"""The call counter restarts at a step change, so the new step's first substep is written."""
	fake_file = _FakeXdmfFile()
	step_a = _FakeStep(t_fin=3.0, write_period=5)
	step_b = _FakeStep(t_fin=6.0, write_period=5)
	fake_integrator = _FakeTimeIntegrator([step_a, step_b])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	for t in range(1, 4):  # 3 calls in step A at period=5: call index 1 (t=1) kept by period,
		proxy.write(float(t))  # call index 3 (t=3) forced as step A's own last substep.
	fake_integrator.step = step_b
	for t in range(4, 7):  # 3 more calls, now step B: counter restarts, so t=4 is kept too.
		proxy.write(float(t))

	assert fake_file.written_times == [1.0, 3.0, 4.0, 6.0]


def test_periodic_xdmf_file_step_without_write_period_keeps_every_substep() -> None:
	r"""A ``dolfin_mech`` step without ``write_period`` (``problem.add_step``) keeps every substep (period 1)."""
	fake_file = _FakeXdmfFile()
	step_a = _FakeStep(t_fin=2.0, write_period=5)
	step_b = SimpleNamespace(t_ini=2.0, t_fin=100.0)
	fake_integrator = _FakeTimeIntegrator([step_a, step_b])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	proxy.write(1.0)
	proxy.write(2.0)
	fake_integrator.step = step_b
	for t in (3.0, 4.0, 5.0):
		proxy.write(t)

	assert fake_file.written_times == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_periodic_xdmf_file_period_follows_its_step_when_steps_are_reordered() -> None:
	r"""Swapping two steps swaps their periods: each period stays on its own step (no position matching)."""
	written: list[Any] = []
	for order in ((0, 1), (1, 0)):
		fake_file = _FakeXdmfFile()
		steps = [_FakeStep(t_fin=1000.0, write_period=1), _FakeStep(t_fin=1000.0, write_period=3)]
		fake_integrator = _FakeTimeIntegrator([steps[k] for k in order])
		fake_integrator.step = steps[1]  # the period-3 step, wherever it sits in problem.steps.
		proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)
		for t in range(1, 8):
			proxy.write(float(t))
		written.append(fake_file.written_times)

	assert written[0] == written[1] == [1.0, 4.0, 7.0]


def test_periodic_xdmf_file_time_interval_decimates_by_elapsed_simulated_time_under_uneven_dt() -> None:
	r"""TimeInterval(100) writes when >= 100 s elapsed since the last write, under uneven dt, plus t_fin."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=500.0, write_period=TimeInterval(100.0))])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	for t in (30.0, 90.0, 200.0, 350.0, 380.0, 460.0, 500.0):
		proxy.write(t)

	# t=30: first call, always kept. t=90: only 60s elapsed, skipped. t=200: 170s elapsed, kept.
	# t=350: 150s elapsed, kept. t=380: 30s elapsed, skipped. t=460: 110s elapsed, kept.
	# t=500: only 40s elapsed (would be skipped), but it is the step's own last substep -> forced.
	assert fake_file.written_times == [30.0, 200.0, 350.0, 460.0, 500.0]


def test_periodic_xdmf_file_mixes_int_and_time_interval_periods_across_steps() -> None:
	r"""Step periods 1 then TimeInterval(50) mix, each step starting from fresh state."""
	fake_file = _FakeXdmfFile()
	step_a = _FakeStep(t_fin=3.0, write_period=1)
	step_b = _FakeStep(t_fin=200.0, write_period=TimeInterval(50.0))
	fake_integrator = _FakeTimeIntegrator([step_a, step_b])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	for t in (1.0, 2.0, 3.0):  # step A: period=1, every call kept.
		proxy.write(t)

	fake_integrator.step = step_b
	for t in (10.0, 40.0, 70.0, 120.0, 190.0, 200.0):  # step B: TimeInterval(50.0).
		proxy.write(t)

	# Step A: [1, 2, 3] (all kept). Step B: t=10 (first, kept), t=40 (30s elapsed, skipped),
	# t=70 (60s elapsed, kept), t=120 (50s elapsed, kept), t=190 (70s elapsed, kept),
	# t=200 (only 10s elapsed, but the step's own last substep -> forced).
	assert fake_file.written_times == [1.0, 2.0, 3.0, 10.0, 70.0, 120.0, 190.0, 200.0]


def test_periodic_xdmf_file_force_writes_through_even_when_the_period_would_skip_it() -> None:
	r"""``force=True`` writes an off-period substep."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0, write_period=5)])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	proxy.write(1.0)  # call index 1: kept anyway (always-keep-first-call rule).
	proxy.write(2.0, force=True)  # call index 2: period alone would skip this -- forced through.
	proxy.write(3.0)  # call index 3: period alone skips this, and it is not forced -- dropped.

	assert fake_file.written_times == [1.0, 2.0]


def test_periodic_xdmf_file_force_defaults_to_false_preserving_prior_signature() -> None:
	r"""Without ``force``, off-period substeps are skipped."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0, write_period=5)])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	proxy.write(1.0)
	proxy.write(2.0)

	assert fake_file.written_times == [1.0]


def test_periodic_xdmf_file_force_at_an_already_written_t_is_a_harmless_no_op() -> None:
	r"""``force=True`` at an already written t does not duplicate the frame."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0, write_period=1)])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	proxy.write(5.0)  # ordinary write (period=1 keeps every call).
	proxy.write(5.0, force=True)  # same t again, forced -- must not duplicate.

	assert fake_file.written_times == [5.0]


def test_periodic_xdmf_file_force_at_a_new_t_after_an_already_written_one_still_writes() -> None:
	r"""Forced writes are deduplicated only for an exact repeat of t."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1000.0, write_period=5)])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	proxy.write(1.0)  # call index 1: always kept.
	proxy.write(2.0, force=True)  # a genuinely new t, forced -- must go through.
	proxy.write(2.0, force=True)  # exact repeat of the previous t -- must be suppressed.

	assert fake_file.written_times == [1.0, 2.0]


def test_periodic_xdmf_file_force_at_previous_step_end_after_step_change_is_a_no_op() -> None:
	r"""Failure on the first substep of a step: forcing :math:`t_{ini}` (= previous :math:`t_{fin}`) writes nothing."""
	fake_file = _FakeXdmfFile()
	step_a, step_b = _FakeStep(t_fin=2.0, write_period=1), _FakeStep(t_fin=5.0, write_period=3)
	fake_integrator = _FakeTimeIntegrator([step_a, step_b])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	proxy.write(1.0)
	proxy.write(2.0)  # step A end.
	fake_integrator.step = step_b
	proxy.write(2.0, force=True)  # dt < dt_min in step B: last converged state = step A end, already written.

	assert fake_file.written_times == [1.0, 2.0]


def test_periodic_xdmf_file_force_at_initial_time_is_a_no_op() -> None:
	r"""The wrapped file already holds :math:`t = 0`: forcing it again writes nothing."""
	fake_file = _FakeXdmfFile()
	fake_integrator = _FakeTimeIntegrator([_FakeStep(t_fin=1.0, write_period=TimeInterval(0.5))])
	proxy = _DecimatedXDMFFile(fake_file, time_integrator=fake_integrator)

	proxy.write(0.0, force=True)

	assert fake_file.written_times == []


def _patch_base_time_integrator_init(
	monkeypatch: pytest.MonkeyPatch, xdmf_file: "_FakeXdmfFile", write_sol: bool = True
) -> None:
	r"""Replace ``TimeIntegrator.__init__`` by a stub setting ``problem``, ``write_sol``, ``xdmf_file_sol``.

	Args:
	    monkeypatch: Pytest fixture (restores the real ``__init__`` after the test).
	    xdmf_file: Fake writer assigned to ``xdmf_file_sol``.
	    write_sol: Value of ``write_sol``.
	"""

	def fake_init(self: Any, problem: Any, **kwargs: Any) -> None:
		self.problem = problem
		self.write_sol = write_sol
		self.xdmf_file_sol = xdmf_file

	monkeypatch.setattr(dolfin_mech.core.TimeIntegrator, "__init__", fake_init)


def _patch_full_time_integrator_init(
	monkeypatch: pytest.MonkeyPatch,
	xdmf_file: "_FakeXdmfFile",
	solver: "_FakeSolver",
	parameters: Optional[Dict[str, Any]] = None,
	write_sol: bool = True,
) -> None:
	r"""Replace ``TimeIntegrator.__init__`` by a stub setting every attribute ``integrate()`` reads.

	``write_qois`` is False; with ``write_sol`` the VTU/XML writers are off and ``xdmf_file_sol`` is set.

	Args:
	    monkeypatch: Pytest fixture (restores the real ``__init__`` after the test).
	    xdmf_file: Fake writer assigned to ``xdmf_file_sol`` when ``write_sol`` is True.
	    solver: Scripted fake solver.
	    parameters: ``n_iter_for_accel``/``n_iter_for_decel``/``accel_coeff``/``decel_coeff`` (defaults 4, 16, 2, 2).
	    write_sol: Value of ``write_sol``.
	"""
	resolved_parameters = parameters if parameters is not None else {}

	def fake_init(self: Any, problem: Any, **_kwargs: Any) -> None:
		self.problem = problem
		self.solver = solver
		self.solver.constraints = []

		self.n_iter_for_accel = resolved_parameters.get("n_iter_for_accel", 4)
		self.n_iter_for_decel = resolved_parameters.get("n_iter_for_decel", 16)
		self.accel_coeff = resolved_parameters.get("accel_coeff", 2)
		self.decel_coeff = resolved_parameters.get("decel_coeff", 2)

		self.printer = _FakePrinter()
		self.table_printer = _FakeTablePrinter()
		self.write_qois = False

		self.write_sol = bool(write_sol)
		if self.write_sol:
			self.xdmf_file_sol = xdmf_file
			self.write_vtus = False
			self.write_vtus_with_preserved_connectivity = False
			self.write_xmls = False

	monkeypatch.setattr(dolfin_mech.core.TimeIntegrator, "__init__", fake_init)


def test_decimated_time_integrator_default_write_period_does_not_wrap(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""The default step write_period = 1 leaves the writer unwrapped."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=2.0)])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.xdmf_file_sol is fake_file


def test_decimated_time_integrator_scalar_period_above_one_throttles_writes(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Step write_period = 3 wraps the writer and writes 1, 4, 7."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step = _FakeStep(t_fin=1000.0, write_period=3)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)
	integrator.step = step
	for t in range(1, 8):
		integrator.xdmf_file_sol.write(float(t))

	assert fake_file.written_times == [1.0, 4.0, 7.0]


def test_decimated_time_integrator_scalar_time_interval_throttles_writes(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""A TimeInterval step write_period wraps the writer and decimates by elapsed time."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step = _FakeStep(t_fin=500.0, write_period=TimeInterval(100.0))
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)
	integrator.step = step
	for t in (30.0, 90.0, 200.0, 350.0, 380.0, 460.0, 500.0):
		integrator.xdmf_file_sol.write(t)

	assert fake_file.written_times == [30.0, 200.0, 350.0, 460.0, 500.0]


def test_decimated_time_integrator_per_step_sequence_applies_ramp_then_plateau(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""Step write_period 1 (ramp) then 5 (hold) keeps the whole ramp and the hold at 6, 11 plus its last 13."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step_ramp = _FakeStep(t_fin=5.0, write_period=1)
	step_hold = _FakeStep(t_fin=13.0, write_period=5)
	problem = _FakeProblem([step_ramp, step_hold])

	integrator = DecimatedTimeIntegrator(problem=problem)
	integrator.step = step_ramp
	for t in range(1, 6):  # ramp: 5 substeps, period=1 -> every call kept.
		integrator.xdmf_file_sol.write(float(t))
	integrator.step = step_hold
	for t in range(6, 14):  # hold: 8 substeps (t=6..13), period=5.
		integrator.xdmf_file_sol.write(float(t))

	# Ramp: all 5 kept. Hold: naturally kept at its own call indices 1, 6 (t=6, 11); call index 8
	# (t=13, the hold's own last substep) is forced through even though period=5 would skip it.
	assert fake_file.written_times == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 11.0, 13.0]


def test_decimated_time_integrator_per_step_sequence_mixes_int_and_time_interval(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""Step write_period 1 then TimeInterval(50) keeps the ramp by count and the hold by elapsed time."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step_ramp = _FakeStep(t_fin=3.0, write_period=1)
	step_hold = _FakeStep(t_fin=200.0, write_period=TimeInterval(50.0))
	problem = _FakeProblem([step_ramp, step_hold])

	integrator = DecimatedTimeIntegrator(problem=problem)
	integrator.step = step_ramp
	for t in (1.0, 2.0, 3.0):
		integrator.xdmf_file_sol.write(t)
	integrator.step = step_hold
	for t in (10.0, 40.0, 70.0, 120.0, 190.0, 200.0):
		integrator.xdmf_file_sol.write(t)

	assert fake_file.written_times == [1.0, 2.0, 3.0, 10.0, 70.0, 120.0, 190.0, 200.0]


def test_decimated_time_integrator_per_step_sequence_all_ones_does_not_wrap(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""Step write_periods 1 and 1 leave the writer unwrapped."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0, write_period=1), _FakeStep(t_fin=2.0, write_period=1)])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.xdmf_file_sol is fake_file


def test_decimated_time_integrator_rejects_write_period_argument(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""``write_period`` passed to the integrator raises TypeError: it is set on each step."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0)])

	with pytest.raises(TypeError, match="set it on each step"):
		DecimatedTimeIntegrator(problem=problem, write_period=3)


def test_decimated_time_integrator_rejects_non_positive_per_step_entry(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""A step with a non-positive int write_period (set by hand on a ``dolfin_mech`` step) raises ValueError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0, write_period=1), _FakeStep(t_fin=2.0, write_period=0)])

	with pytest.raises(ValueError, match="positive integer"):
		DecimatedTimeIntegrator(problem=problem)


@pytest.mark.parametrize("write_sol", [True, False])
def test_decimated_time_integrator_rejects_non_positive_scalar_period(
	monkeypatch: pytest.MonkeyPatch, write_sol: bool
) -> None:
	r"""A step ``write_period`` = 0 raises ValueError, with or without XDMF output."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file, write_sol=write_sol)
	problem = _FakeProblem([_FakeStep(t_fin=1.0, write_period=0)])

	with pytest.raises(ValueError, match="positive integer"):
		DecimatedTimeIntegrator(problem=problem)


def test_decimated_time_integrator_rejects_invalid_per_step_entry_type(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""A step write_period neither int nor TimeInterval raises TypeError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0), _FakeStep(t_fin=2.0, write_period="every 100 seconds")])

	with pytest.raises(TypeError, match="int or a TimeInterval"):
		DecimatedTimeIntegrator(problem=problem)


def test_decimated_time_integrator_skips_wrapping_when_write_sol_is_falsy(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""With ``write_sol`` False the writer is not wrapped."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file, write_sol=False)
	problem = _FakeProblem([_FakeStep(t_fin=1.0, write_period=50)])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.xdmf_file_sol is fake_file


def test_decimated_time_integrator_rejects_non_positive_stagnation_plateau_relative_error(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""stagnation_plateau_relative_error = 0 raises ValueError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0)])

	with pytest.raises(ValueError, match="stagnation_plateau_relative_error"):
		DecimatedTimeIntegrator(problem=problem, stagnation_plateau_relative_error=0.0)


def test_decimated_time_integrator_default_stagnation_plateau_relative_error_is_the_default_threshold(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""The default stagnation_plateau_relative_error is ``_DEFAULT_PLATEAU_RELATIVE_ERROR`` (1e-9)."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0)])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.stagnation_plateau_relative_error == _DEFAULT_PLATEAU_RELATIVE_ERROR


def test_decimated_time_integrator_accepts_per_subsol_stagnation_plateau_relative_error_sequence(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""A per-subsol stagnation_plateau_relative_error list is stored as given."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0)], subsols=[object(), object()])

	integrator = DecimatedTimeIntegrator(problem=problem, stagnation_plateau_relative_error=[3.0, 150000.0])

	assert integrator.stagnation_plateau_relative_error == [3.0, 150000.0]


def test_decimated_time_integrator_rejects_mismatched_stagnation_plateau_relative_error_length(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""A stagnation_plateau_relative_error list not of length ``len(subsols)`` raises ValueError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0)], subsols=[object(), object()])

	with pytest.raises(ValueError, match="one entry per registered subsol"):
		DecimatedTimeIntegrator(problem=problem, stagnation_plateau_relative_error=[3.0, 150000.0, 1.0])


def test_decimated_time_integrator_rejects_non_positive_stagnation_plateau_relative_error_entry(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""A non-positive stagnation_plateau_relative_error entry raises ValueError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0)], subsols=[object(), object()])

	with pytest.raises(ValueError, match="strictly positive"):
		DecimatedTimeIntegrator(problem=problem, stagnation_plateau_relative_error=[3.0, 0.0])


def test_decimated_time_integrator_rejects_invalid_stagnation_plateau_relative_error_entry_type(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""A non-numeric stagnation_plateau_relative_error entry raises TypeError."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	problem = _FakeProblem([_FakeStep(t_fin=1.0)], subsols=[object(), object()])

	with pytest.raises(TypeError, match="int or float"):
		DecimatedTimeIntegrator(problem=problem, stagnation_plateau_relative_error=[3.0, "loose"])  # type: ignore


def test_step_is_stagnant_is_false_without_monitored_subsol(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""With ``sol_tol = None`` for every subsol, no plateau is detectable: False, without reading vectors."""
	fake_file = _FakeXdmfFile()
	_patch_base_time_integrator_init(monkeypatch, fake_file)
	step = _FakeStep(t_fin=1.0)
	problem = _FakeProblem([step], subsols=[object(), object()])

	integrator = DecimatedTimeIntegrator(problem=problem)
	integrator.step = step
	integrator.solver = SimpleNamespace(sol_tol=[None, None])

	assert integrator._step_is_stagnant() is False  # type: ignore


def test_integrate_zero_subsol_step_runs_inelastic_behaviors_and_wraps_the_writer(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""A converged run updates inelastic behaviors and writes through the decimated writer."""
	fake_file = _FakeXdmfFile()
	solver = _FakeSolver(outcomes=[(True, 2)])
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver)
	inelastic_behavior = _FakeInelasticBehavior()
	step = _FakeStep(t_fin=1.0, dt_ini=1.0, write_period=2)
	problem = _FakeProblem([step], inelastic_behaviors_internal=[inelastic_behavior])

	integrator = DecimatedTimeIntegrator(problem=problem, stagnation_plateau_relative_error=3.0)

	assert integrator.integrate() is True
	assert inelastic_behavior.updated_at == [1.0]
	assert isinstance(integrator.xdmf_file_sol, _DecimatedXDMFFile)
	assert fake_file.written_times == [1.0]


def test_integrate_covers_uncapped_acceleration_and_deceleration_arcs(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Dt accelerates below dt_max and decelerates on a high n_iter; the run completes."""
	fake_file = _FakeXdmfFile()
	# n_iter=1 (<= n_iter_for_accel) accelerates dt to 2.0, still below dt_max=50.0 -- the
	# "dt > dt_max is False" arm. n_iter=20 (>= n_iter_for_decel) then
	# decelerates dt to 2.0/10.0=0.2, below dt_min=0.05 -- clamped up to dt_min, covering the
	# deceleration branch's own clamp line too. Every remaining call converges in few iterations,
	# so dt re-accelerates and the run reaches t_fin naturally well within this many substeps.
	solver = _FakeSolver(outcomes=[(True, 1), (True, 20)] + [(True, 2)] * 20)
	parameters = {"n_iter_for_accel": 4, "n_iter_for_decel": 8, "accel_coeff": 2.0, "decel_coeff": 10.0}
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver, parameters=parameters, write_sol=False)
	step = _FakeStep(t_fin=20.0, dt_ini=1.0, dt_min=0.05, dt_max=50.0)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is True
	n_iters = [row[5] for row in integrator.table_printer.rows]
	assert n_iters[0] == 1  # the uncapped-acceleration substep.
	assert 20 in n_iters  # the deceleration substep.


def test_integrate_transient_solver_failure_restores_state_and_recovers_on_retry(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""A failed substep restores behaviors and constraints, is logged, and the retry succeeds."""
	fake_file = _FakeXdmfFile()
	solver = _FakeSolver(outcomes=[(False, 5), (True, 2)] + [(True, 2)] * 10)
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver, write_sol=False)
	inelastic_behavior = _FakeInelasticBehavior()
	constraint = _FakeConstraint()
	step = _FakeStep(t_fin=5.0, dt_ini=1.0, dt_min=0.05, constraints=[constraint])
	problem = _FakeProblem([step], inelastic_behaviors_internal=[inelastic_behavior])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is True
	assert inelastic_behavior.restored == 1
	assert constraint.restored == 1
	successes = [row[6] for row in integrator.table_printer.rows]
	assert successes[0] is False  # the transient failure was actually recorded before the retry.


def test_integrate_permanent_solver_failure_ends_the_step_unsuccessfully(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Failure with dt below dt_min returns False; the last converged state (t = 0, already written) is kept once."""
	fake_file = _FakeXdmfFile()
	solver = _FakeSolver(outcomes=[(False, 5)])
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver)
	step = _FakeStep(t_fin=5.0, dt_ini=1.0, dt_min=0.9, write_period=2)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is False
	assert any("failed to move forward" in message for message in integrator.printer.messages)
	assert isinstance(integrator.xdmf_file_sol, _DecimatedXDMFFile)
	assert fake_file.written_times == []  # forced write of t = 0: no duplicate frame.


def test_integrate_skips_solution_and_qoi_output_when_both_are_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""With ``write_sol`` and ``write_qois`` False nothing is written."""
	fake_file = _FakeXdmfFile()
	solver = _FakeSolver(outcomes=[(True, 2)])
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver, write_sol=False)
	step = _FakeStep(t_fin=1.0, dt_ini=1.0)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is True
	assert fake_file.written_times == []  # never touched: write_sol was False throughout.


def test_integrate_deceleration_clamps_dt_to_dt_min_and_the_loop_keeps_going(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""A deceleration below dt_min is clamped to dt_min = 0.6 and the run continues."""
	fake_file = _FakeXdmfFile()
	# n_iter=20 (>= the default n_iter_for_decel=16) decelerates dt from 1.0 to 1.0/2=0.5, below
	# dt_min=0.6 -- clamped up to 0.6. Every later call converges in few iterations (n_iter=2 <=
	# the default n_iter_for_accel=4), re-accelerating dt, but dt_max=1.0 (== dt_ini, the _FakeStep
	# default) clamps it straight back down each time, keeping the remaining substeps predictable.
	solver = _FakeSolver(outcomes=[(True, 20)] + [(True, 2)] * 20)
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver, write_sol=False)
	step = _FakeStep(t_fin=5.0, dt_ini=1.0, dt_min=0.6)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is True
	dts = [row[2] for row in integrator.table_printer.rows]
	assert dts[1] == 0.6  # the clamped-to-dt_min substep.
	assert len(dts) > 2  # the loop kept going past the clamped substep, not stopping right there.


def test_integrate_deceleration_without_hitting_dt_min_still_continues(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""A deceleration above dt_min (dt 2 to 1) is not clamped and the run continues."""
	fake_file = _FakeXdmfFile()
	# n_iter=20 (>= the default n_iter_for_decel=16) decelerates dt from 2.0 to 2.0/2=1.0, still
	# above dt_min=0.5 -- no clamp needed. Every later call converges in few iterations (n_iter=2 <=
	# the default n_iter_for_accel=4), re-accelerating dt back up, but dt_max=2.0 (== dt_ini, the
	# _FakeStep default) clamps it straight back down each time, keeping the remaining substeps
	# predictable.
	solver = _FakeSolver(outcomes=[(True, 20)] + [(True, 2)] * 20)
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver, write_sol=False)
	step = _FakeStep(t_fin=20.0, dt_ini=2.0, dt_min=0.5)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is True
	dts = [row[2] for row in integrator.table_printer.rows]
	assert dts[1] == 1.0  # the decelerated-but-unclamped substep.
	assert len(dts) > 2  # the loop kept going past it, not stopping right there.


def test_integrate_n_iter_between_accel_and_decel_thresholds_leaves_dt_unchanged(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""n_iter strictly between the accel and decel thresholds leaves dt unchanged."""
	fake_file = _FakeXdmfFile()
	# n_iter=10 sits strictly between the default n_iter_for_accel=4 and n_iter_for_decel=16, on
	# every single substep, so dt is never touched: the run simply advances at a constant dt_ini.
	solver = _FakeSolver(outcomes=[(True, 10)] * 20)
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver, write_sol=False)
	step = _FakeStep(t_fin=10.0, dt_ini=1.0)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is True
	dts = [row[2] for row in integrator.table_printer.rows]
	assert dts == [1.0] * 10  # dt never changed: neither the accel nor the decel arm ever fired.


def test_integrate_multi_subsol_failure_branch_calls_dolfin_assign(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""With 2 subsols a failed substep calls ``dolfin.assign`` before the solve and after the failure."""
	assign_calls: list[Any] = []

	def fake_assign(target: Any, source: Any) -> None:
		assign_calls.append((target, source))

	monkeypatch.setattr(dolfin, "assign", fake_assign)

	fake_file = _FakeXdmfFile()
	solver = _FakeSolver(outcomes=[(False, 5)])
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver)
	step = _FakeStep(t_fin=5.0, dt_ini=1.0, dt_min=0.9, write_period=2)
	problem = _FakeProblem([step], subsols=[object(), object()])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is False
	assert len(assign_calls) == 2
	assert assign_calls[0][0] == problem.get_subsols_func_old_lst()
	assert assign_calls[0][1] is problem.sol_old_func
	assert assign_calls[1][0] == problem.get_subsols_func_lst()
	assert assign_calls[1][1] is problem.sol_func


def test_integrate_permanent_solver_failure_skips_forced_write_when_write_sol_is_false(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	r"""With ``write_sol`` False the hard-failure exit writes nothing."""
	fake_file = _FakeXdmfFile()
	solver = _FakeSolver(outcomes=[(False, 5)])
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver, write_sol=False)
	step = _FakeStep(t_fin=5.0, dt_ini=1.0, dt_min=0.9)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)

	assert integrator.integrate() is False
	assert any("failed to move forward" in message for message in integrator.printer.messages)
	assert fake_file.written_times == []  # never touched: write_sol was False throughout.


def test_is_subsol_stagnant_true_when_error_below_threshold() -> None:
	r"""Relative change 1e-8 is stagnant for threshold 1e-6."""
	assert is_subsol_stagnant(delta_norm=1e-8, scale_norm=1.0, min_relative_error=1e-6) is True


def test_is_subsol_stagnant_false_when_error_above_threshold() -> None:
	r"""Relative change 1e-2 is not stagnant for threshold 1e-6."""
	assert is_subsol_stagnant(delta_norm=0.01, scale_norm=1.0, min_relative_error=1e-6) is False


def test_is_subsol_stagnant_uses_the_default_threshold() -> None:
	r"""The default threshold is 1e-9: change 1e-6 is not stagnant, 1e-10 is."""
	assert is_subsol_stagnant(delta_norm=1e-6, scale_norm=1.0) is False
	assert is_subsol_stagnant(delta_norm=1e-10, scale_norm=1.0) is True


def test_is_subsol_stagnant_zero_scale() -> None:
	r"""Zero scale (subsol identically 0): stagnant if unchanged, not stagnant if it moves (``compute_error``)."""
	assert is_subsol_stagnant(delta_norm=0.0, scale_norm=0.0) is True
	assert is_subsol_stagnant(delta_norm=1e-3, scale_norm=0.0, min_relative_error=1e-2) is False


def test_is_subsol_stagnant_rejects_non_positive_min_relative_error() -> None:
	r"""min_relative_error <= 0 raises ValueError."""
	with pytest.raises(ValueError):
		is_subsol_stagnant(delta_norm=1.0, scale_norm=1.0, min_relative_error=0.0)
	with pytest.raises(ValueError):
		is_subsol_stagnant(delta_norm=1.0, scale_norm=1.0, min_relative_error=-1e-6)


# =============================================================================
# Tests: no plateau exit on a ramped step
# =============================================================================


def _fake_time_varying_constant(val_ini: Any, val_fin: Any) -> SimpleNamespace:
	r"""Duck-typed ``TimeVaryingConstant`` (``val_ini``, ``val_fin``, ``set_value_at_t_step``).

	Args:
	    val_ini: Value at ``t_step = 0``.
	    val_fin: Value at ``t_step = 1``.

	Returns:
	    The fake constant.
	"""
	return SimpleNamespace(val_ini=val_ini, val_fin=val_fin, set_value_at_t_step=lambda t_step: None)


class _FakeRampableConstraint(_FakeConstraint):
	r"""Fake step constraint holding a ``tv_val`` like ``dolfin_mech.core.Constraint``."""

	def __init__(self, val_ini: float, val_fin: float) -> None:
		r"""Store a fake ``TimeVaryingConstant`` going from ``val_ini`` to ``val_fin``."""
		super().__init__()
		self.tv_val = _fake_time_varying_constant(val_ini, val_fin)


def test_step_has_ramp_detects_ramped_constraint_and_operator() -> None:
	r"""Ramped ``tv_val`` (constraint) or ``tau`` (operator), scalar or vector, are detected; held ones are not."""
	assert step_has_ramp(SimpleNamespace(constraints=[], operators=[])) is False
	assert step_has_ramp(SimpleNamespace()) is False

	held = SimpleNamespace(constraints=[_FakeRampableConstraint(2.0, 2.0)], operators=[])
	assert step_has_ramp(held) is False

	ramped_constraint = SimpleNamespace(constraints=[_FakeRampableConstraint(0.0, 1.0)], operators=[])
	assert step_has_ramp(ramped_constraint) is True

	ramped_operator = SimpleNamespace(
		constraints=[], operators=[SimpleNamespace(tau=_fake_time_varying_constant([0.0, 1.0], [0.0, 2.0]))]
	)
	assert step_has_ramp(ramped_operator) is True

	held_vector_and_dt = SimpleNamespace(
		constraints=[],
		operators=[
			SimpleNamespace(
				tv_f=_fake_time_varying_constant([1.0, 2.0], [1.0, 2.0]),
				tv_dt=_fake_time_varying_constant(0.0, 0.0),
			)
		],
	)
	assert step_has_ramp(held_vector_and_dt) is False


def test_step_has_ramp_item_itself_ramped_and_non_numeric_values() -> None:
	r"""A list item that is itself a ramped ``TimeVaryingConstant`` is detected; non-numeric values are not ramps."""
	assert step_has_ramp(SimpleNamespace(constraints=[_fake_time_varying_constant(0.0, 1.0)], operators=[])) is True

	non_numeric = SimpleNamespace(constraints=[], operators=[SimpleNamespace(tv=_fake_time_varying_constant("a", "b"))])
	assert step_has_ramp(non_numeric) is False


@pytest.mark.parametrize("val_fin, expected_t_end, expect_message", [(1.0, 5.0, True), (0.0, 2.0, False)])
def test_integrate_plateau_exit_disabled_on_ramped_step(
	monkeypatch: pytest.MonkeyPatch, val_fin: float, expected_t_end: float, expect_message: bool
) -> None:
	r"""With an always-stagnant step and ``min_simu_seconds = 2``.

	* ramped constraint (0 to 1): no early exit, the step runs to :math:`t_{fin} = 5` and a message is printed;
	* held constraint (0 to 0): the step exits at :math:`t = 2`.
	"""
	fake_file = _FakeXdmfFile()
	solver = _FakeSolver(outcomes=[(True, 2)])
	_patch_full_time_integrator_init(monkeypatch, fake_file, solver, write_sol=False)
	constraint = _FakeRampableConstraint(0.0, val_fin)
	step = _FakeStep(t_fin=5.0, dt_ini=1.0, dt_min=0.05, constraints=[constraint], min_simu_seconds=2.0)
	problem = _FakeProblem([step])

	integrator = DecimatedTimeIntegrator(problem=problem)
	monkeypatch.setattr(integrator, "_step_is_stagnant", lambda: True)

	assert integrator.integrate() is True
	assert integrator.table_printer.rows[-1][3] == pytest.approx(expected_t_end, rel=1e-12, abs=1e-12)
	assert constraint.set_at[-1] == pytest.approx(expected_t_end / 5.0, rel=1e-12, abs=1e-12)
	disabled_messages = [m for m in integrator.printer.messages if "plateau exit disabled" in m]
	assert bool(disabled_messages) is expect_message


def test_is_subsol_stagnant_is_exported_by_the_package() -> None:
	r"""``is_subsol_stagnant`` is public at the package level (``fenicsoft.integration``)."""
	assert fenicsoft.integration.is_subsol_stagnant is is_subsol_stagnant
	assert "is_subsol_stagnant" in fenicsoft.integration.__all__
