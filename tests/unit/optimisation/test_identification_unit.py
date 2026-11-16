r"""Unit tests of :mod:`fenicsoft.optimisation.identification` with an in-process fake runner.

The worker (:class:`QuadraticWorker`, run in-process by :class:`FakeRunner`) returns :math:`J = (a - 1)^2 + (b - 2)^2`;
it fails for :math:`a > 2.5` (non-converged), times out for :math:`b > 3.5`, so the failure handling is exercised
while NLopt converges to :math:`(1, 2)`.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

import pytest
from optimisation_fake_workers import ArrayWorker, QuadraticWorker

from fenicsoft.optimisation.evaluation_log import EvaluationStatus, read_evaluation_log
from fenicsoft.optimisation.identification import (
	Identification,
	IdentificationResult,
	NloptSettings,
	run_nlopt,
)
from fenicsoft.optimisation.parameters import BoundedParameter
from fenicsoft.optimisation.run_folder import Outputs
from fenicsoft.optimisation.runner import RunResult, SerialRunner
from fenicsoft.optimisation.worker import Worker


@dataclass
class FakeRunner:
	r""":class:`~fenicsoft.optimisation.SerialRunner`, but a time-out for :math:`b > 3.5`."""

	def run(self, worker: Worker, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
		r"""Time out in the region :math:`b > 3.5`, else run in-process.

		Args:
		    worker: Simulation.
		    parameters: :math:`\{a, b\}`.
		    run_dir: Output folder.

		Returns:
		    Outcome.
		"""
		if parameters["b"] > 3.5:
			return RunResult(False, None, 0.0, "time-out after 1 s", run_dir, timed_out=True)
		return SerialRunner().run(worker, parameters, run_dir)

	def describe(self) -> Dict[str, Any]:
		r"""Settings.

		Returns:
		    Type.
		"""
		return {"type": "FakeRunner"}


def read_cost(outputs: Outputs) -> float:
	r""":math:`J` returned by :class:`QuadraticWorker`.

	Args:
	    outputs: Outputs of the worker.

	Returns:
	    :math:`J`.
	"""
	return float(outputs["J"][0])


@pytest.fixture
def identification(tmp_path: Path) -> Identification:
	r""":math:`a \in [0, 3]` (initial 2), :math:`b \in [0, 4]` (initial 3)."""
	return Identification(
		parameters=[BoundedParameter("a", 2.0, 0.0, 3.0), BoundedParameter("b", 3.0, 0.0, 4.0)],
		worker=QuadraticWorker(),
		runner=FakeRunner(),
		cost=read_cost,
		output_dir=tmp_path,
	)


def test_success_failure_timeout_penalties(identification: Identification) -> None:
	r"""Penalty: ``failure_value`` before any success, then :math:`f \max J`; every evaluation logged."""
	assert identification.evaluate({"a": 3.0, "b": 0.0}) == 1.0e3  # failed, no success yet
	assert identification.evaluate({"a": 2.0, "b": 3.0}) == pytest.approx(2.0, rel=1e-14)
	assert identification.evaluate({"a": 1.0, "b": 4.0}) == pytest.approx(20.0, rel=1e-14)  # time-out: 10 * 2
	records = read_evaluation_log(identification.log.path)
	assert [r.status for r in records] == [EvaluationStatus.FAILED, EvaluationStatus.SUCCESS, EvaluationStatus.TIMEOUT]
	assert records[2].message == "time-out after 1 s"
	assert Path(records[1].run_dir).name == "eval_0002"
	best = identification.log.best()
	assert best is not None and best.index == 2


def test_cost_errors_are_failures(identification: Identification) -> None:
	r"""An exception or a non-finite value of ``cost`` is a failed evaluation (penalty), not a crash."""
	identification.cost = lambda outputs: (_ for _ in ()).throw(KeyError("settlement"))
	assert identification.evaluate({"a": 1.0, "b": 2.0}) == 1.0e3
	identification.cost = lambda outputs: math.inf
	assert identification.evaluate({"a": 1.0, "b": 2.0}) == 1.0e3
	messages = [r.message for r in identification.log.records]
	assert messages == ["cost failed: KeyError: 'settlement'", "non-finite objective inf"]


def test_evaluate_unit(identification: Identification) -> None:
	r"""Scaled variables :math:`(1/3, 1/2)` are :math:`(a, b) = (1, 2)`: :math:`J = 0`."""
	assert identification.evaluate_unit([1.0 / 3.0, 0.5]) == pytest.approx(0.0, abs=1e-24)
	assert identification.log.records[0].parameters == pytest.approx({"a": 1.0, "b": 2.0}, rel=1e-14)


def test_invalid_identification(tmp_path: Path) -> None:
	r"""Repeated names, :math:`f < 1` or a non-finite ``failure_value`` raise."""
	p = BoundedParameter("a", 1.0, 0.0, 2.0)
	with pytest.raises(ValueError):
		Identification(
			parameters=[p, p], worker=QuadraticWorker(), runner=FakeRunner(), cost=read_cost, output_dir=tmp_path
		)
	with pytest.raises(ValueError):
		Identification(
			parameters=[p],
			worker=QuadraticWorker(),
			runner=FakeRunner(),
			cost=read_cost,
			output_dir=tmp_path,
			failure_factor=0.5,
		)
	with pytest.raises(ValueError):
		Identification(
			parameters=[p],
			worker=QuadraticWorker(),
			runner=FakeRunner(),
			cost=read_cost,
			output_dir=tmp_path,
			failure_value=math.nan,
		)


@pytest.mark.parametrize(
	"kwargs",
	[
		{"algorithm": "LD_MMA"},
		{"algorithm": "GN_MLSL", "local_algorithm": "LD_LBFGS"},
		{"max_evaluations": 0},
		{"initial_step": 0.0},
		{"initial_step": 2.0},
		{"population": 0},
	],
)
def test_invalid_settings(kwargs: Dict[str, Any]) -> None:
	r"""Gradient-based algorithm or sub-optimiser, no evaluation or an initial step outside :math:`(0, 1]` raise."""
	with pytest.raises(ValueError):
		NloptSettings(**kwargs)


@pytest.mark.parametrize("algorithm", ["LN_NELDERMEAD", "LN_BOBYQA", "LN_COBYLA"])
def test_run_nlopt_converges_despite_failures(identification: Identification, algorithm: str) -> None:
	r"""From the failure-free start :math:`(2, 3)`, NLopt reaches :math:`(1, 2)` within 1 %, failures logged."""
	pytest.importorskip("nlopt")
	result = run_nlopt(identification, NloptSettings(algorithm=algorithm, max_evaluations=200, xtol_abs=1e-5))
	assert result.success, result.message
	assert result.parameters == pytest.approx({"a": 1.0, "b": 2.0}, rel=1e-2)
	assert result.objective == pytest.approx(0.0, abs=1e-4)
	assert result.n_evaluations == len(read_evaluation_log(identification.log.path))
	assert result.best is not None and result.best.objective == result.objective
	assert result.wall_time > 0.0


def test_run_nlopt_no_success(tmp_path: Path) -> None:
	r"""Every evaluation fails: initial guesses returned, NaN objective, not a success.

	The constant penalty stops NLopt early (``ftol_rel``), before ``max_evaluations``.
	"""
	pytest.importorskip("nlopt")
	identification = Identification(
		parameters=[BoundedParameter("a", 2.8, 2.6, 3.0), BoundedParameter("b", 1.0, 0.0, 2.0)],
		worker=QuadraticWorker(),
		runner=FakeRunner(),
		cost=read_cost,
		output_dir=tmp_path,
	)
	result = run_nlopt(identification, NloptSettings(max_evaluations=5))
	assert isinstance(result, IdentificationResult)
	assert not result.success
	assert result.parameters == {"a": 2.8, "b": 1.0}
	assert math.isnan(result.objective)
	assert 1 <= result.n_failures == result.n_evaluations <= 5


def test_run_nlopt_stop_value(identification: Identification) -> None:
	r"""``stop_value`` reached: NLopt code 2."""
	pytest.importorskip("nlopt")
	result = run_nlopt(identification, NloptSettings(stop_value=0.5, max_evaluations=200, max_time=60.0))
	assert result.nlopt_code == 2
	assert result.objective <= 0.5


def test_run_nlopt_forced_stop(tmp_path: Path) -> None:
	r"""``nlopt.ForcedStop`` raised during an evaluation ends the run (code -5) with the best record so far."""
	nlopt = pytest.importorskip("nlopt")

	class StoppingRunner(FakeRunner):
		r"""Fake runner asking NLopt to stop at the 4th simulation."""

		calls = 0

		def run(self, worker: Worker, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
			r"""Run, or raise ``nlopt.ForcedStop`` at the 4th call.

			Args:
			    worker: Simulation.
			    parameters: :math:`\{a, b\}`.
			    run_dir: Output folder.

			Returns:
			    Outcome.
			"""
			StoppingRunner.calls += 1
			if StoppingRunner.calls == 4:
				raise nlopt.ForcedStop("stop")
			return super().run(worker, parameters, run_dir)

	identification = Identification(
		parameters=[BoundedParameter("a", 2.0, 0.0, 3.0), BoundedParameter("b", 3.0, 0.0, 4.0)],
		worker=QuadraticWorker(),
		runner=StoppingRunner(),
		cost=read_cost,
		output_dir=tmp_path,
	)
	result = run_nlopt(identification, NloptSettings(ftol_abs=1e-12, ftol_rel=None, max_evaluations=50))
	assert result.nlopt_code == nlopt.FORCED_STOP
	assert result.message == "forced stop"
	assert not result.success
	assert result.n_evaluations == 3
	assert result.best is not None


#: Every derivative-free algorithm of NLopt 2.7 (local, global, with a local sub-optimiser).
DERIVATIVE_FREE = [
	"LN_COBYLA",
	"LN_BOBYQA",
	"LN_NEWUOA_BOUND",
	"LN_PRAXIS",
	"LN_NELDERMEAD",
	"LN_SBPLX",
	"LN_AUGLAG",
	"GN_DIRECT_L",
	"GN_ORIG_DIRECT_L",
	"GN_CRS2_LM",
	"GN_ISRES",
	"GN_ESCH",
	"GN_AGS",
	"GN_MLSL_LDS",
]


@pytest.mark.parametrize("algorithm", DERIVATIVE_FREE)
def test_every_derivative_free_algorithm_runs(identification: Identification, algorithm: str) -> None:
	r"""Each algorithm ends without NLopt error, within the budget, below the initial :math:`J = 2`."""
	nlopt = pytest.importorskip("nlopt")
	if not hasattr(nlopt, algorithm):
		pytest.skip(f"{algorithm} not in nlopt {nlopt.__version__}")
	result = run_nlopt(identification, NloptSettings(algorithm=algorithm, max_evaluations=60))
	assert result.nlopt_code > 0, result.message
	assert result.objective < 2.0
	assert result.n_evaluations <= 60  # hard budget, also for GN_ORIG_DIRECT_L / GN_CRS2_LM (overrun maxeval)


def test_unknown_algorithm(identification: Identification) -> None:
	r"""A name unknown to ``nlopt`` raises ``ValueError`` before any simulation."""
	pytest.importorskip("nlopt")
	with pytest.raises(ValueError, match="unknown to nlopt"):
		run_nlopt(identification, NloptSettings(algorithm="LN_NOT_AN_ALGORITHM"))
	assert identification.log.records == []


def crs2_history(output_dir: Path, population: int, seed: int) -> list[Dict[str, float]]:
	r"""Evaluated parameters of 20 ``GN_CRS2_LM`` evaluations.

	Args:
	    output_dir: Identification folder.
	    population: CRS2 population.
	    seed: NLopt seed.

	Returns:
	    Parameters of each evaluation, in order.
	"""
	identification = Identification(
		parameters=[BoundedParameter("a", 2.0, 0.0, 3.0), BoundedParameter("b", 3.0, 0.0, 4.0)],
		worker=QuadraticWorker(),
		runner=FakeRunner(),
		cost=read_cost,
		output_dir=output_dir,
	)
	settings = NloptSettings(
		algorithm="GN_CRS2_LM", population=population, seed=seed, max_evaluations=20, algorithm_parameters={"x": 1.0}
	)
	assert run_nlopt(identification, settings).nlopt_code > 0
	return [record.parameters for record in identification.log.records]


def test_population_and_seed_are_applied(tmp_path: Path) -> None:
	r"""Same seed and population: same evaluations; another population or seed: other evaluations."""
	pytest.importorskip("nlopt")
	reference = crs2_history(tmp_path / "a", population=6, seed=7)
	assert crs2_history(tmp_path / "b", population=6, seed=7) == reference
	assert crs2_history(tmp_path / "c", population=12, seed=7) != reference
	assert crs2_history(tmp_path / "d", population=6, seed=8) != reference


class RaisingRunner(FakeRunner):
	r"""Fake runner raising ``error`` at its 2nd simulation (an NLopt exception or an infrastructure error)."""

	def __init__(self, error: BaseException) -> None:
		r"""Store the error.

		Args:
		    error: Exception raised at the 2nd call.
		"""
		self.error = error
		self.calls = 0

	def run(self, worker: Worker, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
		r"""Run, or raise ``error`` at the 2nd call.

		Args:
		    worker: Simulation.
		    parameters: :math:`\{a, b\}`.
		    run_dir: Output folder.

		Returns:
		    Outcome.
		"""
		self.calls += 1
		if self.calls == 2:
			raise self.error
		return super().run(worker, parameters, run_dir)


@pytest.mark.parametrize(("error_name", "code"), [("RoundoffLimited", -4), ("RuntimeError", -1)])
def test_run_nlopt_stopped_by_nlopt_errors(tmp_path: Path, error_name: str, code: int) -> None:
	r"""``nlopt.RoundoffLimited`` (code -4) and ``nlopt.failure`` (``RuntimeError``, -1) end the run, best kept."""
	nlopt = pytest.importorskip("nlopt")
	error = nlopt.RoundoffLimited("roundoff") if error_name == "RoundoffLimited" else RuntimeError("failure")
	identification = Identification(
		parameters=[BoundedParameter("a", 2.0, 0.0, 3.0), BoundedParameter("b", 3.0, 0.0, 4.0)],
		worker=QuadraticWorker(),
		runner=RaisingRunner(error),
		cost=read_cost,
		output_dir=tmp_path,
	)
	result = run_nlopt(identification, NloptSettings())
	assert result.nlopt_code == code
	assert result.n_evaluations == 1
	assert result.best is not None and not result.success


def test_gradient_request_is_refused(identification: Identification) -> None:
	r"""A gradient-based algorithm forced past :class:`NloptSettings` checks: the objective refuses the gradient."""
	pytest.importorskip("nlopt")
	settings = NloptSettings(max_evaluations=5)
	object.__setattr__(settings, "algorithm", "LD_MMA")  # bypass the frozen, validated field
	with pytest.raises(ValueError, match="gradient was requested"):
		run_nlopt(identification, settings)
	assert identification.log.records == []


def test_worker_checked_at_construction(tmp_path: Path) -> None:
	r"""A worker that cannot be rebuilt from ``worker.json`` raises before any simulation."""
	with pytest.raises(TypeError, match="not JSON-friendly"):
		Identification(
			parameters=[BoundedParameter("a", 1.0, 0.0, 2.0)],
			worker=ArrayWorker(),
			runner=FakeRunner(),
			cost=read_cost,
			output_dir=tmp_path,
		)


def test_simulate_outside_the_log(identification: Identification, tmp_path: Path) -> None:
	r"""Extra runs (another worker allowed) are neither logged nor counted."""
	result = identification.simulate({"a": 2.0, "b": 2.0}, tmp_path / "extra")
	assert result.success and result.outputs is not None and read_cost(result.outputs) == pytest.approx(1.0, rel=1e-14)
	shifted = identification.simulate({"a": 2.0, "b": 2.0}, tmp_path / "x", worker=QuadraticWorker(optimum=(2.0, 2.0)))
	assert shifted.outputs is not None and read_cost(shifted.outputs) == 0.0
	assert identification.log.records == []


def test_outputs_at_reuses_a_logged_evaluation(identification: Identification, tmp_path: Path) -> None:
	r"""Logged success: its ``outputs.json``, no new run; otherwise a new run (None if it fails)."""
	identification.evaluate({"a": 2.0, "b": 3.0})
	record = identification.find_logged({"a": 2.0 * (1 + 1e-12), "b": 3.0})
	assert record is not None and record.index == 1
	outputs = identification.outputs_at({"a": 2.0, "b": 3.0}, tmp_path / "unused")
	assert outputs is not None and read_cost(outputs) == pytest.approx(2.0, rel=1e-14)
	assert not (tmp_path / "unused").exists()
	assert identification.find_logged({"a": 1.0, "b": 3.0}) is None
	new = identification.outputs_at({"a": 1.0, "b": 3.0}, tmp_path / "new")
	assert new is not None and read_cost(new) == pytest.approx(1.0, rel=1e-14)
	assert identification.outputs_at({"a": 3.0, "b": 3.0}, tmp_path / "failed") is None
	(Path(record.run_dir) / "outputs.json").unlink()  # logged run without its outputs: run again
	again = identification.outputs_at({"a": 2.0, "b": 3.0}, tmp_path / "again")
	assert again is not None and (tmp_path / "again" / "outputs.json").is_file()
	assert len(identification.log.records) == 1
