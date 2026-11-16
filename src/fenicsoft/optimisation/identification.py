r"""Parameter identification: bounded NLopt minimisation of a misfit, one MPI simulation per evaluation.

.. math::
	\mathbf p^\star = \arg\min_{\mathbf p \in \prod_i [a_i, b_i]} J(\mathbf p), \qquad
	J(\mathbf p) = \mathrm{cost}\big(\text{outputs of the simulation at } \mathbf p\big)

The three user pieces and how they couple:

.. code-block:: text

	Identification.evaluate(p)
	  result = runner.run(worker, p, run_dir)      Runner executes the Worker (in-process or MPI subprocess)
	  J      = cost(result.outputs)                 cost: {name: array} -> float (e.g. scaled RMSE)
	  log.append(p, J, status)                      evaluations.csv

1. the :class:`~fenicsoft.optimisation.worker.Worker` (``simulate(p) -> {name: array}``) is run by the
   :class:`~fenicsoft.optimisation.runner.Runner` in ``<output_dir>/evaluations/eval_<k>``;
2. :math:`J` is computed from its outputs (arrays, no file) by the user's ``cost`` (e.g. a scaled RMSE,
   :mod:`fenicsoft.optimisation.error`);
3. the parameters, :math:`J` and the status are logged in ``<output_dir>/evaluations.csv``
   (:class:`~fenicsoft.optimisation.evaluation_log.EvaluationLog`).

Simulations outside the optimisation (re-run at the optimum with more outputs, run at the initial guess) use the
same worker and runner: :meth:`Identification.simulate` and :meth:`Identification.outputs_at`.

A failed simulation (non-converged, crash, time-out, or ``cost`` error) is logged and returns the penalty
:math:`J_{fail} = f \max_k J_k` (successful :math:`J_k` so far; :math:`J_{fail}` = ``failure_value`` before the first
success): the optimiser moves away from that point and goes on. The result is the best **successful** evaluation of
the log.

NLopt works on the scaled variables :math:`\hat p_i \in [0, 1]` (:mod:`fenicsoft.optimisation.parameters`):
``xtol_abs`` and ``initial_step`` are fractions of each range :math:`b_i - a_i`.

Algorithms (:class:`NloptSettings`): every derivative-free NLopt algorithm (``LN_*`` local, ``GN_*`` global) is
accepted; :math:`J` comes from a black-box simulation, without gradient, so the gradient-based ones (``LD_*``,
``GD_*``) are rejected.

* local, from the initial guess: ``LN_NELDERMEAD`` (default, robust to the penalty jumps), ``LN_SBPLX``,
  ``LN_BOBYQA`` / ``LN_NEWUOA_BOUND`` (quadratic model: fewest evaluations on a smooth :math:`J`), ``LN_COBYLA``,
  ``LN_PRAXIS``;
* global, over the whole box (initial guess mostly ignored, hundreds of evaluations: set ``max_evaluations``):
  ``GN_DIRECT*``, ``GN_ORIG_DIRECT*``, ``GN_CRS2_LM``, ``GN_ISRES``, ``GN_ESCH``, ``GN_AGS``;
* with a local sub-optimiser (``local_algorithm``, default ``LN_BOBYQA``): ``GN_MLSL``, ``GN_MLSL_LDS`` (multistart),
  ``LN_AUGLAG``, ``LN_AUGLAG_EQ`` (for nonlinear constraints, none here: no gain over the local algorithm).

Algorithm-specific settings: ``population`` (``GN_CRS2_LM``, ``GN_ISRES``, ``GN_ESCH``, ``GN_MLSL*``), ``seed``
(reproducible stochastic algorithms) and ``algorithm_parameters`` (any ``nlopt.opt.set_param``), e.g.
``NloptSettings(algorithm="GN_CRS2_LM", population=20, seed=42, max_evaluations=300)``.
"""

import importlib
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union

import numpy

from .evaluation_log import EvaluationLog, EvaluationRecord, EvaluationStatus
from .parameters import (
	BoundedParameter,
	FloatArray,
	check_unique_names,
	from_unit_vector,
	initial_values,
	to_unit_vector,
)
from .run_folder import Outputs, read_outputs, run_directory
from .runner import Runner, RunResult, format_duration, format_parameters
from .worker import Worker

logger = logging.getLogger(__name__)

#: ``cost(outputs) -> J``: objective from the measured quantities of a converged simulation.
CostFunction = Callable[[Outputs], float]
#: NLopt algorithms that drive a local sub-optimiser (:attr:`NloptSettings.local_algorithm`).
NEEDS_LOCAL_ALGORITHM = ("GN_MLSL", "GN_MLSL_LDS", "LN_AUGLAG", "LN_AUGLAG_EQ")


@dataclass
class Identification:
	r"""Objective :math:`J(\mathbf p) = \mathrm{cost}(\mathrm{worker}(\mathbf p))`, with a log and failure handling.

	Attributes:
	    parameters: Identified parameters (bounds, initial guesses).
	    worker: Simulation (:class:`~fenicsoft.optimisation.worker.Worker`).
	    runner: Executes the worker (:class:`~fenicsoft.optimisation.runner.SerialRunner`, ``MpiRunner``).
	    cost: ``cost(outputs) -> J`` of a converged simulation.
	    output_dir: Root folder (``evaluations/``, ``evaluations.csv``).
	    failure_factor: :math:`f` of the penalty :math:`J_{fail} = f \max_k J_k`.
	    failure_value: Penalty before the first success.
	    log: Evaluation log (created in ``__post_init__``).
	"""

	parameters: Sequence[BoundedParameter]
	worker: Worker
	runner: Runner
	cost: CostFunction
	output_dir: Path
	failure_factor: float = 10.0
	failure_value: float = 1.0e3
	log: EvaluationLog = field(init=False)

	def __post_init__(self) -> None:
		r"""Check the parameters, the penalty and the worker spec, create the log.

		Raises:
		    ValueError: Repeated parameter names, :math:`f < 1`, ``failure_value`` not finite, or a worker that
		        cannot be rebuilt from ``worker.json`` (:meth:`~fenicsoft.optimisation.worker.Worker.spec`).
		"""
		check_unique_names(self.parameters)
		self.worker.spec()  # fail now, not at the first evaluation
		if self.failure_factor < 1.0:
			raise ValueError(f"failure_factor must be >= 1, got {self.failure_factor}.")
		if not math.isfinite(self.failure_value):
			raise ValueError(f"failure_value must be finite, got {self.failure_value}.")
		self.output_dir = Path(self.output_dir)
		self.log = EvaluationLog(self.output_dir / "evaluations.csv", [p.name for p in self.parameters])

	@property
	def names(self) -> list[str]:
		r"""Parameter names, in order."""
		return [parameter.name for parameter in self.parameters]

	def penalty(self) -> float:
		r"""Penalty :math:`J_{fail}` returned for a failed evaluation.

		Returns:
		    :math:`f \max_k J_k` over the successes, ``failure_value`` if none.
		"""
		successes = [record.objective for record in self.log.records if record.succeeded]
		return self.failure_factor * max(successes) if successes else self.failure_value

	def evaluate(self, values: Mapping[str, float]) -> float:
		r"""Simulate at ``values``, log, and return :math:`J` (the penalty on a failure).

		Args:
		    values: Physical parameters by name.

		Returns:
		    :math:`J(\mathbf p)` or :math:`J_{fail}`.
		"""
		index = len(self.log.records) + 1
		values = {name: float(values[name]) for name in self.names}
		run_dir = run_directory(self.output_dir / "evaluations", index)
		logger.info(f"[eval {index:4d}] {format_parameters(values, self.names)}")

		start = time.perf_counter()
		result = self.runner.run(self.worker, values, run_dir)
		status = EvaluationStatus.TIMEOUT if result.timed_out else EvaluationStatus.FAILED
		message = result.message
		objective = math.nan
		if result.success and result.outputs is not None:
			try:
				objective = float(self.cost(result.outputs))
			except Exception as error:  # a broken output is a failed evaluation, not a stopped optimisation
				message = f"cost failed: {type(error).__name__}: {error}"
			else:
				if math.isfinite(objective):
					status = EvaluationStatus.SUCCESS
				else:
					message = f"non-finite objective {objective}"
		if status is not EvaluationStatus.SUCCESS:
			objective = self.penalty()

		record = EvaluationRecord(
			index=index,
			status=status,
			objective=objective,
			parameters=values,
			wall_time=time.perf_counter() - start,
			run_dir=str(run_dir),
			message=message,
		)
		self.log.append(record)
		if record.succeeded:
			logger.info(f"[eval {index:4d}] J = {objective:.6e} ({record.wall_time:.1f} s)")
		else:
			logger.warning(f"[eval {index:4d}] {status.value}: {message} -> penalty J = {objective:.3e}")
		return objective

	def simulate(self, values: Mapping[str, float], run_dir: Path, worker: Optional[Worker] = None) -> RunResult:
		r"""One simulation outside the optimisation (not logged, not counted), e.g. the re-run at the optimum.

		Args:
		    values: Physical parameters by name.
		    run_dir: Run folder.
		    worker: Worker to run instead of :attr:`worker`, e.g. ``dataclasses.replace(worker, write_solution=True)``.

		Returns:
		    Outcome, with the outputs on success.
		"""
		result = self.runner.run(worker or self.worker, values, run_dir)
		logger.info(f"Run at {format_parameters(values, self.names)} ({run_dir}): {result.message}")
		return result

	def find_logged(self, values: Mapping[str, float], rel_tol: float = 1.0e-9) -> Optional[EvaluationRecord]:
		r"""Successful logged evaluation at ``values`` (each parameter within ``rel_tol``).

		Args:
		    values: Physical parameters by name.
		    rel_tol: Relative tolerance on each parameter.

		Returns:
		    The first such record, or None.
		"""
		for record in self.log.records:
			if record.succeeded and all(
				math.isclose(record.parameters[name], values[name], rel_tol=rel_tol, abs_tol=0.0) for name in self.names
			):
				return record
		return None

	def outputs_at(self, values: Mapping[str, float], run_dir: Path) -> Optional[Outputs]:
		r"""Outputs at ``values``: those of a logged evaluation if any (no new solve), else of a new run in ``run_dir``.

		Args:
		    values: Physical parameters by name (e.g. the initial guess).
		    run_dir: Folder of the new run, if needed.

		Returns:
		    Outputs, or None if the simulation failed.
		"""
		record = self.find_logged(values)
		if record is not None:
			outputs = read_outputs(Path(record.run_dir))
			if outputs is not None:
				return outputs
		return self.simulate(values, run_dir).outputs

	def evaluate_unit(self, unit_values: Union[Sequence[float], FloatArray]) -> float:
		r""":meth:`evaluate` at the scaled variables :math:`\hat{\mathbf p}`.

		Args:
		    unit_values: :math:`(\hat p_i)_i \in [0, 1]^n`.

		Returns:
		    :math:`J`.
		"""
		return self.evaluate(from_unit_vector(self.parameters, unit_values))


@dataclass(frozen=True)
class NloptSettings:
	r"""NLopt algorithm and stopping criteria, in scaled variables :math:`\hat p \in [0, 1]`.

	Attributes:
	    algorithm: Derivative-free NLopt algorithm name, ``LN_*`` or ``GN_*`` (module docstring).
	    max_evaluations: Maximal number of simulations (hard budget, even for the algorithms that overrun
	        NLopt's ``maxeval``).
	    xtol_abs: Stop when every :math:`\hat p_i` moves less than this (fraction of the range).
	    ftol_abs: Stop when :math:`J` changes by less than this; None: unused.
	    ftol_rel: Stop when :math:`J` changes by less than this fraction; None: unused.
	    stop_value: Stop when :math:`J \le` this value; None: unused.
	    initial_step: Initial step on each :math:`\hat p_i` (fraction of the range).
	    max_time: Wall-clock limit of the whole optimisation (s); None: no limit.
	    local_algorithm: ``LN_*`` sub-optimiser of :data:`NEEDS_LOCAL_ALGORITHM` (same ``xtol_abs``/``ftol_rel``);
	        None: ``LN_BOBYQA`` for those, unused otherwise.
	    population: Initial population of the population-based algorithms (``GN_CRS2_LM``: default
	        :math:`10(n+1)`, ``GN_ISRES``: :math:`20(n+1)`, ``GN_ESCH``, ``GN_MLSL*``: points per iteration),
	        ``nlopt.opt.set_population``; None: NLopt default.
	    seed: Seed of NLopt's random generator (``nlopt.srand``): reproducible stochastic algorithms
	        (``GN_CRS2_LM``, ``GN_ISRES``, ``GN_ESCH``, ``GN_MLSL``, ``GN_DIRECT_L_RAND``); None: NLopt's time seed.
	    algorithm_parameters: Other algorithm-specific parameters, ``nlopt.opt.set_param(name, value)`` (NLopt
	        >= 2.7; NLopt ignores the names its algorithm does not use).
	"""

	algorithm: str = "LN_NELDERMEAD"
	max_evaluations: int = 100
	xtol_abs: float = 1.0e-3
	ftol_abs: Optional[float] = None
	ftol_rel: Optional[float] = 1.0e-6
	stop_value: Optional[float] = None
	initial_step: float = 0.1
	max_time: Optional[float] = None
	local_algorithm: Optional[str] = None
	population: Optional[int] = None
	seed: Optional[int] = None
	algorithm_parameters: Mapping[str, float] = field(default_factory=lambda: {})

	def __post_init__(self) -> None:
		r"""Check the algorithm is derivative-free and the bounds of the settings.

		Raises:
		    ValueError: Gradient-based algorithm (or local sub-optimiser not ``LN_*``), ``max_evaluations < 1``,
		        ``initial_step`` not in ``(0, 1]`` or ``population < 1``.
		"""
		if not self.algorithm.startswith(("LN_", "GN_")):
			raise ValueError(f"{self.algorithm}: only derivative-free NLopt algorithms (LN_*, GN_*) are supported.")
		if self.local_algorithm is not None and not self.local_algorithm.startswith("LN_"):
			raise ValueError(f"local_algorithm {self.local_algorithm}: a local derivative-free LN_* is needed.")
		if self.population is not None and self.population < 1:
			raise ValueError(f"population must be >= 1, got {self.population}.")
		if self.max_evaluations < 1:
			raise ValueError(f"max_evaluations must be >= 1, got {self.max_evaluations}.")
		if not 0.0 < self.initial_step <= 1.0:
			raise ValueError(f"initial_step must be in (0, 1], got {self.initial_step}.")


@dataclass(frozen=True)
class IdentificationResult:
	r"""Outcome of :func:`run_nlopt`.

	Attributes:
	    parameters: Best successful parameters (the initial guesses if no evaluation succeeded).
	    objective: Their :math:`J` (NaN if no success).
	    n_evaluations: Number of simulations.
	    n_failures: Number of failed simulations.
	    nlopt_code: NLopt return code (``nlopt.XTOL_REACHED``...; negative: NLopt error).
	    message: NLopt outcome, as text.
	    best: Best record of the log (None if no success).
	    wall_time: Wall-clock time of the whole optimisation (s), simulations and driver included.
	"""

	parameters: Dict[str, float]
	objective: float
	n_evaluations: int
	n_failures: int
	nlopt_code: int
	message: str
	best: Optional[EvaluationRecord]
	wall_time: float = 0.0

	@property
	def success(self) -> bool:
		r"""True if at least one evaluation succeeded and NLopt ended without error (code > 0)."""
		return self.best is not None and self.nlopt_code > 0


#: NLopt return codes, as text.
NLOPT_MESSAGES = {
	1: "success",
	2: "stop value reached",
	3: "ftol reached",
	4: "xtol reached",
	5: "max evaluations reached",
	6: "max time reached",
	-1: "failure",
	-2: "invalid arguments",
	-3: "out of memory",
	-4: "roundoff limited",
	-5: "forced stop",
}


def run_nlopt(identification: Identification, settings: NloptSettings = NloptSettings()) -> IdentificationResult:
	r"""Minimise :math:`J` with NLopt within the bounds, from the initial guesses.

	NLopt's own exceptions (``RoundoffLimited``, ``ForcedStop``...) end the run with a negative code; the result is
	still the best successful evaluation logged so far.

	Args:
	    identification: Objective, log and failure handling.
	    settings: Algorithm and stopping criteria.

	Returns:
	    Best parameters and NLopt outcome.

	Raises:
	    ImportError: ``nlopt`` is not installed.
	    ValueError: Algorithm unknown to the installed ``nlopt``.
	"""
	nlopt: Any = importlib.import_module("nlopt")  # untyped extension module

	parameters = identification.parameters
	n = len(parameters)
	optimiser = _make_optimiser(nlopt, settings.algorithm, n, settings)
	if settings.algorithm in NEEDS_LOCAL_ALGORITHM:
		optimiser.set_local_optimizer(_make_optimiser(nlopt, settings.local_algorithm or "LN_BOBYQA", n, settings))

	n_previous = len(identification.log.records)

	def objective(unit_values: FloatArray, grad: FloatArray) -> float:
		r""":math:`J(\hat{\mathbf p})` for NLopt (``grad`` is empty: derivative-free algorithm).

		``max_evaluations`` is a hard budget: some global algorithms (``GN_ORIG_DIRECT*``, ``GN_CRS2_LM``) end
		their current sweep past NLopt's ``maxeval``; the evaluation after the budget is not run (``ForcedStop``).

		Args:
		    unit_values: :math:`\hat{\mathbf p}`.
		    grad: Gradient to fill, requested by gradient-based algorithms only.

		Returns:
		    :math:`J`.

		Raises:
		    ValueError: A gradient is requested.
		"""
		if grad.size > 0:
			raise ValueError("A gradient was requested: use a derivative-free algorithm (LN_*, GN_*).")
		if len(identification.log.records) - n_previous >= settings.max_evaluations:
			raise nlopt.ForcedStop("max_evaluations reached")
		return identification.evaluate_unit(unit_values)

	optimiser.set_min_objective(objective)
	if settings.seed is not None:
		nlopt.srand(settings.seed)
	if settings.population is not None:
		optimiser.set_population(settings.population)
	for name, value in settings.algorithm_parameters.items():
		optimiser.set_param(name, value)
	optimiser.set_maxeval(settings.max_evaluations)
	optimiser.set_initial_step(settings.initial_step)
	if settings.stop_value is not None:
		optimiser.set_stopval(settings.stop_value)
	if settings.max_time is not None:
		optimiser.set_maxtime(settings.max_time)

	x0 = to_unit_vector(parameters, initial_values(parameters))
	code: int
	start = time.perf_counter()
	try:
		optimiser.optimize(x0)
		code = int(optimiser.last_optimize_result())
	except nlopt.RoundoffLimited:
		code = int(nlopt.ROUNDOFF_LIMITED)
	except nlopt.ForcedStop:
		budget_spent = len(identification.log.records) - n_previous >= settings.max_evaluations
		code = int(nlopt.MAXEVAL_REACHED if budget_spent else nlopt.FORCED_STOP)
	except RuntimeError as error:  # nlopt.failure
		logger.error(f"NLopt failure: {error}")
		code = int(nlopt.FAILURE)

	best = identification.log.best()
	result = IdentificationResult(
		parameters=dict(best.parameters) if best is not None else initial_values(parameters),
		objective=best.objective if best is not None else math.nan,
		n_evaluations=len(identification.log.records),
		n_failures=identification.log.n_failures,
		nlopt_code=code,
		message=NLOPT_MESSAGES.get(code, f"code {code}"),
		best=best,
		wall_time=time.perf_counter() - start,
	)
	logger.info(
		f"NLopt {settings.algorithm}: {result.message} after {result.n_evaluations} evaluations "
		f"({result.n_failures} failed) in {format_duration(result.wall_time)}; best J = {result.objective:.6e} at "
		f"{format_parameters(result.parameters, identification.names)}"
	)
	return result


def _make_optimiser(nlopt: Any, algorithm: str, n: int, settings: NloptSettings) -> Any:
	r"""``nlopt.opt`` on the unit box :math:`[0, 1]^n` with the tolerances of ``settings``.

	Args:
	    nlopt: The ``nlopt`` module.
	    algorithm: NLopt algorithm name.
	    n: Number of parameters.
	    settings: Tolerances (``xtol_abs``, ``ftol_abs``, ``ftol_rel``).

	Returns:
	    The ``nlopt.opt`` object.

	Raises:
	    ValueError: ``algorithm`` unknown to the installed ``nlopt``.
	"""
	if not hasattr(nlopt, algorithm):
		raise ValueError(f"{algorithm}: unknown to nlopt {nlopt.__version__}.")
	optimiser = nlopt.opt(getattr(nlopt, algorithm), n)
	optimiser.set_lower_bounds(numpy.zeros(n))
	optimiser.set_upper_bounds(numpy.ones(n))
	optimiser.set_xtol_abs(settings.xtol_abs)
	if settings.ftol_abs is not None:
		optimiser.set_ftol_abs(settings.ftol_abs)
	if settings.ftol_rel is not None:
		optimiser.set_ftol_rel(settings.ftol_rel)
	return optimiser
