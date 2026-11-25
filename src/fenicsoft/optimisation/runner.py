r"""Runners: execute their :class:`~fenicsoft.optimisation.worker.Worker` at given parameters, in a run folder.

.. code-block:: text

	Identification.evaluate(p) --> runner.run(p, run_dir) --> RunResult(success, outputs, ...)
	                                  |
	          SerialRunner(worker)    |   MpiRunner(worker, n_ranks=N)
	          worker.simulate(p) in   |   mpirun -n N python3 -m fenicsoft.optimisation <run_dir>
	          this process            |   (subprocess, own process group, time-out, logs)

A runner owns its worker (fixed for the whole identification); a run with another worker (e.g. the re-run at the
optimum with more outputs) is another runner, ``dataclasses.replace(runner, worker=...)``. The worker is checked at
construction (:meth:`~fenicsoft.optimisation.worker.Worker.spec`): a worker that cannot be rebuilt from
``worker.json`` fails before the first run.

Both write the same run folder (:mod:`.run_folder`: ``worker.json``, ``parameters.json``, ``outputs.json``,
``status.json``) and return the same :class:`RunResult`, outputs as arrays. ``run`` never raises on a simulation
failure (non-convergence, crash, time-out): the outcome is in the result, so the optimisation can go on.

* :class:`SerialRunner`: one process, no time-out; for cheap models, tests and debugging (breakpoints in
  ``simulate``). Imports ``dolfin`` in the driver if the worker does.
* :class:`MpiRunner`: ``n_ranks`` MPI ranks in a subprocess (plain ``python3`` when ``n_ranks == 1``); a crash or a
  hang of the simulation cannot take the driver down. Success = exit code 0 **and** ``status.json`` success.
"""

import functools
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .execution import run_worker
from .run_folder import (
	FAILURE_FILE,
	STDERR_FILE,
	STDOUT_FILE,
	Outputs,
	prepare_run,
	read_outputs,
	read_status,
	tail,
	write_status,
)
from .worker import Worker

#: Prefixes of the MPI variables of the driver, dropped from the child environment.
MPI_ENVIRONMENT_PREFIXES = ("OMPI_", "PMIX_", "PMI_", "HYDRA_")
#: Seconds left to the simulation between SIGTERM and SIGKILL on a time-out.
KILL_GRACE_PERIOD = 10.0


@dataclass(frozen=True)
class RunResult:
	r"""Outcome of one simulation.

	Attributes:
	    success: Converged (and, for a subprocess, exit code 0).
	    returncode: Exit code (None if killed after the time-out).
	    wall_time: Wall-clock time (s).
	    message: Worker message, or failure reason.
	    run_dir: Run folder.
	    timed_out: Killed after the time limit.
	    outputs: Measured quantities (1D arrays by name) if success, else None.
	"""

	success: bool
	returncode: Optional[int]
	wall_time: float
	message: str
	run_dir: Path
	timed_out: bool = False
	outputs: Optional[Outputs] = None


class Runner(Protocol):
	r"""Executes its worker: :class:`SerialRunner`, :class:`MpiRunner`, or a test double."""

	@property
	def worker(self) -> Worker:
		r"""Simulation run by :meth:`run`."""
		...  # pragma: no cover (protocol: no body)

	def run(self, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
		r"""Run :attr:`worker` at ``parameters`` in ``run_dir``; never raises on a simulation failure.

		Args:
		    parameters: Physical parameters by name.
		    run_dir: Run folder.

		Returns:
		    Outcome, with the outputs on success.
		"""
		...  # pragma: no cover (protocol: no body)

	def describe(self) -> Dict[str, Any]:
		r"""Settings of the runner, for ``run_settings.json``.

		Returns:
		    JSON-friendly settings.
		"""
		...  # pragma: no cover (protocol: no body)


@dataclass(frozen=True)
class SerialRunner:
	r"""Runs its worker in this process (one rank, no time-out, no log capture).

	Attributes:
	    worker: Simulation.
	"""

	worker: Worker

	def __post_init__(self) -> None:
		r"""Check the worker can be written to ``worker.json`` (the run folder records it).

		Raises:
		    ValueError: Worker that cannot be rebuilt from ``worker.json``
		        (:meth:`~fenicsoft.optimisation.worker.Worker.spec`).
		"""
		self.worker.spec()

	def run(self, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
		r"""Call ``worker.simulate``; any exception is a failed run (traceback in ``failure_rank0.txt``).

		Args:
		    parameters: Physical parameters by name.
		    run_dir: Run folder.

		Returns:
		    Outcome, with the outputs on success.
		"""
		start = time.perf_counter()
		run_dir = prepare_run(run_dir, self.worker, parameters)
		try:
			outcome = run_worker(self.worker, parameters, run_dir)
		except Exception as error:  # a bug of the simulation is a failed evaluation, not a stopped optimisation
			(run_dir / FAILURE_FILE.format(rank=0)).write_text(traceback.format_exc())
			message = f"{type(error).__name__}: {error}"
			write_status(run_dir, False, message)
			return RunResult(False, 1, time.perf_counter() - start, message, run_dir)
		code = 0 if outcome.success else 1
		wall_time = time.perf_counter() - start
		return RunResult(outcome.success, code, wall_time, outcome.message, run_dir, outputs=outcome.outputs)

	def describe(self) -> Dict[str, Any]:
		r"""Settings of the runner.

		Returns:
		    ``{"type": "SerialRunner", "n_ranks": 1}``.
		"""
		return {"type": "SerialRunner", "n_ranks": 1}


@functools.lru_cache(maxsize=None)
def mpirun_flags(mpirun: str = "mpirun") -> Tuple[str, ...]:
	r"""Implementation-specific flags of ``mpirun``.

	Open MPI: ``--oversubscribe`` (more ranks than cores allowed) and, as root, ``--allow-run-as-root``. MPICH's
	hydra rejects them: no flag.

	Args:
	    mpirun: ``mpirun`` executable.

	Returns:
	    Flags.
	"""
	try:
		version = subprocess.run([mpirun, "--version"], capture_output=True, text=True, errors="replace", check=False)
	except OSError:
		return ()
	if "Open MPI" not in version.stdout + version.stderr:
		return ()
	return ("--oversubscribe",) + (("--allow-run-as-root",) if os.geteuid() == 0 else ())


def clean_mpi_environment(environment: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
	r"""Environment without the MPI variables of the driver (:data:`MPI_ENVIRONMENT_PREFIXES`).

	The driver may have initialised MPI as a singleton (``import dolfin``): its variables would make the child
	``mpirun`` join the driver's MPI job instead of starting its own.

	Args:
	    environment: Environment; default ``os.environ``.

	Returns:
	    Copy without the MPI variables.
	"""
	environment = os.environ if environment is None else environment
	return {key: value for key, value in environment.items() if not key.startswith(MPI_ENVIRONMENT_PREFIXES)}


@dataclass(frozen=True)
class MpiRunner:
	r"""Runs its worker on ``n_ranks`` MPI ranks: ``mpirun -n N python3 -m fenicsoft.optimisation <run_dir>``.

	Attributes:
	    worker: Simulation (importable class, JSON-friendly settings: :meth:`Worker.spec`).
	    n_ranks: MPI ranks; 1: plain ``python`` (no ``mpirun``).
	    python: Python interpreter of the simulation.
	    mpirun: ``mpirun`` executable.
	    mpirun_args: Extra ``mpirun`` arguments (e.g. ``("--bind-to", "core")``), after :func:`mpirun_flags`.
	    timeout: Wall-clock limit of one simulation (s); None: no limit.
	    cwd: Working directory of the simulation; default: the run folder.
	    environment: Extra environment variables of the simulation (e.g. ``{"OMP_NUM_THREADS": "1"}``).
	"""

	worker: Worker
	n_ranks: int = 1
	python: str = sys.executable
	mpirun: str = "mpirun"
	mpirun_args: Tuple[str, ...] = ()
	timeout: Optional[float] = None
	cwd: Optional[Path] = None
	environment: Optional[Mapping[str, str]] = None

	def __post_init__(self) -> None:
		r"""Check the worker spec, ``n_ranks >= 1``, the time-out and, if needed, that ``mpirun`` exists.

		Raises:
		    ValueError: Worker that cannot be rebuilt from ``worker.json``, ``n_ranks < 1`` or ``timeout <= 0``.
		    FileNotFoundError: ``n_ranks > 1`` and ``mpirun`` not found.
		"""
		self.worker.spec()  # the subprocess rebuilds the worker from worker.json: fail now, not at the first run
		if self.n_ranks < 1:
			raise ValueError(f"n_ranks must be >= 1, got {self.n_ranks}.")
		if self.timeout is not None and self.timeout <= 0:
			raise ValueError(f"timeout must be > 0, got {self.timeout}.")
		if self.n_ranks > 1 and shutil.which(self.mpirun) is None:
			raise FileNotFoundError(f"'{self.mpirun}' not found: needed for n_ranks = {self.n_ranks}.")

	def command(self, run_dir: Path) -> List[str]:
		r"""Command line of a run (specific to this runner: a subprocess launcher).

		Args:
		    run_dir: Run folder.

		Returns:
		    ``[mpirun, flags, -n, N,] python, -m, fenicsoft.optimisation, run_dir``.
		"""
		launcher: List[str] = []
		if self.n_ranks > 1:
			launcher = [self.mpirun, *mpirun_flags(self.mpirun), *self.mpirun_args, "-n", str(self.n_ranks)]
		return [*launcher, self.python, "-m", "fenicsoft.optimisation", str(run_dir)]

	def describe(self) -> Dict[str, Any]:
		r"""Settings of the runner.

		Returns:
		    Type, ranks, time-out, extra environment and full command.
		"""
		return {
			"type": "MpiRunner",
			"n_ranks": self.n_ranks,
			"timeout_s": self.timeout,
			"environment": dict(self.environment or {}),
			"command": " ".join(self.command(Path("<run_dir>"))),
		}

	def run(self, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
		r"""Run :attr:`worker` in a subprocess; never raises on a simulation failure.

		Writes ``worker.json`` and ``parameters.json`` (files of a previous run removed), runs :meth:`command`,
		kills its whole process group after ``timeout``, then reads ``status.json`` and ``outputs.json``.

		Args:
		    parameters: Physical parameters by name.
		    run_dir: Run folder.

		Returns:
		    Outcome, with the outputs on success.
		"""
		run_dir = prepare_run(run_dir, self.worker, parameters)
		environment = clean_mpi_environment()
		environment.update(self.environment or {})
		start = time.perf_counter()
		timed_out = False
		with (run_dir / STDOUT_FILE).open("w") as stdout, (run_dir / STDERR_FILE).open("w") as stderr:
			try:
				process = subprocess.Popen(
					self.command(run_dir),
					stdout=stdout,
					stderr=stderr,
					stdin=subprocess.DEVNULL,
					cwd=str(self.cwd or run_dir),
					env=environment,
					start_new_session=True,  # own process group: a time-out kills mpirun and every rank
				)
			except OSError as error:
				return RunResult(False, None, time.perf_counter() - start, f"launch failed: {error}", run_dir)
			try:
				returncode: Optional[int] = process.wait(timeout=self.timeout)
			except subprocess.TimeoutExpired:
				timed_out = True
				_kill_group(process)
				returncode = None
		wall_time = time.perf_counter() - start
		return self._result(run_dir, returncode, wall_time, timed_out)

	def _result(self, run_dir: Path, returncode: Optional[int], wall_time: float, timed_out: bool) -> RunResult:
		r"""Outcome from the exit code, ``status.json``, ``outputs.json`` and the logs.

		Args:
		    run_dir: Run folder.
		    returncode: Exit code (None if killed).
		    wall_time: Wall-clock time (s).
		    timed_out: Killed after the time limit.

		Returns:
		    Outcome.
		"""
		if timed_out:
			return RunResult(False, None, wall_time, f"time-out after {self.timeout} s", run_dir, timed_out=True)
		status = read_status(run_dir)
		if status is None:
			failures = sorted(run_dir.glob(FAILURE_FILE.format(rank="*")))
			reason = tail(failures[0], n_lines=1) if failures else tail(run_dir / STDERR_FILE)
			return RunResult(False, returncode, wall_time, f"exit code {returncode}, no status: {reason}", run_dir)
		reported = bool(status.get("success", False))
		message = str(status.get("message", ""))
		if reported and returncode != 0:
			return RunResult(False, returncode, wall_time, f"exit code {returncode} after a reported success", run_dir)
		outputs = read_outputs(run_dir) if reported else None
		if reported and outputs is None:
			return RunResult(False, returncode, wall_time, "success reported but no valid outputs.json", run_dir)
		return RunResult(reported, returncode, wall_time, message, run_dir, outputs=outputs)


def _kill_group(process: subprocess.Popen[bytes]) -> None:
	r"""SIGTERM the process group, then SIGKILL after :data:`KILL_GRACE_PERIOD`.

	Args:
	    process: Process started with ``start_new_session=True``.
	"""
	try:
		os.killpg(process.pid, signal.SIGTERM)
		try:
			process.wait(timeout=KILL_GRACE_PERIOD)
		except subprocess.TimeoutExpired:  # SIGTERM ignored
			os.killpg(process.pid, signal.SIGKILL)
			process.wait()
	except ProcessLookupError:  # already ended
		pass


def format_parameters(parameters: Mapping[str, float], names: Optional[Sequence[str]] = None) -> str:
	r"""``"name=value, ..."`` with 6 significant digits.

	Args:
	    parameters: Values by name.
	    names: Order; default the dictionary order.

	Returns:
	    Text.
	"""
	names = list(parameters) if names is None else names
	return ", ".join(f"{name}={parameters[name]:.6g}" for name in names)


def format_duration(seconds: float) -> str:
	r"""Wall-clock time as ``"1 h 02 min 05 s"``, ``"10 min 52 s"`` or ``"13.1 s"``.

	Args:
	    seconds: Duration (s).

	Returns:
	    Text.
	"""
	if seconds < 60.0:
		return f"{seconds:.1f} s"
	minutes, secs = divmod(int(round(seconds)), 60)
	hours, minutes = divmod(minutes, 60)
	return f"{hours} h {minutes:02d} min {secs:02d} s" if hours else f"{minutes} min {secs:02d} s"
