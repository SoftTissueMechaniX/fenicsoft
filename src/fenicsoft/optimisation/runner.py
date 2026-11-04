r"""Run one simulation in a subprocess, on :math:`n` MPI ranks, from a serial driver.

The optimiser runs in a plain ``python3`` process (one rank); each evaluation launches

.. code-block:: text

	mpirun -n <n_ranks> python3 <script> --parameters <run_dir>/parameters.json --output-dir <run_dir> [args]

(plain ``python3 <script> ...`` when ``n_ranks == 1``) and waits for it. Contract with the script (see
:func:`fenicsoft.optimisation.worker.run_worker`):

* inputs: ``parameters.json`` (``{name: value}``) and the output folder;
* outputs: ``status.json`` (``{"success": bool, "message": str}``, rank 0) and the script's own result files;
* exit code 0 on success.

A simulation is a success only if it exits with code 0 **and** ``status.json`` says so; a crash, a non-converged
solve or a time-out is reported in :class:`RunResult` (never raised), so the optimisation can go on.
Logs: ``stdout.log`` / ``stderr.log`` in the run folder.
"""

import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, cast

#: Parameters written by the runner, read by the worker.
PARAMETERS_FILE = "parameters.json"
#: Outcome written by the worker (rank 0).
STATUS_FILE = "status.json"
#: Traceback written by a worker rank before it aborts (``{rank}`` is replaced).
FAILURE_FILE = "failure_rank{rank}.txt"
#: Standard output of the simulation.
STDOUT_FILE = "stdout.log"
#: Standard error of the simulation.
STDERR_FILE = "stderr.log"
#: Prefixes of the MPI variables of the driver, dropped from the child environment.
MPI_ENVIRONMENT_PREFIXES = ("OMPI_", "PMIX_", "PMI_", "HYDRA_")
#: Seconds left to the simulation between SIGTERM and SIGKILL on a time-out.
KILL_GRACE_PERIOD = 10.0


@dataclass(frozen=True)
class RunResult:
	r"""Outcome of one simulation.

	Attributes:
	    success: Exit code 0 and ``status.json`` success.
	    returncode: Exit code (None if killed after the time-out).
	    wall_time: Wall-clock time (s).
	    message: Worker message, or failure reason.
	    run_dir: Output folder.
	    timed_out: Killed after the time limit.
	"""

	success: bool
	returncode: Optional[int]
	wall_time: float
	message: str
	run_dir: Path
	timed_out: bool = False


class Runner(Protocol):
	r"""Anything that runs one simulation: :class:`MpiRunner`, or a test double.

	``run(parameters, run_dir)`` must never raise on a simulation failure: the outcome is in the
	:class:`RunResult`.
	"""

	def run(self, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
		r"""Run the simulation with ``parameters``, outputs in ``run_dir``.

		Args:
		    parameters: Physical parameters by name.
		    run_dir: Output folder.

		Returns:
		    Outcome.
		"""
		...  # pragma: no cover (protocol: no body)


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


def _tail(path: Path, n_lines: int = 3) -> str:
	"""Last non-empty lines of a text file.

	Args:
	    path: File (may not exist).
	    n_lines: Number of lines.

	Returns:
	    Lines joined by ``" | "`` (empty if no file).
	"""
	if not path.is_file():
		return ""
	lines = [line.strip() for line in path.read_text(errors="replace").splitlines() if line.strip()]
	return " | ".join(lines[-n_lines:])


def read_status(run_dir: Path) -> Optional[Dict[str, object]]:
	r"""``status.json`` of a run.

	Args:
	    run_dir: Output folder.

	Returns:
	    Its content, or None if missing or unreadable.
	"""
	try:
		status: object = json.loads((run_dir / STATUS_FILE).read_text())
	except (OSError, ValueError):
		return None
	return cast(Dict[str, object], status) if isinstance(status, dict) else None


@dataclass(frozen=True)
class MpiRunner:
	r"""Launcher of a simulation script on ``n_ranks`` MPI ranks.

	Attributes:
	    script: Simulation script (worker).
	    n_ranks: MPI ranks; 1: plain ``python`` (no ``mpirun``).
	    python: Python interpreter of the simulation.
	    mpirun: ``mpirun`` executable.
	    mpirun_args: Extra ``mpirun`` arguments (e.g. ``("--bind-to", "core")``), after :func:`mpirun_flags`.
	    script_args: Extra script arguments, after ``--output-dir``.
	    timeout: Wall-clock limit of one simulation (s); None: no limit.
	    cwd: Working directory of the simulation; default: the script folder.
	    environment: Extra environment variables of the simulation (e.g. ``{"OMP_NUM_THREADS": "1"}``).
	"""

	script: Path
	n_ranks: int = 1
	python: str = sys.executable
	mpirun: str = "mpirun"
	mpirun_args: Tuple[str, ...] = ()
	script_args: Tuple[str, ...] = ()
	timeout: Optional[float] = None
	cwd: Optional[Path] = None
	environment: Optional[Mapping[str, str]] = None

	def __post_init__(self) -> None:
		r"""Check ``n_ranks >= 1``, the time-out and, if needed, that ``mpirun`` exists.

		Raises:
		    ValueError: ``n_ranks < 1`` or ``timeout <= 0``.
		    FileNotFoundError: ``n_ranks > 1`` and ``mpirun`` not found.
		"""
		if self.n_ranks < 1:
			raise ValueError(f"n_ranks must be >= 1, got {self.n_ranks}.")
		if self.timeout is not None and self.timeout <= 0:
			raise ValueError(f"timeout must be > 0, got {self.timeout}.")
		if self.n_ranks > 1 and shutil.which(self.mpirun) is None:
			raise FileNotFoundError(f"'{self.mpirun}' not found: needed for n_ranks = {self.n_ranks}.")

	def command(self, run_dir: Path) -> List[str]:
		r"""Command line of a run.

		Args:
		    run_dir: Output folder.

		Returns:
		    ``[mpirun, flags, -n, N,] python, script, --parameters, ..., --output-dir, run_dir, script_args``.
		"""
		launcher: List[str] = []
		if self.n_ranks > 1:
			launcher = [self.mpirun, *mpirun_flags(self.mpirun), *self.mpirun_args, "-n", str(self.n_ranks)]
		return [
			*launcher,
			self.python,
			str(Path(self.script).resolve()),
			"--parameters",
			str(run_dir / PARAMETERS_FILE),
			"--output-dir",
			str(run_dir),
			*self.script_args,
		]

	def run(self, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
		r"""Run the script with ``parameters``; never raises on a simulation failure.

		Writes ``parameters.json`` in ``run_dir`` (created; a stale ``status.json`` is removed), runs the command,
		kills its whole process group after ``timeout``, then reads ``status.json``.

		Args:
		    parameters: Physical parameters by name.
		    run_dir: Output folder.

		Returns:
		    Outcome.
		"""
		run_dir = Path(run_dir).resolve()
		run_dir.mkdir(parents=True, exist_ok=True)
		for stale in (run_dir / STATUS_FILE, *run_dir.glob(FAILURE_FILE.format(rank="*"))):
			stale.unlink(missing_ok=True)
		(run_dir / PARAMETERS_FILE).write_text(json.dumps({k: float(v) for k, v in parameters.items()}, indent=1))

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
					cwd=str(self.cwd or Path(self.script).resolve().parent),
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
		r"""Outcome from the exit code, ``status.json`` and the logs.

		Args:
		    run_dir: Output folder.
		    returncode: Exit code (None if killed).
		    wall_time: Wall-clock time (s).
		    timed_out: Killed after the time limit.

		Returns:
		    Outcome.
		"""
		if timed_out:
			return RunResult(False, None, wall_time, f"time-out after {self.timeout} s", run_dir, timed_out=True)
		status = read_status(run_dir)
		if status is not None:
			success = bool(status.get("success", False)) and returncode == 0
			message = str(status.get("message", ""))
			if returncode != 0 and status.get("success", False):
				message = f"exit code {returncode} after a reported success"
			return RunResult(success, returncode, wall_time, message, run_dir)
		failures = sorted(run_dir.glob(FAILURE_FILE.format(rank="*")))
		reason = _tail(failures[0], n_lines=1) if failures else _tail(run_dir / STDERR_FILE)
		return RunResult(False, returncode, wall_time, f"exit code {returncode}, no status: {reason}", run_dir)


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


def run_directory(root: Path, index: int) -> Path:
	r"""Folder of evaluation ``index``: ``<root>/eval_<index:04d>``.

	Args:
	    root: Folder of all evaluations.
	    index: Evaluation number.

	Returns:
	    Folder path (not created).
	"""
	return Path(root) / f"eval_{index:04d}"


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
