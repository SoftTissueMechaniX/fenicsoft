r"""Files of one simulation run: the plain-text record of what was run, and of what came out.

Every evaluation has its own folder, written by the runners (:mod:`.runner`) and the worker side (:mod:`.worker`):

.. code-block:: text

	evaluations/eval_0007/
	├── worker.json        what is run: worker class and its settings          (runner, before the run)
	├── parameters.json    with which parameters, {name: value}                 (runner, before the run)
	├── outputs.json       measured quantities, {name: [values]}                (worker, rank 0, on success)
	├── status.json        {"success": bool, "message": str}                    (worker, rank 0, written last)
	├── failure_rank<r>.txt  traceback of a rank that raised                    (worker, on an exception)
	├── stdout.log / stderr.log                                                 (MpiRunner)
	└── ...                worker's own files (solver logs, QOI .dat, XDMF)

Inside the driver, parameters and outputs travel as dictionaries and arrays; the files are the transport across the
``mpirun`` process boundary only. They are kept human-readable on purpose: on a cluster, any run (running, failed,
finished) can be inspected or replayed from its folder alone (``python3 -m fenicsoft.optimisation <run_dir>``).

``outputs.json`` is written before ``status.json``, both atomically (temporary file then rename): a run whose status
says success always has its outputs.
"""

import functools
import importlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, cast

import numpy

from .parameters import FloatArray

if TYPE_CHECKING:  # pragma: no cover
	from .worker import Worker

#: Worker class and settings (runner).
WORKER_FILE = "worker.json"
#: Parameters (runner).
PARAMETERS_FILE = "parameters.json"
#: Measured quantities (worker, rank 0).
OUTPUTS_FILE = "outputs.json"
#: Outcome (worker, rank 0).
STATUS_FILE = "status.json"
#: Traceback of a rank that raised (``{rank}`` is replaced).
FAILURE_FILE = "failure_rank{rank}.txt"
#: Standard output of a subprocess run.
STDOUT_FILE = "stdout.log"
#: Standard error of a subprocess run.
STDERR_FILE = "stderr.log"

#: Measured quantities of a simulation: 1D arrays by name (lengths may differ).
Outputs = Dict[str, FloatArray]


def write_json_atomic(path: Path, content: Any) -> None:
	r"""Write ``content`` as JSON: temporary file, then rename (a reader never sees a partial file).

	Args:
	    path: File (its folder is created).
	    content: JSON-serialisable value.
	"""
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary = path.with_name(path.name + ".tmp")
	temporary.write_text(json.dumps(content, indent=1))
	os.replace(temporary, path)


def _read_json(path: Path) -> Optional[object]:
	r"""Content of a JSON file.

	Args:
	    path: File.

	Returns:
	    Its content, or None if missing or unreadable.
	"""
	try:
		return json.loads(path.read_text())
	except (OSError, ValueError):
		return None


def prepare_run(run_dir: Path, worker: "Worker", parameters: Mapping[str, float]) -> Path:
	r"""Create ``run_dir``, remove the files of a previous run, write ``worker.json`` and ``parameters.json``.

	Args:
	    run_dir: Run folder.
	    worker: Worker of the run.
	    parameters: Physical parameters by name.

	Returns:
	    ``run_dir``, absolute.
	"""
	run_dir = Path(run_dir).resolve()
	run_dir.mkdir(parents=True, exist_ok=True)
	for stale in (run_dir / STATUS_FILE, run_dir / OUTPUTS_FILE, *run_dir.glob(FAILURE_FILE.format(rank="*"))):
		stale.unlink(missing_ok=True)
	write_json_atomic(run_dir / WORKER_FILE, worker.spec())
	write_json_atomic(run_dir / PARAMETERS_FILE, {name: float(value) for name, value in parameters.items()})
	return run_dir


def read_parameters(run_dir: Path) -> Dict[str, float]:
	r"""``parameters.json`` of a run.

	Args:
	    run_dir: Run folder.

	Returns:
	    Parameters by name, as floats.

	Raises:
	    FileNotFoundError: No ``parameters.json``.
	"""
	content = json.loads((Path(run_dir) / PARAMETERS_FILE).read_text())
	return {str(name): float(value) for name, value in content.items()}


def load_worker(run_dir: Path) -> "Worker":
	r"""Rebuild the worker of ``worker.json``: import its class (its folder put on ``sys.path``), then ``from_spec``.

	Args:
	    run_dir: Run folder.

	Returns:
	    The worker.

	Raises:
	    FileNotFoundError: No ``worker.json``.
	    TypeError: The class is not a :class:`~.worker.Worker`.
	"""
	from .worker import Worker

	spec = json.loads((Path(run_dir) / WORKER_FILE).read_text())
	if spec["sys_path"] not in sys.path:
		sys.path.insert(0, spec["sys_path"])
	module_name, qualname = spec["class"].split(":")
	cls: object = functools.reduce(getattr, qualname.split("."), importlib.import_module(module_name))
	if not (isinstance(cls, type) and issubclass(cls, Worker)):
		raise TypeError(f"{spec['class']} is not a fenicsoft.optimisation.Worker.")
	return cls.from_spec(spec["settings"])


def check_outputs(outputs: object) -> Outputs:
	r"""Validate what ``simulate`` returned: a non-empty mapping of names to 1D float arrays.

	Args:
	    outputs: Return value of :meth:`~.worker.Worker.simulate`.

	Returns:
	    ``{name: 1D float64 array}`` (a scalar becomes a 1-element array).

	Raises:
	    ValueError: Not a non-empty mapping with string keys, or a value that is not a 1D numeric array.
	"""
	if not isinstance(outputs, Mapping) or not outputs:
		raise ValueError(f"simulate must return a non-empty {{name: array}} mapping, got {type(outputs).__name__}.")
	checked: Outputs = {}
	for name, values in cast(Mapping[object, object], outputs).items():
		if not isinstance(name, str):
			raise ValueError(f"Output names must be strings, got {name!r}.")
		try:
			array = numpy.atleast_1d(numpy.asarray(values, dtype=numpy.float64))
		except (TypeError, ValueError) as error:
			raise ValueError(f"Output {name!r} is not numeric: {error}") from error
		if array.ndim != 1:
			raise ValueError(f"Output {name!r} must be 1D, got shape {array.shape}.")
		checked[name] = array
	return checked


def write_outputs(run_dir: Path, outputs: Outputs) -> None:
	r"""Write ``outputs.json`` (``{name: [values]}``; exact float round trip).

	Args:
	    run_dir: Run folder.
	    outputs: Checked outputs (:func:`check_outputs`).
	"""
	write_json_atomic(Path(run_dir) / OUTPUTS_FILE, {name: values.tolist() for name, values in outputs.items()})


def read_outputs(run_dir: Path) -> Optional[Outputs]:
	r"""``outputs.json`` of a run, as arrays.

	Args:
	    run_dir: Run folder.

	Returns:
	    Outputs, or None if missing or invalid.
	"""
	content = _read_json(Path(run_dir) / OUTPUTS_FILE)
	try:
		return check_outputs(content)
	except ValueError:
		return None


def write_status(run_dir: Path, success: bool, message: str) -> None:
	r"""Write ``status.json``.

	Args:
	    run_dir: Run folder.
	    success: Simulation converged.
	    message: Short diagnostic.
	"""
	write_json_atomic(Path(run_dir) / STATUS_FILE, {"success": bool(success), "message": message})


def read_status(run_dir: Path) -> Optional[Dict[str, object]]:
	r"""``status.json`` of a run.

	Args:
	    run_dir: Run folder.

	Returns:
	    Its content, or None if missing or unreadable.
	"""
	status = _read_json(Path(run_dir) / STATUS_FILE)
	return cast(Dict[str, object], status) if isinstance(status, dict) else None


def tail(path: Path, n_lines: int = 3) -> str:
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


def run_directory(root: Path, index: int) -> Path:
	r"""Folder of evaluation ``index``: ``<root>/eval_<index:04d>``.

	Args:
	    root: Folder of all evaluations.
	    index: Evaluation number.

	Returns:
	    Folder path (not created).
	"""
	return Path(root) / f"eval_{index:04d}"
