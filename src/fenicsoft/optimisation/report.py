r"""Readable records of an identification: what it was launched with, and what it found.

* :func:`run_settings` / :func:`format_run_settings`: every setting of a run (``run_settings.json``);
* :func:`identification_summary` / :func:`format_identification_summary`: identified values in SI, targets and
  relative errors, NLopt outcome, MPI ranks and wall time (``identification.json``);
* :func:`write_json`: either of them to a file.

**Settings** (written before the first simulation):

One file per run, written before the first simulation, so that several runs (e.g. on a cluster) can be told apart
at a glance:

.. code-block:: text

	[environment]
	  date           : 2026-11-04T11:52:03
	  host           : asimov
	  ...
	[worker]
	  class          : cylinder_worker:CylinderBendingWorker
	  settings       : {'mesh': '.../mesh/cylinder_mesh', 'times': [0.0, 0.2, ...], ...}
	[runner]
	  type           : MpiRunner
	  n_ranks        : 4
	  command        : mpirun -n 4 python3 -m fenicsoft.optimisation <run_dir>
	                   (<run_dir>: evaluations/eval_<k>)
	[optimiser]
	  algorithm      : LN_NELDERMEAD
	  max_evaluations: 80
	  ...
	[parameters]
	  young          : initial 2, bounds [0.2, 5]

Sections: ``environment`` (date, host, user, Python, ``fenicsoft`` and ``nlopt`` versions, working directory),
``worker`` (class and settings, as in each ``worker.json``), ``runner`` (:meth:`~.runner.Runner.describe`: type,
ranks, time-out, full command), ``optimiser`` (every :class:`~.identification.NloptSettings` field),
``penalty`` (failure handling), ``parameters`` (initial guess and bounds), then the caller's own sections (command
line, model inputs...).

**Summary**:

.. code-block:: text

	Identification LN_NELDERMEAD: xtol reached, 49 evaluations (0 failed) on 2 MPI ranks in 10 min 52 s
	  E  = 1.0291e+06 Pa    (target 1.0000e+06 Pa, error +2.91 %)
	  nu = 2.9607e-01 -     (target 3.0000e-01 -, error -1.31 %)
	  J  = 4.540e-04

Values are brought to SI by :class:`ParameterUnit` (e.g. MPa -> Pa); the error is :math:`e_p = (p - p^\star)/p^\star`.
"""

import dataclasses
import getpass
import importlib.metadata
import json
import os
import platform
import socket
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, cast

from .identification import Identification, IdentificationResult, NloptSettings
from .runner import format_duration

#: Settings by section, then by name.
Sections = Dict[str, Dict[str, Any]]


def _version(package: str) -> str:
	r"""Installed version of ``package``.

	Args:
	    package: Distribution name.

	Returns:
	    Version, or ``"not installed"``.
	"""
	try:
		return importlib.metadata.version(package)
	except importlib.metadata.PackageNotFoundError:
		return "not installed"


def _plain(value: Any) -> Any:
	r"""JSON-friendly value: paths and other objects as text, containers recursively.

	Args:
	    value: Any value.

	Returns:
	    ``bool``/``int``/``float``/``str``/``None``, or a list/dict of them.
	"""
	if value is None or isinstance(value, (bool, int, float, str)):
		return value
	if isinstance(value, Mapping):
		return {str(k): _plain(v) for k, v in cast(Mapping[object, object], value).items()}
	if isinstance(value, (list, tuple)):
		return [_plain(v) for v in cast(Sequence[object], value)]
	return str(value)


def run_settings(
	identification: Identification,
	settings: NloptSettings,
	extra: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Sections:
	r"""Settings of an identification, by section (module docstring).

	Args:
	    identification: Objective (parameters, worker, runner, penalty).
	    settings: NLopt settings.
	    extra: Caller's sections (e.g. ``{"command_line": vars(args), "inputs": dataclasses.asdict(inputs)}``),
	        appended after the standard ones.

	Returns:
	    Sections of JSON-friendly values.
	"""
	sections: Sections = {
		"environment": {
			"date": datetime.now().isoformat(timespec="seconds"),
			"host": socket.gethostname(),
			"user": getpass.getuser(),
			"python": f"{platform.python_version()} ({sys.executable})",
			"fenicsoft": _version("fenicsoft"),
			"nlopt": _version("nlopt"),
			"working_directory": os.getcwd(),
			"output_directory": str(identification.output_dir),
		},
		"worker": {key: value for key, value in identification.runner.worker.spec().items() if key != "sys_path"},
		"runner": identification.runner.describe(),
		"optimiser": dataclasses.asdict(settings),
		"penalty": {
			"failure_factor": identification.failure_factor,
			"failure_value": identification.failure_value,
		},
		"parameters": {
			p.name: {"initial": p.initial, "lower": p.lower, "upper": p.upper, "log_scale": p.log_scale}
			for p in identification.parameters
		},
	}
	for name, section in (extra or {}).items():
		sections[name] = dict(section)
	return {name: {key: _plain(value) for key, value in section.items()} for name, section in sections.items()}


def format_run_settings(sections: Sections) -> str:
	r"""Console block: one ``[section]`` header, then one aligned ``key: value`` line per setting.

	Args:
	    sections: Output of :func:`run_settings`.

	Returns:
	    Multi-line text.
	"""
	width = max((len(key) for section in sections.values() for key in section), default=0)
	lines: List[str] = []
	for name, section in sections.items():
		lines.append(f"[{name}]")
		lines.extend(f"  {key:<{width}}: {_inline(value)}" for key, value in section.items())
	return "\n".join(lines)


def _inline(value: Any) -> str:
	r"""Value on one line (``{"initial": 2, ...}`` dictionaries as ``initial 2, lower 0.2, ...``).

	Args:
	    value: JSON-friendly value.

	Returns:
	    Text.
	"""
	if isinstance(value, dict):
		return ", ".join(f"{k} {v}" for k, v in cast(Dict[str, object], value).items()) or "{}"
	return str(value)


def write_json(path: Path, data: Mapping[str, Any]) -> Path:
	r"""Write ``data`` as indented JSON (folder created): ``run_settings.json``, ``identification.json``...

	Args:
	    path: JSON file.
	    data: JSON-friendly content (:func:`run_settings`, :func:`identification_summary`).

	Returns:
	    ``path``.
	"""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(data, indent=2))
	return path


def write_run_settings(path: Path, sections: Sections) -> Path:
	r"""Write the settings as JSON (:func:`write_json`).

	Args:
	    path: JSON file (e.g. ``<output_dir>/run_settings.json``).
	    sections: Output of :func:`run_settings`.

	Returns:
	    ``path``.
	"""
	return write_json(path, sections)


@dataclass(frozen=True)
class ParameterUnit:
	r"""Display of one identified parameter.

	Attributes:
	    symbol: Short name in the console summary (e.g. ``"E"``).
	    unit: SI unit (``"-"``: dimensionless).
	    si_factor: Factor from the simulation unit to SI (e.g. :math:`10^6` for MPa -> Pa).
	"""

	symbol: str
	unit: str = "-"
	si_factor: float = 1.0


def identification_summary(
	result: IdentificationResult,
	algorithm: str,
	n_ranks: int,
	units: Optional[Mapping[str, ParameterUnit]] = None,
	targets: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
	r"""Outcome of an identification, in SI: value (and target, :math:`e_p`) of each parameter, NLopt outcome.

	Args:
	    result: Identification result.
	    algorithm: NLopt algorithm name.
	    n_ranks: MPI ranks of each simulation.
	    units: Display of each parameter; missing: its name, ``"-"``, factor 1.
	    targets: Known values in the simulation units (synthetic data); missing: no target nor error.

	Returns:
	    JSON-friendly summary (``parameters``, ``objective``, ``algorithm``, ``nlopt``, ``n_evaluations``,
	    ``n_failures``, ``n_ranks``, ``wall_time_s``).
	"""
	parameters: Dict[str, Dict[str, Any]] = {}
	for name, value in result.parameters.items():
		display = (units or {}).get(name, ParameterUnit(symbol=name))
		entry: Dict[str, Any] = {
			"symbol": display.symbol,
			"unit": display.unit,
			"identified": display.si_factor * value,
		}
		target = (targets or {}).get(name)
		if target is not None:
			entry["target"] = display.si_factor * target
			entry["relative_error"] = (value - target) / target if target != 0.0 else None
		parameters[name] = entry
	return {
		"parameters": parameters,
		"objective": result.objective,
		"algorithm": algorithm,
		"nlopt": result.message,
		"n_evaluations": result.n_evaluations,
		"n_failures": result.n_failures,
		"n_ranks": n_ranks,
		"wall_time_s": result.wall_time,
	}


def format_identification_summary(summary: Mapping[str, Any]) -> str:
	r"""Console text of :func:`identification_summary` (module docstring).

	Args:
	    summary: Output of :func:`identification_summary`.

	Returns:
	    Multi-line text.
	"""
	parameters: Dict[str, Dict[str, Any]] = summary["parameters"]
	width = max([len("J"), *(len(entry["symbol"]) for entry in parameters.values())])
	lines = [
		f"Identification {summary['algorithm']}: {summary['nlopt']}, {summary['n_evaluations']} evaluations "
		f"({summary['n_failures']} failed) on {summary['n_ranks']} MPI ranks in "
		f"{format_duration(summary['wall_time_s'])}"
	]
	for entry in parameters.values():
		line = f"  {entry['symbol']:<{width}} = {entry['identified']:.4e} {entry['unit']:<4}"
		if "target" in entry:
			error = entry["relative_error"]
			error_text = "n/a" if error is None else f"{100.0 * error:+.2f} %"
			line += f"  (target {entry['target']:.4e} {entry['unit']}, error {error_text})"
		lines.append(line)
	lines.append(f"  {'J':<{width}} = {summary['objective']:.3e}")
	return "\n".join(lines)
