r"""Readable record of what an identification was launched with: ``run_settings.json`` and a console block.

One file per run, written before the first simulation, so that several runs (e.g. on a cluster) can be told apart
at a glance:

.. code-block:: text

	[environment]
	  date           : 2026-11-04T11:52:03
	  host           : asimov
	  ...
	[runner]
	  n_ranks        : 4
	  command        : mpirun -n 4 python3 .../simulation.py --parameters <run_dir>/parameters.json ...
	                   (<run_dir>: evaluations/eval_<k>)
	[optimiser]
	  algorithm      : LN_NELDERMEAD
	  max_evaluations: 80
	  ...
	[parameters]
	  young          : initial 2, bounds [0.2, 5]

Sections: ``environment`` (date, host, user, Python, ``fenicsoft`` and ``nlopt`` versions, working directory),
``runner`` (ranks, time-out, full command), ``optimiser`` (every :class:`~.identification.NloptSettings` field),
``penalty`` (failure handling), ``parameters`` (initial guess and bounds), then the caller's own sections (command
line, model inputs...).
"""

import dataclasses
import getpass
import importlib.metadata
import json
import os
import platform
import socket
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, cast

from .identification import Identification, NloptSettings
from .runner import MpiRunner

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
	    identification: Objective (parameters, runner, penalty).
	    settings: NLopt settings.
	    extra: Caller's sections (e.g. ``{"command_line": vars(args), "inputs": dataclasses.asdict(inputs)}``),
	        appended after the standard ones.

	Returns:
	    Sections of JSON-friendly values.
	"""
	runner = identification.runner
	if isinstance(runner, MpiRunner):
		runner_section: Dict[str, Any] = {
			"n_ranks": runner.n_ranks,
			"timeout_s": runner.timeout,
			"environment": dict(runner.environment or {}),
			"command": " ".join(runner.command(Path("<run_dir>"))),
		}
	else:
		runner_section = {"runner": repr(runner)}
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
		"runner": runner_section,
		"optimiser": dataclasses.asdict(settings),
		"penalty": {
			"failure_factor": identification.failure_factor,
			"failure_value": identification.failure_value,
		},
		"parameters": {
			p.name: {"initial": p.initial, "lower": p.lower, "upper": p.upper} for p in identification.parameters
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


def write_run_settings(path: Path, sections: Sections) -> Path:
	r"""Write the sections as JSON (folder created).

	Args:
	    path: JSON file (e.g. ``<output_dir>/run_settings.json``).
	    sections: Output of :func:`run_settings`.

	Returns:
	    ``path``.
	"""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(sections, indent=2))
	return path
