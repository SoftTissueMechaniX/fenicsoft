r"""The :class:`Worker` interface: one simulation, parameters in, measured quantities out.

.. math::
	\text{simulate}: \ \mathbf p = (p_i)_i \ \longmapsto\ \{q_k(t_j)\}_{k, j}
	\qquad \text{(physical parameters by name} \to \text{1D arrays by name)}

A worker is what the user writes: a frozen dataclass holding the fixed settings of the model (mesh, measurement
times, options), whose :meth:`Worker.simulate` solves at the given parameters and returns the measured curves:

.. code-block:: python

        @dataclass(frozen=True)
        class BarWorker(Worker):
            mesh: Path
            times: Tuple[float, ...]

            def simulate(self, parameters, output_dir):
                ...  # build and solve the FE problem at parameters["young"]
                if not converged:
                    raise SimulationError("Newton did not converge")
                return {"time": t, "elongation": u}

A :class:`~fenicsoft.optimisation.runner.Runner` owns it and executes it (in-process, or on MPI ranks in a subprocess,
:mod:`.execution`); the :class:`~fenicsoft.optimisation.identification.Identification` turns its outputs into the
misfit :math:`J`.

**Contract.**

* ``simulate`` runs on every MPI rank; the return value of rank 0 is used (other ranks may return anything).
* Non-convergence: raise :class:`SimulationError` (on every rank: it is a collective decision, e.g. the time
  integrator's flag). Any other exception is a bug of the simulation: in a subprocess it aborts every rank (a rank
  left in a collective call would hang the run).
* The worker must live in an importable module (not ``__main__``) and its settings must survive a JSON round trip
  (``str``, numbers, ``bool``, ``Path``, tuples, ``None``): the subprocess rebuilds it from ``worker.json``
  (:mod:`.run_folder`). Override :meth:`Worker.settings` / :meth:`Worker.from_spec` for other fields.
"""

import dataclasses
import json
import sys
import typing
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy
from numpy.typing import ArrayLike


class SimulationError(Exception):
	r"""Clean failure of a simulation (e.g. non-convergence): the evaluation is penalised, the optimisation goes on."""


class Worker(ABC):
	r"""One simulation: ``simulate(parameters, output_dir) -> {name: 1D array}`` (module docstring)."""

	@abstractmethod
	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Mapping[str, ArrayLike]:
		r"""Solve at ``parameters``, write the worker's own files in ``output_dir``, return the measured quantities.

		Args:
		    parameters: Physical parameters by name.
		    output_dir: Run folder (exists).

		Returns:
		    Measured quantities: 1D arrays by name (e.g. ``{"time": t, "settlement": u}``).

		Raises:
		    SimulationError: Non-convergence (any other exception is a bug).
		"""

	def settings(self) -> Dict[str, Any]:
		r"""Settings of the worker, JSON-friendly (default: the dataclass fields).

		Returns:
		    ``{field: value}``, paths as text and tuples as lists.

		Raises:
		    TypeError: Not a dataclass (override this method and :meth:`from_spec`), or a field not JSON-friendly.
		"""
		if not dataclasses.is_dataclass(self):
			raise TypeError(f"{type(self).__name__}: not a dataclass, override settings() and from_spec().")
		return {field.name: _to_json(getattr(self, field.name)) for field in dataclasses.fields(self)}

	@classmethod
	def from_spec(cls, settings: Mapping[str, Any]) -> "Worker":
		r"""Worker from its :meth:`settings` (default: the dataclass fields, converted by their type hints).

		Args:
		    settings: Output of :meth:`settings`, after a JSON round trip.

		Returns:
		    The worker.
		"""
		hints = typing.get_type_hints(cls)
		return cls(**{name: _from_json(value, hints.get(name, Any)) for name, value in settings.items()})

	def spec(self) -> Dict[str, Any]:
		r"""Content of ``worker.json``: class, folder to put on ``sys.path`` to import it, settings.

		Returns:
		    ``{"class": "module:QualName", "sys_path": folder, "settings": {...}}``.

		Raises:
		    ValueError: Class defined in ``__main__`` or in a function, or settings that do not survive a JSON round
		        trip (the subprocess would run another worker).
		"""
		cls = type(self)
		if cls.__module__ == "__main__" or "<locals>" in cls.__qualname__:
			raise ValueError(f"{cls.__qualname__}: define the worker in an importable module, not in __main__.")
		module_file = getattr(sys.modules[cls.__module__], "__file__", None)
		if module_file is None:
			raise ValueError(f"{cls.__module__}: module without a file, cannot be imported by a subprocess.")
		settings = json.loads(json.dumps(self.settings()))
		if dataclasses.is_dataclass(self) and cls.from_spec(settings) != self:
			raise ValueError(f"{cls.__qualname__}: settings change through JSON, use str/numbers/Path/tuples.")
		return {
			"class": f"{cls.__module__}:{cls.__qualname__}",
			"sys_path": str(Path(module_file).resolve().parents[cls.__module__.count(".")]),
			"settings": settings,
		}


def _to_json(value: Any) -> Any:
	r"""JSON value of a worker setting.

	Args:
	    value: ``None``, ``bool``, number, ``str``, ``Path``, numpy scalar, or tuple/list/dict of them.

	Returns:
	    The JSON value (paths as text, tuples as lists).

	Raises:
	    TypeError: Other type.
	"""
	if value is None or isinstance(value, (bool, int, float, str)):
		return value
	if isinstance(value, Path):
		return str(value)
	if isinstance(value, numpy.generic):
		return value.item()
	if isinstance(value, (list, tuple)):
		return [_to_json(item) for item in typing.cast(Sequence[Any], value)]
	if isinstance(value, Mapping):
		return {str(k): _to_json(v) for k, v in typing.cast(Mapping[Any, Any], value).items()}
	raise TypeError(f"Worker setting of type {type(value).__name__} is not JSON-friendly.")


def _from_json(value: Any, hint: Any) -> Any:
	r"""Setting from its JSON value, by type hint: ``Path``, tuples (also inside ``Optional``), else as is.

	Args:
	    value: JSON value.
	    hint: Type hint of the field.

	Returns:
	    The setting.
	"""
	if value is None:
		return None
	origin, args = typing.get_origin(hint), typing.get_args(hint)
	if origin is typing.Union:
		non_none = [arg for arg in args if arg is not type(None)]
		return _from_json(value, non_none[0]) if len(non_none) == 1 else value
	if hint is Path:
		return Path(value)
	if origin is tuple and isinstance(value, list):
		items = typing.cast(list[Any], value)
		if len(args) == 2 and args[1] is Ellipsis:
			return tuple(_from_json(item, args[0]) for item in items)
		if len(args) == len(items):
			return tuple(_from_json(item, arg) for item, arg in zip(items, args))
		return tuple(items)
	return value
