r"""Fake workers of the optimisation unit tests (importable: the subprocess rebuilds them from ``worker.json``).

:class:`FakeWorker` writes ``rank<r>.txt`` and, by ``mode``: returns :math:`\{x: [p_x], t: [0, 1]\}` (``ok``), raises
:class:`~fenicsoft.optimisation.SimulationError` (``fail``), raises ``RuntimeError`` on the last rank (``raise``),
sleeps past the time-out (``sleep``), or returns something that is not an output mapping (``bad_outputs``).
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from fenicsoft.optimisation.worker import SimulationError, Worker


@dataclass(frozen=True)
class FakeWorker(Worker):
	r"""Worker of the module docstring.

	Attributes:
	    mode: Behaviour.
	"""

	mode: str = "ok"

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Any:
		r"""Behave as ``mode`` says.

		Args:
		    parameters: Must contain ``"x"``.
		    output_dir: Run folder.

		Returns:
		    :math:`\{x: [p_x], t: [0, 1]\}` (``ok``), ``3`` (``bad_outputs``).

		Raises:
		    SimulationError: ``fail``.
		    RuntimeError: ``raise``, on the last rank.
		"""
		from mpi4py import MPI

		comm = MPI.COMM_WORLD
		(output_dir / f"rank{comm.rank}.txt").write_text(repr(parameters["x"]))
		if self.mode == "fail":
			raise SimulationError("did not converge")
		if self.mode == "raise" and comm.rank == comm.size - 1:
			raise RuntimeError("boom")
		if self.mode == "sleep":
			time.sleep(120)
		if self.mode == "bad_outputs":
			return 3
		return {"x": [parameters["x"]], "t": (0.0, 1.0)}


@dataclass(frozen=True)
class SettingsWorker(Worker):
	r"""Worker with every kind of JSON-friendly setting (round trip of :meth:`Worker.spec`).

	Attributes:
	    mesh: A path.
	    times: A tuple of floats.
	    pair: A fixed-size tuple (path, int).
	    reference: An optional path.
	    label: Text.
	    flag: A boolean.
	    extra: A mapping (kept as is).
	"""

	mesh: Path
	times: Tuple[float, ...] = (0.0, 1.0)
	pair: Tuple[Path, int] = (Path("a"), 1)
	reference: Optional[Path] = None
	label: str = "x"
	flag: bool = False
	extra: Mapping[str, float] = field(default_factory=lambda: {"k": 1.0})

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, Any]:
		r"""Return the parameters.

		Args:
		    parameters: Parameters.
		    output_dir: Run folder (unused).

		Returns:
		    ``{name: [value]}``.
		"""
		return {name: [value] for name, value in parameters.items()}


@dataclass(frozen=True)
class ArrayWorker(Worker):
	r"""Worker whose setting is not JSON-friendly (a set): :meth:`Worker.spec` refuses it.

	Attributes:
	    values: A set.
	"""

	values: frozenset[float] = frozenset({1.0})

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, Any]:
		r"""Never called.

		Args:
		    parameters: Parameters.
		    output_dir: Run folder.

		Returns:
		    Nothing useful.
		"""
		return {}  # pragma: no cover


class PlainWorker(Worker):
	r"""Worker that is not a dataclass: needs its own ``settings`` / ``from_spec``."""

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, Any]:
		r"""Return a constant.

		Args:
		    parameters: Parameters.
		    output_dir: Run folder.

		Returns:
		    ``{"y": [1]}``.
		"""
		return {"y": [1.0]}  # pragma: no cover


class NotAWorker:
	r"""A class that is not a :class:`Worker` (``load_worker`` refuses it)."""


@dataclass(frozen=True)
class QuadraticWorker(Worker):
	r"""Output :math:`J = (a - a^\star)^2 + (b - b^\star)^2`; :class:`SimulationError` for :math:`a >` ``fail_above``.

	Attributes:
	    optimum: :math:`(a^\star, b^\star)`.
	    fail_above: Failure region :math:`a > a_f`.
	"""

	optimum: Tuple[float, float] = (1.0, 2.0)
	fail_above: float = 2.5

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, Any]:
		r"""Return :math:`J`, or fail in the failure region.

		Args:
		    parameters: :math:`\{a, b\}`.
		    output_dir: Run folder (unused).

		Returns:
		    ``{"J": [J]}``.

		Raises:
		    SimulationError: :math:`a >` ``fail_above``.
		"""
		a, b = parameters["a"], parameters["b"]
		if a > self.fail_above:
			raise SimulationError("simulation did not converge")
		return {"J": [(a - self.optimum[0]) ** 2 + (b - self.optimum[1]) ** 2]}
