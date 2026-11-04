r"""CSV log of the objective evaluations of an identification, one row per evaluation, flushed at once.

Columns: ``evaluation, status, objective, <parameter names>, wall_time_s, run_dir, message``. A failed or timed-out
simulation is logged too (``objective`` = the penalty given to the optimiser), so the log is the full history of
the parameters, readable while the optimisation is running (or after a crash).
"""

import csv
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence

#: Columns written before the parameters.
LEADING_COLUMNS = ("evaluation", "status", "objective")
#: Columns written after the parameters.
TRAILING_COLUMNS = ("wall_time_s", "run_dir", "message")
#: Messages longer than this are truncated (one log row per evaluation stays readable).
MAX_MESSAGE_LENGTH = 300


class EvaluationStatus(str, Enum):
	r"""Outcome of one evaluation.

	Attributes:
	    SUCCESS: Simulation converged and objective computed.
	    FAILED: Simulation (or objective computation) failed: penalty returned to the optimiser.
	    TIMEOUT: Simulation killed after the runner time limit: penalty returned to the optimiser.
	"""

	SUCCESS = "success"
	FAILED = "failed"
	TIMEOUT = "timeout"


@dataclass(frozen=True)
class EvaluationRecord:
	r"""One evaluation of the objective.

	Attributes:
	    index: Evaluation number (from 1).
	    status: Outcome.
	    objective: Value returned to the optimiser (the penalty if not a success).
	    parameters: Physical parameter values by name.
	    wall_time: Wall-clock time of the simulation (s).
	    run_dir: Folder of the simulation outputs.
	    message: Short diagnostic (failure reason).
	"""

	index: int
	status: EvaluationStatus
	objective: float
	parameters: Dict[str, float]
	wall_time: float = 0.0
	run_dir: str = ""
	message: str = ""

	@property
	def succeeded(self) -> bool:
		r"""True if the simulation converged and the objective is finite."""
		return self.status is EvaluationStatus.SUCCESS and math.isfinite(self.objective)


def _one_line(message: str) -> str:
	"""Message on one line, truncated to :data:`MAX_MESSAGE_LENGTH` characters.

	Args:
	    message: Message.

	Returns:
	    Cleaned message.
	"""
	text = " ".join(message.split())
	return text if len(text) <= MAX_MESSAGE_LENGTH else text[: MAX_MESSAGE_LENGTH - 3] + "..."


class EvaluationLog:
	r"""Append-only CSV log of :class:`EvaluationRecord`, also kept in memory.

	Args:
	    path: CSV file (its folder is created; an existing file is overwritten).
	    parameter_names: Parameter columns, in order.
	"""

	def __init__(self, path: Path, parameter_names: Sequence[str]) -> None:
		r"""Create the file and write the header."""
		self.path = Path(path)
		self.parameter_names = list(parameter_names)
		self.records: List[EvaluationRecord] = []
		self.path.parent.mkdir(parents=True, exist_ok=True)
		with self.path.open("w", newline="") as stream:
			csv.writer(stream).writerow([*LEADING_COLUMNS, *self.parameter_names, *TRAILING_COLUMNS])

	def append(self, record: EvaluationRecord) -> None:
		r"""Write ``record`` as one row (file closed after the write: nothing lost on a crash).

		Args:
		    record: Evaluation.

		Raises:
		    KeyError: A parameter of the header is missing in ``record.parameters``.
		"""
		row = [
			record.index,
			record.status.value,
			repr(float(record.objective)),
			*(repr(float(record.parameters[name])) for name in self.parameter_names),
			f"{record.wall_time:.3f}",
			record.run_dir,
			_one_line(record.message),
		]
		with self.path.open("a", newline="") as stream:
			csv.writer(stream).writerow(row)
		self.records.append(record)

	@property
	def n_failures(self) -> int:
		r"""Number of evaluations that are not a success."""
		return sum(not record.succeeded for record in self.records)

	def best(self) -> Optional[EvaluationRecord]:
		r"""Successful record of lowest objective (the first one on a tie).

		Returns:
		    The record, or None if no evaluation succeeded.
		"""
		successes = [record for record in self.records if record.succeeded]
		return min(successes, key=lambda record: record.objective) if successes else None


def read_evaluation_log(path: Path) -> List[EvaluationRecord]:
	r"""Read a log written by :class:`EvaluationLog`.

	Args:
	    path: CSV file.

	Returns:
	    Records, in order.
	"""
	with Path(path).open(newline="") as stream:
		reader = csv.DictReader(stream)
		fields = reader.fieldnames or []
		names = [name for name in fields if name not in (*LEADING_COLUMNS, *TRAILING_COLUMNS)]
		return [
			EvaluationRecord(
				index=int(row["evaluation"]),
				status=EvaluationStatus(row["status"]),
				objective=float(row["objective"]),
				parameters={name: float(row[name]) for name in names},
				wall_time=float(row["wall_time_s"]),
				run_dir=row["run_dir"],
				message=row["message"],
			)
			for row in reader
		]
