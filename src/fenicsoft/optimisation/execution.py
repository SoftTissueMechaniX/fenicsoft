r"""Execution of one run of a :class:`~fenicsoft.optimisation.worker.Worker`, in-process or on MPI ranks.

.. math::
	s = \min_r s_r, \qquad s_r = \text{no } SimulationError \text{ on rank } r
	\ (\text{and valid outputs on rank } 0)

.. code-block:: text

	SerialRunner.run ----------------------> run_worker(worker, p, run_dir)            this process
	MpiRunner.run --> mpirun -n N python3 -m fenicsoft.optimisation <run_dir>
	                    __main__ --> run_from_folder(run_dir) --> run_worker(..., comm)  every rank
	                             --> fenicsoft.io.exit_now(code)

* :func:`run_worker`: ``worker.simulate``, the collective success flag, ``outputs.json`` then ``status.json``
  (rank 0); common to both runners.
* :func:`run_from_folder`: the subprocess side of :class:`~fenicsoft.optimisation.runner.MpiRunner`, rebuilds the
  worker and its parameters from the run folder (:mod:`.run_folder`) and runs it on ``MPI.COMM_WORLD``.
"""

import argparse
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

from .run_folder import (
	FAILURE_FILE,
	Outputs,
	check_outputs,
	load_worker,
	read_parameters,
	write_outputs,
	write_status,
)
from .worker import SimulationError, Worker


class Communicator(Protocol):
	r"""What :func:`run_worker` needs of an MPI communicator (``mpi4py.MPI.Comm``)."""

	@property
	def rank(self) -> int:
		r"""Rank of this process."""
		...  # pragma: no cover (protocol: no body)

	def allgather(self, sendobj: Any) -> Sequence[Any]:
		r"""Values of every rank.

		Args:
		    sendobj: Value of this rank.

		Returns:
		    Values, by rank.
		"""
		...  # pragma: no cover (protocol: no body)


@dataclass(frozen=True)
class WorkerOutcome:
	r"""Result of :func:`run_worker` on one rank.

	Attributes:
	    success: Converged on every rank, valid outputs.
	    message: Diagnostic.
	    outputs: Checked outputs on rank 0 if success, else None.
	"""

	success: bool
	message: str
	outputs: Optional[Outputs] = None


def run_worker(
	worker: Worker, parameters: Mapping[str, float], run_dir: Path, comm: Optional[Communicator] = None
) -> WorkerOutcome:
	r"""Run ``worker.simulate`` and write ``outputs.json`` then ``status.json`` (rank 0).

	Success :math:`= \min_r s_r` over the ranks, :math:`s_r` = no
	:class:`~fenicsoft.optimisation.worker.SimulationError` on rank :math:`r` (and valid outputs on rank 0). Other
	exceptions propagate: the caller aborts (subprocess) or records them (in-process).

	Args:
	    worker: Worker.
	    parameters: Physical parameters by name.
	    run_dir: Run folder.
	    comm: MPI communicator; None: one process.

	Returns:
	    Outcome of this rank.
	"""
	run_dir = Path(run_dir)
	run_dir.mkdir(parents=True, exist_ok=True)
	rank = 0 if comm is None else comm.rank
	raw: object = None
	outputs: Optional[Outputs] = None
	message = "converged"
	try:
		raw = worker.simulate({name: float(value) for name, value in parameters.items()}, run_dir)
		success = True
	except SimulationError as failure:
		success, message = False, str(failure) or "simulation failed"
	if success and rank == 0:
		try:
			outputs = check_outputs(raw)
		except ValueError as error:
			success, message = False, f"invalid outputs: {error}"
	if comm is not None:
		all_success = min(int(flag) for flag in comm.allgather(int(success))) == 1
		if success and not all_success:
			message = "simulation failed on another rank"
		success = all_success
	if rank == 0:
		if success and outputs is not None:
			write_outputs(run_dir, outputs)
		write_status(run_dir, success, message)
	return WorkerOutcome(success, message, outputs if success else None)


def run_from_folder(argv: Optional[Sequence[str]] = None) -> int:
	r"""Run the worker of a run folder on ``MPI.COMM_WORLD``: ``python3 -m fenicsoft.optimisation <run_dir>``.

	Rebuilds the worker from ``<run_dir>/worker.json``, reads ``parameters.json``, runs :func:`run_worker` on every
	rank (``outputs.json``, ``status.json``). An exception on any rank writes its traceback to
	``failure_rank<r>.txt`` and aborts every rank (the others would wait forever in a collective call). The same
	command replays a run by hand, e.g. to debug a failed evaluation on a cluster.

	Args:
	    argv: ``[run_dir]``; default ``sys.argv[1:]``.

	Returns:
	    Exit code: 0 on success, 1 otherwise (an exception aborts every rank and does not return).
	"""
	from mpi4py import MPI

	from fenicsoft.io import configure_logging

	parser = argparse.ArgumentParser(description="Run the worker of an identification run folder.")
	parser.add_argument("run_dir", type=Path, help="Folder with worker.json and parameters.json.")
	run_dir: Path = parser.parse_args(argv).run_dir.resolve()
	comm = MPI.COMM_WORLD
	configure_logging(comm.rank)
	try:
		outcome = run_worker(load_worker(run_dir), read_parameters(run_dir), run_dir, comm)
	except Exception:  # one failing rank would leave the others waiting: abort them all
		text = traceback.format_exc()
		(run_dir / FAILURE_FILE.format(rank=comm.rank)).write_text(text)
		sys.stderr.write(text)
		sys.stdout.flush()
		sys.stderr.flush()
		comm.Abort(1)
		return 1  # pragma: no cover (Abort does not return)
	return 0 if outcome.success else 1
