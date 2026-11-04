r"""Worker side of :class:`~fenicsoft.optimisation.runner.MpiRunner`: the simulation script, under ``mpirun``.

A simulation script only defines ``simulate(parameters, output_dir) -> bool`` and ends with

.. code-block:: python

        if __name__ == "__main__":
            exit_now(run_worker(simulate))

:func:`run_worker` reads ``--parameters`` / ``--output-dir``, calls ``simulate`` on every rank and writes
``status.json`` (rank 0). ``simulate`` returning False (e.g. Newton did not converge) is a clean failure (exit code
1); an exception on any rank writes its traceback to ``failure_rank<r>.txt`` and aborts every rank (a rank left in
a collective call would otherwise hang the run). :func:`exit_now` skips the interpreter teardown, whose collective
PETSc/dolfin destructors can deadlock once the run is over.
"""

import argparse
import json
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from .runner import FAILURE_FILE, STATUS_FILE

#: Signature of a simulation: ``simulate(parameters, output_dir) -> converged``.
Simulate = Callable[[Dict[str, float], Path], bool]


@dataclass(frozen=True)
class WorkerArguments:
	r"""Command-line inputs of a worker.

	Attributes:
	    parameters: Physical parameters by name (``--parameters`` JSON file).
	    output_dir: Output folder (``--output-dir``).
	    extra: Remaining arguments, for the script.
	"""

	parameters: Dict[str, float]
	output_dir: Path
	extra: List[str]


def parse_worker_arguments(argv: Optional[Sequence[str]] = None) -> WorkerArguments:
	r"""Parse ``--parameters FILE --output-dir DIR [extra]``.

	Args:
	    argv: Arguments; default ``sys.argv[1:]``.

	Returns:
	    Parsed inputs.
	"""
	parser = argparse.ArgumentParser(description="Simulation worker of an identification.")
	parser.add_argument("--parameters", type=Path, required=True, help="JSON file {name: value}.")
	parser.add_argument("--output-dir", type=Path, required=True, help="Output folder.")
	args, extra = parser.parse_known_args(argv)
	parameters = {str(k): float(v) for k, v in json.loads(args.parameters.read_text()).items()}
	return WorkerArguments(parameters=parameters, output_dir=args.output_dir, extra=list(extra))


def write_status(output_dir: Path, success: bool, message: str, rank: int = 0) -> None:
	r"""Write ``status.json`` atomically (temporary file then rename), on rank 0 only.

	Args:
	    output_dir: Output folder.
	    success: Simulation converged.
	    message: Short diagnostic.
	    rank: Rank of the calling process.
	"""
	if rank != 0:
		return
	output_dir.mkdir(parents=True, exist_ok=True)
	temporary = output_dir / (STATUS_FILE + ".tmp")
	temporary.write_text(json.dumps({"success": bool(success), "message": message}))
	os.replace(temporary, output_dir / STATUS_FILE)


def run_worker(simulate: Simulate, argv: Optional[Sequence[str]] = None) -> int:
	r"""Run ``simulate`` on every rank and report the outcome in ``status.json``.

	The success is the minimum over the ranks (a False on one rank is a failure). On an exception: traceback in
	``failure_rank<r>.txt`` and ``MPI.COMM_WORLD.Abort(1)`` (never returns).

	Args:
	    simulate: ``simulate(parameters, output_dir) -> converged``.
	    argv: Arguments; default ``sys.argv[1:]``.

	Returns:
	    Exit code: 0 if converged, 1 otherwise.
	"""
	from mpi4py import MPI  # imported here: the driver process never needs it

	args = parse_worker_arguments(argv)
	comm = MPI.COMM_WORLD
	args.output_dir.mkdir(parents=True, exist_ok=True)
	try:
		converged = bool(simulate(args.parameters, args.output_dir))
	except Exception:  # one failing rank would leave the others waiting: abort them all
		text = traceback.format_exc()
		(args.output_dir / FAILURE_FILE.format(rank=comm.rank)).write_text(text)
		sys.stderr.write(text)
		sys.stdout.flush()
		sys.stderr.flush()
		comm.Abort(1)
		return 1  # pragma: no cover (Abort does not return)
	converged = bool(comm.allreduce(int(converged), op=MPI.MIN))
	write_status(args.output_dir, converged, "converged" if converged else "simulation did not converge", comm.rank)
	return 0 if converged else 1


def exit_now(code: int) -> None:
	r"""End the process with ``code`` once every rank is here, without the interpreter teardown.

	Barrier, ``MPI_Finalize``, then ``os._exit``.

	Args:
	    code: Exit code.
	"""
	from mpi4py import MPI

	sys.stdout.flush()
	sys.stderr.flush()
	MPI.COMM_WORLD.Barrier()
	MPI.Finalize()
	os._exit(code)
