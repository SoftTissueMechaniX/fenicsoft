r"""Subprocess side of :class:`~fenicsoft.optimisation.runner.MpiRunner`: run the worker of one run folder.

.. code-block:: text

	mpirun -n N python3 -m fenicsoft.optimisation <run_dir>

Rebuilds the worker from ``<run_dir>/worker.json``, reads ``parameters.json``, runs
:func:`~fenicsoft.optimisation.worker.run_worker` on every rank (``outputs.json``, ``status.json``), then exits with
code 0 (success) or 1. An exception on any rank writes its traceback to ``failure_rank<r>.txt`` and aborts every
rank. The same command replays a run by hand, e.g. to debug a failed evaluation on a cluster.
"""

import argparse
import sys
import traceback
from pathlib import Path
from typing import Optional, Sequence

from .run_folder import FAILURE_FILE, load_worker, read_parameters
from .worker import exit_now, run_worker


def main(argv: Optional[Sequence[str]] = None) -> int:
	r"""Run the worker of a run folder on ``MPI.COMM_WORLD``.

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


if __name__ == "__main__":  # pragma: no cover (run by mpirun)
	exit_now(main())
