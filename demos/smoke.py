r"""Smoke run of a demo script: one converged increment per time step, then the script goes on as usual.

Used by ``demos/run_demos.sh`` (``make demos``) to check that a change did not break a demo, in minutes instead of
hours. The script runs unchanged (``runpy``); only :class:`dolfin_mech.core.TimeIntegrator` (hence
:class:`~fenicsoft.integration.DecimatedTimeIntegrator`) is patched:

* each step :math:`[t_{ini}, t_{fin}]` ends at its first converged increment :math:`t_1 = t_{ini} + \Delta t`, by
  setting :math:`t_{fin} \leftarrow t_1` once the solve has converged on every rank. The load is the one of a full run
  at :math:`t_1` (:math:`t_{step} = (t_1 - t_{ini})/(t_{fin} - t_{ini})` is computed before the solve), then the
  writes, QOIs and the next step run normally, as does everything after the time loop (checkpoints,
  post-processing);
* every ``integrate`` that returns False marks the run failed, even if the demo ignores it (exit code 1);
* ``--max-integrations N`` stops the script after its N-th time integration (:class:`SmokeDone`, exit code 0), for
  demos that integrate in a loop (parameter identification);
* the process ends right after the script (:func:`exit_now`): no interpreter teardown, whose collective PETSc/dolfin
  destructors can deadlock under MPI once the demo is over; an exception aborts every rank (exit code 1) instead of
  leaving the other ranks waiting.

Usage::

	cd demos/<demo> && python3 <path to>/demos/smoke.py [--max-integrations N] main.py [script arguments]
	mpirun -np 2 python3 <path to>/demos/smoke.py main.py
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import dolfin_mech
from mpi4py import MPI


class SmokeDone(BaseException):
	"""Raised after ``--max-integrations`` time integrations: the smoke run is complete (not an error).

	A ``BaseException``, so that the ``except Exception`` blocks of a demo do not catch it.
	"""


def patch_time_integrator(max_integrations: Optional[int] = None) -> Dict[str, int]:
	r"""Make every :class:`dolfin_mech.core.TimeIntegrator` stop each step at its first converged increment.

	Args:
	    max_integrations: Raise :class:`SmokeDone` after this many ``integrate`` calls; None: no limit.

	Returns:
	    Counters, updated during the run: ``integrations``, ``failed`` (``integrate`` returned False) and ``steps``
	    (steps ended early).
	"""
	counters = {"integrations": 0, "failed": 0, "steps": 0}
	original_init = dolfin_mech.core.TimeIntegrator.__init__

	def init(self: Any, *args: Any, **kwargs: Any) -> None:
		original_init(self, *args, **kwargs)
		solve = self.solver.solve
		integrate = self.integrate  # bound method of the actual class (subclass overrides included)

		def solve_first_increment(k_step: int, k_t: int, dt: float, t: float) -> Tuple[bool, int]:
			success, n_iter = solve(k_step, k_t, dt, t)
			if MPI.COMM_WORLD.allreduce(1 if success else 0, op=MPI.MIN):
				self.step.t_fin = t  # the loop sees t = t_fin: end of step
				counters["steps"] += 1
			return success, n_iter

		def counted_integrate() -> bool:
			success = integrate()
			counters["integrations"] += 1
			if not success:
				counters["failed"] += 1
			if max_integrations is not None and counters["integrations"] >= max_integrations:
				raise SmokeDone
			return success

		self.solver.solve = solve_first_increment
		self.integrate = counted_integrate

	dolfin_mech.core.TimeIntegrator.__init__ = init
	return counters


def main(argv: Optional[Sequence[str]] = None) -> int:
	"""Run a demo script in smoke mode.

	Args:
	    argv: ``[--max-integrations N] script [script arguments]``; default ``sys.argv[1:]``.

	Returns:
	    0 if every time integration succeeded, 1 otherwise.
	"""
	parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	parser.add_argument("--max-integrations", type=int, default=None, help="Stop after N time integrations.")
	parser.add_argument("script", type=Path, help="Demo script, run as __main__.")
	parser.add_argument("script_args", nargs=argparse.REMAINDER, help="Arguments of the script.")
	args = parser.parse_args(argv)

	counters = patch_time_integrator(args.max_integrations)
	script = args.script.resolve()
	if MPI.COMM_WORLD.rank == 0:
		print(f"[smoke] {script} {args.script_args}: MPI size {MPI.COMM_WORLD.size}", flush=True)
	sys.argv = [str(script), *args.script_args]
	sys.path[0] = str(script.parent)  # as `python3 script.py`
	try:
		runpy.run_path(str(script), run_name="__main__")
	except SmokeDone:
		pass
	except Exception:  # one failing rank would leave the others waiting: abort them all
		traceback.print_exc()
		sys.stdout.flush()
		sys.stderr.flush()
		MPI.COMM_WORLD.Abort(1)

	messages: List[str] = [f"{key}={value}" for key, value in counters.items()]
	if MPI.COMM_WORLD.rank == 0:
		print(f"[smoke] {script.name}: " + ", ".join(messages), flush=True)
	return 1 if counters["failed"] else 0


def exit_now(code: int) -> None:
	"""End the process with ``code`` once every rank is here, without the interpreter teardown.

	Barrier, ``MPI_Finalize``, then ``os._exit``: the remaining dolfin/PETSc objects are not destroyed one by one
	(their collective destructors, called in a rank-dependent order, can hang after the demo has finished).

	Args:
	    code: Exit code.
	"""
	sys.stdout.flush()
	sys.stderr.flush()
	MPI.COMM_WORLD.Barrier()
	MPI.Finalize()
	os._exit(code)


if __name__ == "__main__":
	exit_now(main())
