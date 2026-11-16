r"""Worker of the fast identification test: a polynomial curve computed in parallel (no FE).

.. math::
	q(t) = a\,t + b\,t^2, \qquad t \in \{t_j\}_j,

each rank evaluates :math:`q` on its share of the times (``t[rank::size]``), rank 0 gathers the curve: the run is a real
MPI computation, cheap enough for many evaluations. An importable module: the ``mpirun`` subprocess rebuilds the worker
from ``worker.json``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy

from fenicsoft.optimisation import FloatArray, Worker


@dataclass(frozen=True)
class PolynomialWorker(Worker):
	r""":math:`q(t) = a t + b t^2` at the given times, split over the ranks.

	Attributes:
	    times: :math:`t_j`.
	"""

	times: Tuple[float, ...]

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, FloatArray]:
		r"""Curve at :math:`(a, b)`.

		Args:
		    parameters: ``{"a": a, "b": b}``.
		    output_dir: Run folder (``rank<r>.txt``: number of times computed by each rank).

		Returns:
		    ``{"time": t, "q": q(t)}`` on rank 0.
		"""
		from mpi4py import MPI

		comm = MPI.COMM_WORLD
		a, b = parameters["a"], parameters["b"]
		times = numpy.asarray(self.times)
		local = numpy.arange(comm.rank, times.size, comm.size)
		(output_dir / f"rank{comm.rank}.txt").write_text(str(local.size))
		q = numpy.zeros(times.size)
		q[local] = a * times[local] + b * times[local] ** 2
		total = numpy.zeros_like(q)
		comm.Reduce(q, total, op=MPI.SUM, root=0)
		return {"time": times, "q": total}
