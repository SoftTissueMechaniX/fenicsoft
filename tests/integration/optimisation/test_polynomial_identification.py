r"""Integration: the whole identification pipeline converges to known parameters (fast, no FE).

**Problem.** Find :math:`(a, b)` from the curve :math:`q^{ref}(t_j) = a^\star t_j + b^\star t_j^2`, :math:`t_j \in
[0, 1]`, :math:`(a^\star, b^\star) = (1.5, -0.7)`:

.. math::
	(a, b)^\star = \arg\min_{a \in [0, 3],\ b \in [-2, 2]} J(a, b), \qquad
	J = \widehat{\mathrm{RMSE}}\big(q(\cdot\,; a, b), q^{ref}\big)^2,

(squared, so that :math:`J` is a quadratic of :math:`(a, b)`), whose minimum :math:`J = 0` is reached at the target
only (:math:`t` and :math:`t^2` independent). The worker (``polynomial_worker.py``) computes :math:`q` split over the
MPI ranks; it is run in-process (:class:`~fenicsoft.optimisation.SerialRunner`) and in ``mpirun`` subprocesses on 2
ranks (:class:`~fenicsoft.optimisation.MpiRunner`), from the initial guess :math:`(2, 0.5)` with ``LN_BOBYQA``.

**Checks.** Identified :math:`(a, b)` within :math:`10^{-3}` of the target, :math:`J < 10^{-6}`, and the run folder
of the best evaluation holds the files of the record (``parameters.json``, ``outputs.json``, one ``rank<r>.txt`` per
rank).
"""

import shutil
from pathlib import Path
from typing import Any, Callable, List

import numpy
import pytest
from polynomial_worker import PolynomialWorker

from fenicsoft.optimisation import (
	BoundedParameter,
	Identification,
	MpiRunner,
	NloptSettings,
	Outputs,
	Runner,
	SerialRunner,
	Worker,
	curve_rmse,
	read_outputs,
	read_parameters,
	run_nlopt,
)

TARGET = {"a": 1.5, "b": -0.7}
TIMES = tuple(numpy.linspace(0.0, 1.0, 11).tolist())


def reference() -> Outputs:
	r"""Curve :math:`q^{ref}` at the target.

	Returns:
	    ``{"time": t, "q": q}``.
	"""
	t = numpy.asarray(TIMES)
	return {"time": t, "q": TARGET["a"] * t + TARGET["b"] * t**2}


def cost(outputs: Outputs) -> float:
	r""":math:`J`: squared scaled RMSE of :math:`q` against :math:`q^{ref}`.

	Args:
	    outputs: Worker outputs.

	Returns:
	    :math:`J`.
	"""
	ref = reference()
	return curve_rmse(outputs["time"], outputs["q"], ref["time"], ref["q"]) ** 2


def runners() -> List[Any]:
	r"""In-process runner, and two ranks in a subprocess (if ``mpirun`` exists).

	Returns:
	    ``pytest.param`` of each runner.
	"""
	two = pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not available")
	return [
		pytest.param(lambda worker: SerialRunner(worker), id="serial"),
		pytest.param(
			lambda worker: MpiRunner(worker, n_ranks=2, timeout=120.0), id="mpi2", marks=[two, pytest.mark.mpi]
		),
	]


@pytest.mark.parametrize("make_runner", runners())
def test_converges_to_the_known_optimum(tmp_path: Path, make_runner: Callable[[Worker], Runner]) -> None:
	r"""Known :math:`(a^\star, b^\star)` recovered, in-process and on 2 MPI ranks."""
	runner = make_runner(PolynomialWorker(times=TIMES))
	identification = Identification(
		parameters=[BoundedParameter("a", 2.0, 0.0, 3.0), BoundedParameter("b", 0.5, -2.0, 2.0)],
		runner=runner,
		cost=cost,
		output_dir=tmp_path,
	)
	result = run_nlopt(
		identification, NloptSettings(algorithm="LN_BOBYQA", max_evaluations=60, xtol_abs=1e-4, ftol_rel=None)
	)

	assert result.best is not None, result.message
	assert result.parameters["a"] == pytest.approx(TARGET["a"], abs=1e-3)
	assert result.parameters["b"] == pytest.approx(TARGET["b"], abs=1e-3)
	assert result.objective < 1e-6
	assert result.n_failures == 0

	best_dir = Path(result.best.run_dir)
	assert read_parameters(best_dir) == pytest.approx(result.parameters, rel=1e-15)
	outputs = read_outputs(best_dir)
	assert outputs is not None and cost(outputs) == pytest.approx(result.objective, rel=1e-12)
	n_ranks = getattr(runner, "n_ranks", 1)
	assert sum(int((best_dir / f"rank{r}.txt").read_text()) for r in range(n_ranks)) == len(TIMES)
