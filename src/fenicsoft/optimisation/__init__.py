r"""Parameter identification: serial NLopt driver, simulations on MPI ranks in subprocesses.

.. code-block:: text

	driver (python3, 1 rank)                         worker (mpirun -n N python3 simulation.py)
	NLopt -> Identification.evaluate(p) ----------->  run_worker(simulate): FE solve on N ranks
	         | parameters.json, MpiRunner             | status.json, result files (.dat)
	         <-- RunResult --------------------------+
	         cost(run_dir) -> J  (error: scaled RMSE)
	         EvaluationLog (evaluations.csv): every p, J, status (failures included)

* :mod:`.parameters`: bounded parameters and their unit-box scaling.
* :mod:`.runner`: :class:`Runner` protocol; :class:`MpiRunner`, launch of one simulation (``mpirun``, time-out,
  logs, status).
* :mod:`.worker`: :func:`run_worker` / :func:`exit_now`, the simulation-script side.
* :mod:`.error`: interpolation of the reference curve and (scaled) RMSE.
* :mod:`.evaluation_log`: CSV history of the evaluations.
* :mod:`.report`: ``run_settings.json`` and console block of every setting a run was launched with.
* :mod:`.identification`: :class:`Identification` (objective, failures) and :func:`run_nlopt` (any derivative-free
  NLopt algorithm, ``LN_*`` / ``GN_*``).

The modules import neither ``dolfin`` nor ``mpi4py`` (:mod:`.worker` imports ``mpi4py`` inside its functions):
the driver stays a plain serial process.
"""

from .error import combined_rmse, curve_rmse, interpolate_reference, rmse
from .evaluation_log import EvaluationLog, EvaluationRecord, EvaluationStatus, read_evaluation_log
from .identification import NEEDS_LOCAL_ALGORITHM, Identification, IdentificationResult, NloptSettings, run_nlopt
from .parameters import BoundedParameter, FloatArray, from_unit_vector, initial_values, to_unit_vector
from .report import format_run_settings, run_settings, write_run_settings
from .runner import (
	MpiRunner,
	Runner,
	RunResult,
	clean_mpi_environment,
	format_duration,
	format_parameters,
	mpirun_flags,
	read_status,
	run_directory,
)
from .worker import WorkerArguments, exit_now, parse_worker_arguments, run_worker, write_status

__all__ = [
	"NEEDS_LOCAL_ALGORITHM",
	"BoundedParameter",
	"EvaluationLog",
	"EvaluationRecord",
	"EvaluationStatus",
	"FloatArray",
	"Identification",
	"IdentificationResult",
	"MpiRunner",
	"NloptSettings",
	"RunResult",
	"Runner",
	"WorkerArguments",
	"clean_mpi_environment",
	"combined_rmse",
	"curve_rmse",
	"exit_now",
	"format_duration",
	"format_parameters",
	"format_run_settings",
	"from_unit_vector",
	"initial_values",
	"interpolate_reference",
	"mpirun_flags",
	"parse_worker_arguments",
	"read_evaluation_log",
	"read_status",
	"rmse",
	"run_directory",
	"run_nlopt",
	"run_settings",
	"run_worker",
	"to_unit_vector",
	"write_run_settings",
	"write_status",
]
