r"""Parameter identification: serial NLopt driver, one simulation per evaluation (in-process or on MPI ranks).

Three pieces, one interface each:

.. code-block:: text

	Worker   simulate(p, run_dir) -> {name: array}           the model (user: a frozen dataclass)
	Runner   run(p, run_dir) -> RunResult(outputs)            where its worker runs: SerialRunner | MpiRunner
	cost     cost(outputs) -> J                               the misfit (user, e.g. curve_rmse)

	NLopt -> Identification.evaluate(p)
	           result = runner.run(p, evaluations/eval_<k>)
	           J = cost(result.outputs)   (penalty if the run failed)
	           EvaluationLog (evaluations.csv): every p, J, status

	MpiRunner:  driver --worker.json, parameters.json--> mpirun -n N python3 -m fenicsoft.optimisation <run_dir>
	            driver <--outputs.json, status.json-----  (run_from_folder -> run_worker on every rank)

* :mod:`.worker`: :class:`Worker` (abstract), :class:`SimulationError`.
* :mod:`.execution`: one run of a worker, :func:`run_worker` (both runners), :func:`run_from_folder` (subprocess side
  of :class:`MpiRunner`, called by ``__main__``).
* :mod:`.runner`: :class:`Runner` protocol, :class:`SerialRunner`, :class:`MpiRunner` (``mpirun``, time-out, logs);
  a runner owns its worker.
* :mod:`.run_folder`: files of one run (human-readable record, the only transport across ``mpirun``).
* :mod:`.parameters`: bounded parameters and their unit-box scaling.
* :mod:`.error`: interpolation of the reference curve and (scaled) RMSE.
* :mod:`.evaluation_log`: CSV history of the evaluations.
* :mod:`.report`: settings of a run (``run_settings.json``) and SI summary of its outcome (``identification.json``).
* :mod:`.identification`: :class:`Identification` (objective, failures, extra runs) and :func:`run_nlopt` (any
  derivative-free NLopt algorithm, ``LN_*`` / ``GN_*``).

The modules import neither ``dolfin`` nor ``mpi4py`` at import time: the driver stays a plain serial process (unless
a :class:`SerialRunner` runs a ``dolfin`` worker in it).
"""

from .error import combined_rmse, curve_rmse, interpolate_reference, rmse
from .evaluation_log import EvaluationLog, EvaluationRecord, EvaluationStatus, read_evaluation_log
from .execution import WorkerOutcome, run_from_folder, run_worker
from .identification import NEEDS_LOCAL_ALGORITHM, Identification, IdentificationResult, NloptSettings, run_nlopt
from .parameters import BoundedParameter, FloatArray, from_unit_vector, initial_values, to_unit_vector
from .report import (
	ParameterUnit,
	format_identification_summary,
	format_run_settings,
	identification_summary,
	run_settings,
	write_json,
	write_run_settings,
)
from .run_folder import Outputs, read_outputs, read_parameters, read_status, run_directory
from .runner import (
	MpiRunner,
	Runner,
	RunResult,
	SerialRunner,
	clean_mpi_environment,
	format_duration,
	format_parameters,
	mpirun_flags,
)
from .worker import SimulationError, Worker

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
	"Outputs",
	"ParameterUnit",
	"RunResult",
	"Runner",
	"SerialRunner",
	"SimulationError",
	"Worker",
	"WorkerOutcome",
	"clean_mpi_environment",
	"combined_rmse",
	"curve_rmse",
	"format_duration",
	"format_identification_summary",
	"format_parameters",
	"format_run_settings",
	"from_unit_vector",
	"identification_summary",
	"initial_values",
	"interpolate_reference",
	"mpirun_flags",
	"read_evaluation_log",
	"read_outputs",
	"read_parameters",
	"read_status",
	"rmse",
	"run_directory",
	"run_nlopt",
	"run_from_folder",
	"run_settings",
	"run_worker",
	"to_unit_vector",
	"write_json",
	"write_run_settings",
]
