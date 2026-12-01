r"""Subprocess entry point of :class:`~fenicsoft.optimisation.runner.MpiRunner`.

.. code-block:: text

	mpirun -n N python3 -m fenicsoft.optimisation <run_dir>

Runs :func:`~fenicsoft.optimisation.execution.run_from_folder` on every rank, then ends the process with its exit code
(0: success, 1: failure) through :func:`fenicsoft.io.exit_now` (no interpreter teardown).
"""

from fenicsoft.io.process import exit_now

from .execution import run_from_folder

if __name__ == "__main__":
	exit_now(run_from_folder())
