r"""End of an MPI run: leave the process once every rank is done, without the interpreter teardown.

.. code-block:: text

	rank 0 ──┐
	rank 1 ──┼── Barrier ── MPI_Finalize ── os._exit(code)      (no atexit, no __del__ of PETSc/dolfin objects)
	rank r ──┘

A normal interpreter teardown destroys the remaining PETSc/dolfin objects (matrices, meshes, ``XDMFFile``), and some
destructors are collective: once the run is over, ranks reaching them in a different order can deadlock. Ending with
:func:`exit_now` skips them.

Note:
    ``os._exit`` neither flushes nor closes the files still open: close every ``XDMFFile`` (``with`` block or
    ``close()``) and Python file before the call. Standard output and error are flushed.

Usage, at the end of a script run under ``mpirun``:

.. code-block:: python

        if __name__ == "__main__":
            main()
            exit_now(0)
"""

import os
import sys


def exit_now(code: int) -> None:
	r"""End the process with ``code`` once every rank is here, without the interpreter teardown.

	Barrier, ``MPI_Finalize``, then ``os._exit`` (module docstring).

	Args:
	    code: Exit code.
	"""
	from mpi4py import MPI

	sys.stdout.flush()
	sys.stderr.flush()
	MPI.COMM_WORLD.Barrier()
	MPI.Finalize()
	os._exit(code)
