r"""End of an MPI run: leave the process once every rank is done, without the interpreter teardown.

.. code-block:: text

	rank 0 ──┐
	rank 1 ──┼── Barrier ── PetscFinalize ── MPI_Finalize ── os._exit(code)
	rank r ──┘               (if PETSc is loaded)   (no atexit, no __del__ of PETSc/dolfin objects)

A normal interpreter teardown destroys the remaining PETSc/dolfin objects (matrices, meshes, ``XDMFFile``), and some
destructors are collective: once the run is over, ranks reaching them in a different order can deadlock. Ending with
:func:`exit_now` skips them.

PETSc is finalised before MPI, as dolfin does at a normal exit: ``PetscFinalize`` frees the MPI datatypes PETSc
created, otherwise MPICH reports them at ``MPI_Finalize`` (``yaksa: N leaked handle pool objects``).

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


def finalize_petsc() -> None:
	r"""``PetscFinalize`` (collective) if PETSc is loaded (``petsc4py`` or ``dolfin`` imported), else nothing.

	``petsc4py`` finalises only a PETSc that is initialised and not yet finalised, whoever initialised it (dolfin);
	it does not finalise MPI, which PETSc did not initialise.
	"""
	if "petsc4py.PETSc" not in sys.modules and "dolfin" not in sys.modules:
		return
	try:
		from petsc4py import PETSc
	except ImportError:  # dolfin built without petsc4py: nothing to finalise from Python
		return
	PETSc._finalize()  # pyright: ignore[reportPrivateUsage]  (petsc4py's atexit finaliser, skipped by os._exit)


def exit_now(code: int) -> None:
	r"""End the process with ``code`` once every rank is here, without the interpreter teardown.

	Barrier, ``PetscFinalize`` (:func:`finalize_petsc`), ``MPI_Finalize``, then ``os._exit`` (module docstring).

	Args:
	    code: Exit code.
	"""
	from mpi4py import MPI

	sys.stdout.flush()
	sys.stderr.flush()
	MPI.COMM_WORLD.Barrier()
	finalize_petsc()
	if not MPI.Is_finalized():
		MPI.Finalize()
	os._exit(code)
