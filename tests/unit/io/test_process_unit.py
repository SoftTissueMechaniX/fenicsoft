r"""Unit tests of :mod:`fenicsoft.io.process`: :func:`exit_now` ends an MPI process without the teardown.

The process must survive the tests: ``MPI.COMM_WORLD``, ``MPI.Is_finalized``, ``MPI.Finalize``, ``os._exit`` and
``petsc4py.PETSc`` are replaced by recorders (:class:`Recorder`).
"""

import os
import sys
from types import SimpleNamespace
from typing import List

import pytest

from fenicsoft.io.process import exit_now, finalize_petsc


class Recorder:
	r"""Stand-in for ``MPI.COMM_WORLD`` and ``petsc4py.PETSc``: records ``Barrier`` and ``_finalize`` in order."""

	def __init__(self) -> None:
		r"""No call yet."""
		self.calls: List[str] = []

	def Barrier(self) -> None:  # noqa: N802 (mpi4py name)
		r"""Record the barrier."""
		self.calls.append("Barrier")

	def _finalize(self) -> None:
		r"""Record ``PetscFinalize``."""
		self.calls.append("PetscFinalize")


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
	r"""MPI and ``os._exit`` recorded, PETSc not loaded (no ``petsc4py.PETSc`` nor ``dolfin`` module).

	Returns:
	    The recorder.
	"""
	from mpi4py import MPI

	calls = Recorder()
	monkeypatch.setattr(MPI, "COMM_WORLD", calls)
	monkeypatch.setattr(MPI, "Is_finalized", lambda: False)
	monkeypatch.setattr(MPI, "Finalize", lambda: calls.calls.append("Finalize"))
	monkeypatch.setattr(os, "_exit", lambda code: calls.calls.append(f"_exit({code})"))
	for name in ("petsc4py.PETSc", "dolfin"):
		monkeypatch.delitem(sys.modules, name, raising=False)
	return calls


def test_exit_now_without_petsc(recorder: Recorder) -> None:
	r"""No PETSc loaded: Barrier, ``MPI.Finalize`` then ``os._exit(code)``."""
	exit_now(3)
	assert recorder.calls == ["Barrier", "Finalize", "_exit(3)"]


def test_exit_now_finalizes_petsc_before_mpi(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""PETSc loaded: ``PetscFinalize`` between the barrier and ``MPI.Finalize`` (no leaked MPI datatypes)."""
	monkeypatch.setitem(sys.modules, "petsc4py.PETSc", recorder)
	monkeypatch.setitem(sys.modules, "petsc4py", SimpleNamespace(PETSc=recorder))
	exit_now(0)
	assert recorder.calls == ["Barrier", "PetscFinalize", "Finalize", "_exit(0)"]


def test_exit_now_mpi_already_finalized(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""MPI already finalised: no second ``MPI.Finalize``."""
	from mpi4py import MPI

	monkeypatch.setattr(MPI, "Is_finalized", lambda: True)
	exit_now(1)
	assert recorder.calls == ["Barrier", "_exit(1)"]


def test_finalize_petsc_dolfin_without_petsc4py(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""``dolfin`` loaded but ``petsc4py`` not importable: nothing to finalise, no error."""
	monkeypatch.setitem(sys.modules, "dolfin", SimpleNamespace())
	monkeypatch.setitem(sys.modules, "petsc4py", None)  # import fails
	finalize_petsc()
	assert recorder.calls == []
