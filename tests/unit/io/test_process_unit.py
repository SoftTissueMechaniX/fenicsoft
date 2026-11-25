r"""Unit tests of :mod:`fenicsoft.io.process`: :func:`exit_now` ends an MPI process without the teardown.

The process must survive the test: ``MPI.COMM_WORLD``, ``MPI.Finalize`` and ``os._exit`` are replaced by recorders.
"""

import os
from typing import List

import pytest

from fenicsoft.io.process import exit_now


class RecordingComm:
	r"""Stand-in for ``MPI.COMM_WORLD`` that records ``Barrier``."""

	def __init__(self) -> None:
		r"""No call yet."""
		self.calls: List[str] = []

	def Barrier(self) -> None:  # noqa: N802 (mpi4py name)
		r"""Record the barrier."""
		self.calls.append("Barrier")


def test_exit_now(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Barrier, ``MPI.Finalize`` then ``os._exit(code)``, in this order."""
	from mpi4py import MPI

	comm = RecordingComm()
	monkeypatch.setattr(MPI, "COMM_WORLD", comm)
	monkeypatch.setattr(MPI, "Finalize", lambda: comm.calls.append("Finalize"))
	monkeypatch.setattr(os, "_exit", lambda code: comm.calls.append(f"_exit({code})"))
	exit_now(3)
	assert comm.calls == ["Barrier", "Finalize", "_exit(3)"]
