"""Unit tests for the periodic-write XDMF throttling helpers.

``PeriodicTimeIntegrator`` itself subclasses ``dolfin_mech.core.TimeIntegrator`` and so needs a
real ``Problem``/``NonlinearSolver`` to construct -- out of scope for a unit test. What is
actually tested here is the pure decimation logic (:func:`should_write_at_call`) and the thin
proxy that applies it (``_PeriodicXDMFFile``), using a trivial fake writer instead of a real
``dolfin_mech.core.xdmffile.XDMFFile``.
"""

import pytest

from fenicsoft.io.periodic_time_integrator import _PeriodicXDMFFile, should_write_at_call


class _FakeXdmfFile:
	"""Minimal stand-in for ``dolfin_mech.core.xdmffile.XDMFFile``: records calls, writes nothing."""

	def __init__(self) -> None:
		"""Start with an empty call log."""
		self.written_times: list = []
		self.closed = False

	def write(self, t: float) -> None:
		"""Record the time this call was made with."""
		self.written_times.append(t)

	def close(self) -> None:
		"""Record that this file was closed."""
		self.closed = True


def test_should_write_at_call_always_keeps_the_first_call() -> None:
	"""Call index 1 is always kept, regardless of period."""
	assert should_write_at_call(call_index=1, period=5) is True
	assert should_write_at_call(call_index=1, period=1) is True


def test_should_write_at_call_period_one_keeps_every_call() -> None:
	"""period=1 reproduces the base class's own behavior exactly: every call is kept."""
	assert [should_write_at_call(call_index=i, period=1) for i in range(1, 8)] == [True] * 7


def test_should_write_at_call_decimates_by_period() -> None:
	"""period=3 keeps calls 1, 4, 7, 10, ... -- one call index out of every three, plus the first."""
	kept = [i for i in range(1, 13) if should_write_at_call(call_index=i, period=3)]
	assert kept == [1, 4, 7, 10]


def test_should_write_at_call_rejects_non_positive_period() -> None:
	"""A period below 1 is meaningless (nothing would ever repeat) and must raise."""
	with pytest.raises(ValueError):
		should_write_at_call(call_index=1, period=0)


def test_periodic_xdmf_file_forwards_first_and_every_period_write() -> None:
	"""_PeriodicXDMFFile keeps the first write and every period-th one after, on a fake file."""
	fake = _FakeXdmfFile()
	proxy = _PeriodicXDMFFile(fake, period=3)

	for t in range(1, 11):  # 10 calls: t=1..10, mimicking 10 converged substeps.
		proxy.write(float(t))

	assert fake.written_times == [1.0, 4.0, 7.0, 10.0]


def test_periodic_xdmf_file_period_one_writes_every_call() -> None:
	"""period=1 forwards every call unchanged -- the no-throttling default."""
	fake = _FakeXdmfFile()
	proxy = _PeriodicXDMFFile(fake, period=1)

	for t in range(1, 4):
		proxy.write(float(t))

	assert fake.written_times == [1.0, 2.0, 3.0]


def test_periodic_xdmf_file_close_delegates_to_wrapped_file() -> None:
	"""close() closes the underlying (real) file, not just the proxy."""
	fake = _FakeXdmfFile()
	proxy = _PeriodicXDMFFile(fake, period=5)

	proxy.close()

	assert fake.closed is True
