r"""Unit tests of :mod:`fenicsoft.optimisation.worker`: the :class:`Worker` spec (``worker.json`` round trip).

The execution of a worker (:func:`~fenicsoft.optimisation.execution.run_worker`) is tested in
``test_execution_unit.py``.
"""

import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy
import pytest
from optimisation_fake_workers import ArrayWorker, FakeWorker, PlainWorker, SettingsWorker

from fenicsoft.optimisation.worker import Worker


def test_spec_round_trip() -> None:
	r"""``spec``: class, import folder, JSON settings; ``from_spec`` restores paths and tuples."""
	worker = SettingsWorker(Path("/m/mesh"), times=(0.0, 0.5), pair=(Path("p"), 2), reference=Path("r.csv"))
	spec = worker.spec()
	assert spec["class"] == "optimisation_fake_workers:SettingsWorker"
	assert spec["sys_path"] == str(Path(__file__).resolve().parent)
	assert spec["settings"]["mesh"] == "/m/mesh" and spec["settings"]["times"] == [0.0, 0.5]
	rebuilt = SettingsWorker.from_spec(spec["settings"])
	assert rebuilt == worker
	assert isinstance(rebuilt.pair[0], Path) and isinstance(rebuilt.times, tuple)


def test_settings_numpy_scalars_become_numbers() -> None:
	r"""A numpy scalar setting is written as a plain number; a tuple of unexpected length is kept as is."""
	settings = SettingsWorker(Path("m"), pair=(Path("p"), numpy.int64(2))).settings()  # type: ignore[arg-type]
	assert settings["pair"] == ["p", 2] and type(settings["pair"][1]) is int
	assert SettingsWorker.from_spec({"mesh": "m", "pair": ["a", 1, 2]}).pair == ("a", 1, 2)  # type: ignore[comparison-overlap]


@dataclass(frozen=True)
class LocalWorker(Worker):
	r"""Worker defined in this test module (importable: accepted)."""

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, Any]:
		r"""Constant.

		Args:
		    parameters: Parameters.
		    output_dir: Run folder.

		Returns:
		    ``{"y": [0]}``.
		"""
		return {"y": [0.0]}  # pragma: no cover


def test_spec_errors(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Class of ``__main__`` or of a function, non-JSON setting, non-dataclass without overrides: refused."""
	assert LocalWorker().spec()["class"].endswith(":LocalWorker")
	monkeypatch.setattr(LocalWorker, "__module__", "__main__")
	with pytest.raises(ValueError, match="importable module"):
		LocalWorker().spec()

	@dataclass(frozen=True)
	class Nested(Worker):
		def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, Any]:
			return {}  # pragma: no cover

	with pytest.raises(ValueError, match="importable module"):
		Nested().spec()
	with pytest.raises(TypeError, match="not JSON-friendly"):
		ArrayWorker().spec()
	with pytest.raises(TypeError, match="not a dataclass"):
		PlainWorker().spec()
	monkeypatch.delattr(sys.modules[FakeWorker.__module__], "__file__")
	with pytest.raises(ValueError, match="module without a file"):
		FakeWorker().spec()


def test_spec_refuses_settings_changed_by_json() -> None:
	r"""A list setting comes back as a list but a hint asking for a set would differ: refused before any run."""
	worker = dataclasses.replace(SettingsWorker(Path("m")), extra={"k": 1})
	assert worker.spec()["settings"]["extra"] == {"k": 1}  # int survives JSON
	bad = SettingsWorker(Path("m"), times=[0.0, 1.0])  # type: ignore[arg-type]  (list, not the hinted tuple)
	with pytest.raises(ValueError, match="change through JSON"):
		bad.spec()
