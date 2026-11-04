r"""Unit tests for :func:`~fenicsoft.io.qois.read_qois` (``dolfin_mech`` QOI ``.dat`` files)."""

from pathlib import Path

import numpy
import pytest

from fenicsoft.io.qois import read_qois

#: ``.dat`` as written by ``dolfin_mech.core.TimeIntegrator`` (two QOIs, two times).
DAT = """#           t             tip_deflection       lateral_displacement
           0.0                     0.0                     0.0
           0.1             0.008916273553320265   1.4339856037099224e-05
"""


def test_read_qois_columns(tmp_path: Path) -> None:
	r"""Columns by header name, ``t`` first, values as written."""
	path = tmp_path / "run.dat"
	path.write_text(DAT)
	qois = read_qois(path)
	assert list(qois) == ["t", "tip_deflection", "lateral_displacement"]
	numpy.testing.assert_allclose(qois["tip_deflection"], [0.0, 0.008916273553320265], rtol=0.0, atol=0.0)


def test_read_qois_single_row_and_short_rows(tmp_path: Path) -> None:
	r"""One row gives 1-element arrays; header names beyond the written columns are dropped."""
	path = tmp_path / "run.dat"
	path.write_text("# t a b\n0.0 1.0\n")
	qois = read_qois(path)
	assert list(qois) == ["t", "a"]
	assert qois["a"].shape == (1,)


def test_read_qois_header_only_and_missing(tmp_path: Path) -> None:
	r"""Header only (run just started): ``{}``; no file: ``FileNotFoundError``."""
	path = tmp_path / "run.dat"
	path.write_text("# t a\n")
	assert read_qois(path) == {}
	with pytest.raises(FileNotFoundError):
		read_qois(tmp_path / "missing.dat")
