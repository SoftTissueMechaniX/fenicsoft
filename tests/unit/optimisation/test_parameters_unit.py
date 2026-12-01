r"""Unit tests of :mod:`fenicsoft.optimisation.parameters`: bounds, unit-box maps (linear and log)."""

import math

import numpy
import pytest

from fenicsoft.optimisation.parameters import (
	BoundedParameter,
	check_unique_names,
	from_unit_vector,
	initial_values,
	to_unit_vector,
)


@pytest.fixture
def parameters() -> list[BoundedParameter]:
	r""":math:`E \in [1, 3]` (initial 2), :math:`\nu \in [0, 0.5]` (initial 0.1)."""
	return [BoundedParameter("young", 2.0, 1.0, 3.0), BoundedParameter("poisson", 0.1, 0.0, 0.5)]


@pytest.mark.parametrize(
	("name", "initial", "lower", "upper"),
	[("", 1.0, 0.0, 2.0), ("p", 1.0, 2.0, 2.0), ("p", 1.0, 3.0, 2.0), ("p", -1.0, 0.0, 2.0), ("p", 3.0, 0.0, 2.0)],
)
def test_invalid_parameter(name: str, initial: float, lower: float, upper: float) -> None:
	r"""Empty name, :math:`a \ge b` or :math:`p_0 \notin [a, b]` raise."""
	with pytest.raises(ValueError):
		BoundedParameter(name, initial, lower, upper)


def test_unit_map_round_trip(parameters: list[BoundedParameter]) -> None:
	r""":math:`\hat p(a) = 0`, :math:`\hat p(b) = 1`, and ``from_unit`` inverts ``to_unit``."""
	young = parameters[0]
	assert young.to_unit(1.0) == 0.0
	assert young.to_unit(3.0) == 1.0
	assert young.from_unit(young.to_unit(2.5)) == pytest.approx(2.5, rel=1e-14)


def test_from_unit_clips(parameters: list[BoundedParameter]) -> None:
	r""":math:`\hat p` outside :math:`[0, 1]` is clipped to the bounds."""
	young = parameters[0]
	assert young.from_unit(-0.5) == 1.0
	assert young.from_unit(1.5) == 3.0


def test_vectors(parameters: list[BoundedParameter]) -> None:
	r"""Vector maps keep the order and the names."""
	unit = to_unit_vector(parameters, {"poisson": 0.25, "young": 1.5})
	numpy.testing.assert_allclose(unit, [0.25, 0.5], rtol=1e-14, atol=1e-14)
	values = from_unit_vector(parameters, unit)
	assert list(values) == ["young", "poisson"]
	assert values == pytest.approx({"young": 1.5, "poisson": 0.25}, rel=1e-14)
	assert initial_values(parameters) == {"young": 2.0, "poisson": 0.1}


def test_from_unit_vector_size(parameters: list[BoundedParameter]) -> None:
	r"""A vector of the wrong size raises."""
	with pytest.raises(ValueError):
		from_unit_vector(parameters, [0.5])


def test_check_unique_names(parameters: list[BoundedParameter]) -> None:
	r"""No parameter or a repeated name raise."""
	check_unique_names(parameters)
	with pytest.raises(ValueError):
		check_unique_names([])
	with pytest.raises(ValueError):
		check_unique_names([parameters[0], parameters[0]])


def test_log_scale_map() -> None:
	r"""Log map: :math:`\hat p = \ln(p/a)/\ln(b/a)`, exact bounds, one third of the box per decade, round trip."""
	k = BoundedParameter("permeability", 1.0e-13, 1.0e-15, 1.0e-12, log_scale=True)
	assert k.from_unit(0.0) == 1.0e-15
	assert k.from_unit(1.0) == 1.0e-12
	assert k.to_unit(1.0e-14) == pytest.approx(1.0 / 3.0, rel=1e-12)
	assert k.to_unit(1.0e-13) == pytest.approx(2.0 / 3.0, rel=1e-12)
	assert k.from_unit(0.5) == pytest.approx(math.sqrt(1.0e-15 * 1.0e-12), rel=1e-12)
	assert k.from_unit(k.to_unit(3.7e-14)) == pytest.approx(3.7e-14, rel=1e-12)
	assert k.from_unit(-1.0) == 1.0e-15
	assert k.from_unit(2.0) == 1.0e-12


def test_log_scale_steps_are_ratios() -> None:
	r"""Equal steps of :math:`\hat p` multiply :math:`p` by the same ratio :math:`(b/a)^{\Delta\hat p}`."""
	k = BoundedParameter("k", 1.0, 1.0, 1.0e4, log_scale=True)
	ratios = [k.from_unit(u + 0.1) / k.from_unit(u) for u in (0.0, 0.3, 0.6)]
	numpy.testing.assert_allclose(ratios, 10.0**0.4, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("lower", [0.0, -1.0])
def test_log_scale_needs_positive_lower_bound(lower: float) -> None:
	r""":math:`a \le 0` with ``log_scale`` raises (no logarithm)."""
	with pytest.raises(ValueError, match="log_scale"):
		BoundedParameter("k", 1.0, lower, 2.0, log_scale=True)


def test_mixed_vectors() -> None:
	r"""Linear and log parameters together: each uses its own map in the vector maps."""
	parameters = [
		BoundedParameter("young", 5.0e3, 1.0e3, 2.0e4),
		BoundedParameter("conductivity", 1.0e-13, 1.0e-15, 1.0e-11, log_scale=True),
	]
	unit = to_unit_vector(parameters, {"young": 1.0e4, "conductivity": 1.0e-13})
	numpy.testing.assert_allclose(unit, [9.0 / 19.0, 0.5], rtol=1e-12, atol=1e-14)
	values = from_unit_vector(parameters, unit)
	assert values == pytest.approx({"young": 1.0e4, "conductivity": 1.0e-13}, rel=1e-12)
