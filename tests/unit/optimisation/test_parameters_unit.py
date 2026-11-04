r"""Unit tests of :mod:`fenicsoft.optimisation.parameters`: bounds, unit-box map :math:`\hat p = (p - a)/(b - a)`."""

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
