"""Unit tests for the material base classes and composites."""

from functools import cached_property
from typing import Any
from unittest.mock import MagicMock

import pytest

from rosaly_hydrogels.materials import (
	CompositeConstitutiveLaw,
	CompositeParameters,
	ConstitutiveLaw,
	MaterialParameters,
)

# =============================================================================
# Stubs and Test Fixtures
# =============================================================================


class MockKinematics:
	"""A lightweight stub representing dolfin_mech.kinematics.Kinematics."""

	pass


class DummyParameters(MaterialParameters):
	"""A concrete parameter class for testing."""

	pass


class DummyLaw(ConstitutiveLaw[DummyParameters]):
	"""A concrete constitutive law that implements the required properties for testing addition."""

	def __init__(self, kinematics: MockKinematics, parameters: DummyParameters, name: str, val: int = 1):
		"""Initializes the dummy law with a specific integer value to test summation."""
		super().__init__(kinematics, parameters, name)  # type: ignore
		self.val = val

	@cached_property
	def ener(self) -> Any:
		"""Energy."""
		return self.val

	@cached_property
	def pk2(self) -> Any:
		"""pk2."""
		return self.val

	@cached_property
	def pk1(self) -> Any:
		"""pk1."""
		return self.val

	@cached_property
	def cauchy(self) -> Any:
		"""Cauchy."""
		return self.val


class IncompleteLaw(ConstitutiveLaw[DummyParameters]):
	"""A constitutive law that fails to implement the required tensors."""

	pass


@pytest.fixture
def kinematics() -> MockKinematics:
	"""Fixture to provide a shared kinematics object."""
	return MockKinematics()


@pytest.fixture
def params() -> DummyParameters:
	"""Fixture to provide dummy material parameters."""
	return DummyParameters()


# =============================================================================
# Tests: Parameters
# =============================================================================


def test_composite_parameters() -> None:
	"""Tests that CompositeParameters correctly stores a dictionary of components."""
	comp_dict = {
		"layer_1": DummyParameters(),
		"layer_2": DummyParameters(),
	}
	composite = CompositeParameters(components=comp_dict)  # type: ignore

	assert "layer_1" in composite.components
	assert isinstance(composite.components["layer_2"], DummyParameters)


# =============================================================================
# Tests: Constitutive Law Base
# =============================================================================


def test_constitutive_law_initialization(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests the basic initialization and property access of a constitutive law."""
	law = DummyLaw(kinematics, params, name="test_mat")

	assert law.name == "test_mat"
	assert law.kinematics is kinematics
	assert law.parameters is params


def test_constitutive_law_default_name(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that a default name is generated if none is provided."""
	law = DummyLaw(kinematics, params, name="")
	assert law.name != ""
	assert "DummyLaw" in law.name


def test_constitutive_law_not_implemented_errors(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that base properties raise NotImplementedError if not overridden."""
	# type: ignore used here because we are intentionally bypassing the ABC checks for testing
	law = IncompleteLaw(kinematics, params)  # type: ignore

	with pytest.raises(NotImplementedError, match="has not been implemented"):
		_ = law.ener
	with pytest.raises(NotImplementedError, match="has not been implemented"):
		_ = law.pk2
	with pytest.raises(NotImplementedError, match="has not been implemented"):
		_ = law.pk1
	with pytest.raises(NotImplementedError, match="has not been implemented"):
		_ = law.cauchy


def test_constitutive_law_update_time(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that base update_time does nothing and raises no errors."""
	law = DummyLaw(kinematics, params, name="test")
	try:
		law.update_time(0.1)
	except Exception as e:
		pytest.fail(f"update_time raised an unexpected exception: {e}")


# =============================================================================
# Tests: Addition and Composite Logic
# =============================================================================


def test_addition_type_error(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that adding a non-ConstitutiveLaw returns NotImplemented."""
	law1 = DummyLaw(kinematics, params, name="law1")

	# In Python, if __add__ returns NotImplemented, a TypeError is eventually raised
	with pytest.raises(TypeError):
		_ = law1 + "not_a_material"


def test_addition_kinematics_mismatch(params: DummyParameters) -> None:
	"""Tests that adding materials with different kinematics raises a ValueError."""
	kin_1 = MockKinematics()
	kin_2 = MockKinematics()

	law1 = DummyLaw(kin_1, params, name="law1")
	law2 = DummyLaw(kin_2, params, name="law2")

	with pytest.raises(ValueError, match="Materials must share the same Kinematics object"):
		_ = law1 + law2


def test_composite_initialization_error(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that a CompositeConstitutiveLaw requires at least two materials."""
	law1 = DummyLaw(kinematics, params, name="law1")

	with pytest.raises(ValueError, match="requires at least two materials"):
		_ = CompositeConstitutiveLaw(law1)


def test_addition_creates_composite(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that adding two valid laws creates a valid CompositeConstitutiveLaw."""
	law1 = DummyLaw(kinematics, params, name="law1")
	law2 = DummyLaw(kinematics, params, name="law2")

	composite = law1 + law2

	assert isinstance(composite, CompositeConstitutiveLaw)
	assert len(composite.components) == 2
	assert composite.components[0] is law1
	assert composite.components[1] is law2

	# Check that parameters are appropriately grouped
	assert isinstance(composite.parameters, CompositeParameters)
	assert "law1" in composite.parameters.components
	assert "law2" in composite.parameters.components


def test_addition_flattens_composites(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that summing three materials results in a flat composite list, not a nested tree."""
	law1 = DummyLaw(kinematics, params, name="law1")
	law2 = DummyLaw(kinematics, params, name="law2")
	law3 = DummyLaw(kinematics, params, name="law3")

	composite = law1 + law2 + law3

	assert isinstance(composite, CompositeConstitutiveLaw)
	assert len(composite.components) == 3


def test_composite_update_time(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that a composite propagates the update_time call to its children."""
	law1 = DummyLaw(kinematics, params, name="law1")
	law2 = DummyLaw(kinematics, params, name="law2")

	law1.update_time = MagicMock()  # type: ignore
	law2.update_time = MagicMock()  # type: ignore

	composite = law1 + law2
	composite.update_time(0.5)

	law1.update_time.assert_called_once_with(0.5)
	law2.update_time.assert_called_once_with(0.5)


def test_composite_stress_summation(kinematics: MockKinematics, params: DummyParameters) -> None:
	"""Tests that stresses and energies are summed correctly using operator.add."""
	# DummyLaw defaults val=1, now set to 2 and 3
	law1 = DummyLaw(kinematics, params, name="law1", val=2)
	law2 = DummyLaw(kinematics, params, name="law2", val=3)

	composite = law1 + law2

	# 2 + 3 = 5
	assert composite.ener == 5
	assert composite.pk2 == 5
	assert composite.pk1 == 5
	assert composite.cauchy == 5
