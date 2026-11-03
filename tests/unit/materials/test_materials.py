r"""Unit tests for the material base classes (:class:`ConstitutiveLaw`, composites, parameters)."""

from functools import cached_property
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from fenicsoft.materials import (
	CompositeConstitutiveLaw,
	CompositeParameters,
	ConstitutiveLaw,
	MaterialParameters,
)

# =============================================================================
# Stubs and Test Fixtures
# =============================================================================


class MockKinematics:
	r"""Stub kinematics."""

	pass


class DummyParameters(MaterialParameters):
	r"""Concrete MaterialParameters."""

	pass


class DummyLaw(ConstitutiveLaw[DummyParameters]):
	r"""Concrete law whose ener, pk2, pk1, cauchy all equal ``val``."""

	def __init__(self, kinematics: MockKinematics, parameters: DummyParameters, name: str, val: int = 1):
		r"""Store ``val``."""
		super().__init__(kinematics, parameters, name)  # type: ignore
		self.val = val

	@cached_property
	def ener(self) -> Any:
		r"""``val``."""
		return self.val

	@cached_property
	def pk2(self) -> Any:
		r"""``val``."""
		return self.val

	@cached_property
	def pk1(self) -> Any:
		r"""``val``."""
		return self.val

	@cached_property
	def cauchy(self) -> Any:
		r"""``val``."""
		return self.val


class IncompleteLaw(ConstitutiveLaw[DummyParameters]):
	r"""Law overriding none of the tensors."""

	pass


@pytest.fixture
def kinematics() -> MockKinematics:
	r"""Shared stub kinematics."""
	return MockKinematics()


@pytest.fixture
def params() -> DummyParameters:
	r"""DummyParameters instance."""
	return DummyParameters()


# =============================================================================
# Tests: Parameters
# =============================================================================


def test_composite_parameters() -> None:
	r"""CompositeParameters stores its components by name."""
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
	r"""A law stores name, kinematics and parameters."""
	law = DummyLaw(kinematics, params, name="test_mat")

	assert law.name == "test_mat"
	assert law.kinematics is kinematics
	assert law.parameters is params


def test_constitutive_law_default_name(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""An empty name is replaced by one containing the class name."""
	law = DummyLaw(kinematics, params, name="")
	assert law.name != ""
	assert "DummyLaw" in law.name


def test_constitutive_law_not_implemented_errors(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""Unoverridden ener, pk2, pk1, cauchy raise NotImplementedError."""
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


class _Matrix:
	r"""UFL stand-in for a 2-tensor: ``*`` is the matrix product, ``/`` divides by a scalar, ``.T`` transposes."""

	def __init__(self, values: Any) -> None:
		r"""Store the entries as a ``numpy`` array."""
		self.values = np.asarray(values, dtype=float)

	def __mul__(self, other: "_Matrix") -> "_Matrix":
		r""":math:`\mathbf A \mathbf B`."""
		return _Matrix(self.values @ other.values)

	def __truediv__(self, scalar: float) -> "_Matrix":
		r""":math:`\mathbf A / s`."""
		return _Matrix(self.values / scalar)

	@property
	def T(self) -> "_Matrix":  # noqa: N802 (UFL name)
		r""":math:`\mathbf A^T`."""
		return _Matrix(self.values.T)


class Pk2OnlyLaw(ConstitutiveLaw[DummyParameters]):
	r"""Law defining ``pk2`` only: ``pk1`` and ``cauchy`` come from the base class."""

	@cached_property
	def pk2(self) -> Any:
		r""":math:`\mathbf{S}` stored in the parameters."""
		return self._parameters.pk2  # type: ignore[attr-defined]


def test_constitutive_law_default_pk1_and_cauchy() -> None:
	r"""Defaults :math:`\mathbf P = \mathbf F \mathbf S` and :math:`\boldsymbol\sigma = \mathbf P \mathbf F^T / J`.

	:class:`_Matrix` stands in for UFL: ``*`` is the matrix product and ``.T`` the transpose.
	"""
	f = np.array([[1.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
	s = np.array([[1.0, 2.0, 0.0], [2.0, 4.0, 1.0], [0.0, 1.0, 5.0]])
	kin = SimpleNamespace(F=_Matrix(f), J=float(np.linalg.det(f)))
	law = Pk2OnlyLaw(kin, SimpleNamespace(pk2=_Matrix(s)), name="pk2_only")  # type: ignore[arg-type]

	np.testing.assert_allclose(law.pk1.values, f @ s, rtol=1e-14, atol=1e-14)
	np.testing.assert_allclose(law.cauchy.values, f @ s @ f.T / 6.0, rtol=1e-14, atol=1e-14)


def test_constitutive_law_update_time(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""The base update_time is a no-op."""
	law = DummyLaw(kinematics, params, name="test")
	try:
		law.update_time(0.1)
	except Exception as e:
		pytest.fail(f"update_time raised an unexpected exception: {e}")


# =============================================================================
# Tests: Addition and Composite Logic
# =============================================================================


def test_addition_type_error(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""Law + non-law raises TypeError."""
	law1 = DummyLaw(kinematics, params, name="law1")

	# In Python, if __add__ returns NotImplemented, a TypeError is eventually raised
	with pytest.raises(TypeError):
		_ = law1 + "not_a_material"


def test_addition_kinematics_mismatch(params: DummyParameters) -> None:
	r"""Adding laws with different kinematics raises ValueError."""
	kin_1 = MockKinematics()
	kin_2 = MockKinematics()

	law1 = DummyLaw(kin_1, params, name="law1")
	law2 = DummyLaw(kin_2, params, name="law2")

	with pytest.raises(ValueError, match="Materials must share the same Kinematics object"):
		_ = law1 + law2


def test_composite_initialization_error(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""A composite of one law raises ValueError."""
	law1 = DummyLaw(kinematics, params, name="law1")

	with pytest.raises(ValueError, match="requires at least two materials"):
		_ = CompositeConstitutiveLaw(law1)


def test_composite_rejects_duplicated_names(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""Two components with the same name (or a law summed with itself) raise ValueError."""
	law1 = DummyLaw(kinematics, params, name="same")
	law2 = DummyLaw(kinematics, params, name="same")
	law3 = DummyLaw(kinematics, params, name="other")

	with pytest.raises(ValueError, match="distinct names"):
		_ = law1 + law2
	with pytest.raises(ValueError, match="distinct names"):
		_ = law3 + law3
	with pytest.raises(ValueError, match="distinct names"):
		_ = CompositeConstitutiveLaw(law1, law3, law2)


def test_composite_direct_construction_kinematics_mismatch(params: DummyParameters) -> None:
	r"""A composite built directly (not by ``+``) from laws with different kinematics raises ValueError."""
	law1 = DummyLaw(MockKinematics(), params, name="law1")
	law2 = DummyLaw(MockKinematics(), params, name="law2")

	with pytest.raises(ValueError, match="Materials must share the same Kinematics object"):
		_ = CompositeConstitutiveLaw(law1, law2)


def test_addition_creates_composite(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""law1 + law2 is a composite of both, with parameters grouped by name."""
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
	r"""law1 + law2 + law3 is a flat composite of 3 laws."""
	law1 = DummyLaw(kinematics, params, name="law1")
	law2 = DummyLaw(kinematics, params, name="law2")
	law3 = DummyLaw(kinematics, params, name="law3")

	composite = law1 + law2 + law3

	assert isinstance(composite, CompositeConstitutiveLaw)
	assert len(composite.components) == 3


def test_composite_update_time(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""Composite update_time is forwarded to every component."""
	law1 = DummyLaw(kinematics, params, name="law1")
	law2 = DummyLaw(kinematics, params, name="law2")

	law1.update_time = MagicMock()  # type: ignore
	law2.update_time = MagicMock()  # type: ignore

	composite = law1 + law2
	composite.update_time(0.5)

	law1.update_time.assert_called_once_with(0.5)
	law2.update_time.assert_called_once_with(0.5)


def test_composite_stress_summation(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""Composite ener, pk2, pk1, cauchy are the component sums (2 + 3 = 5)."""
	# DummyLaw defaults val=1, now set to 2 and 3
	law1 = DummyLaw(kinematics, params, name="law1", val=2)
	law2 = DummyLaw(kinematics, params, name="law2", val=3)

	composite = law1 + law2

	# 2 + 3 = 5
	assert composite.ener == 5
	assert composite.pk2 == 5
	assert composite.pk1 == 5
	assert composite.cauchy == 5


def test_constitutive_law_set_k_step(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""The base set_k_step is a no-op."""
	law = DummyLaw(kinematics, params, name="test")
	try:
		law.set_k_step(5)
	except Exception as e:
		pytest.fail(f"set_k_step raised an unexpected exception: {e}")


def test_constitutive_law_set_dt(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""set_dt stores ``current_dt``."""
	law = DummyLaw(kinematics, params, name="test")
	law.set_dt(0.01)

	assert hasattr(law, "current_dt")
	assert law.current_dt == 0.01


def test_composite_set_k_step(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""Composite set_k_step is forwarded to every component."""
	law1 = DummyLaw(kinematics, params, name="law1")
	law2 = DummyLaw(kinematics, params, name="law2")

	law1.set_k_step = MagicMock()  # type: ignore
	law2.set_k_step = MagicMock()  # type: ignore

	composite = law1 + law2
	composite.set_k_step(10)

	law1.set_k_step.assert_called_once_with(10)
	law2.set_k_step.assert_called_once_with(10)


def test_composite_set_dt_propagation(kinematics: MockKinematics, params: DummyParameters) -> None:
	r"""Composite set_dt stores ``current_dt`` and is forwarded to every component."""
	law1 = DummyLaw(kinematics, params, name="law1")
	law2 = DummyLaw(kinematics, params, name="law2")
	law1.set_dt = MagicMock()  # type: ignore

	composite = law1 + law2
	composite.set_dt(0.05)

	law1.set_dt.assert_called_once_with(0.05)
	assert law2.current_dt == 0.05
	assert composite.current_dt == 0.05
