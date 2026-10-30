r"""Unit tests of the stress derivations of :class:`~fenicsoft.materials.ConstitutiveLaw`. Requires ``dolfin``.

One compressible neo-Hookean material, given through a single property each time:

.. math::
	\Psi = \frac{\mu}{2}(I_C - 3) - \mu \ln J, \qquad
	\mathbf{P} = \mu(\mathbf{F} - \mathbf{F}^{-T}), \qquad
	\mathbf{S} = \mu(\mathbf{I} - \mathbf{C}^{-1}), \qquad
	\boldsymbol{\sigma} = \frac{\mu}{J}(\mathbf{B} - \mathbf{I})

The three other properties, derived by the base class, must match these closed forms on a homogeneous
deformation (exact in CG1).
"""

from functools import cached_property
from typing import Any, Callable

import dolfin
import numpy as np
import pytest

from fenicsoft.materials import ConstitutiveLaw, MaterialParameters

MU = 3.0
GRAD_DEF = [[1.2, 0.1, 0.0], [0.05, 0.9, 0.2], [0.0, -0.1, 1.1]]


class _NoParameters(MaterialParameters):
	r"""Empty parameters (:math:`\mu` is the module constant ``MU``)."""


class _EnerOnly(ConstitutiveLaw[_NoParameters]):
	r""":math:`\Psi` only."""

	@cached_property
	def ener(self) -> Any:
		r""":math:`\Psi = \frac{\mu}{2}(I_C - 3) - \mu \ln J`."""
		kin = self._kinematics
		return MU / 2.0 * (kin.IC - 3.0) - MU * dolfin.ln(kin.J)


class _Pk1Only(ConstitutiveLaw[_NoParameters]):
	r""":math:`\mathbf{P}` only."""

	@cached_property
	def pk1(self) -> Any:
		r""":math:`\mathbf{P} = \mu(\mathbf{F} - \mathbf{F}^{-T})`."""
		kin = self._kinematics
		return MU * (kin.F - dolfin.inv(kin.F).T)


class _Pk2Only(ConstitutiveLaw[_NoParameters]):
	r""":math:`\mathbf{S}` only."""

	@cached_property
	def pk2(self) -> Any:
		r""":math:`\mathbf{S} = \mu(\mathbf{I} - \mathbf{C}^{-1})`."""
		kin = self._kinematics
		return MU * (kin.I - kin.C_inv)


class _CauchyOnly(ConstitutiveLaw[_NoParameters]):
	r""":math:`\boldsymbol{\sigma}` only."""

	@cached_property
	def cauchy(self) -> Any:
		r""":math:`\boldsymbol{\sigma} = \frac{\mu}{J}(\mathbf{F}\mathbf{F}^T - \mathbf{I})`."""
		kin = self._kinematics
		return MU / kin.J * (kin.F * kin.F.T - kin.I)


class _Pk2AndHandPk1(_Pk2Only):
	r""":math:`\mathbf{S}` and a deliberately different hand-written :math:`\mathbf{P}`: the override must win."""

	@cached_property
	def pk1(self) -> Any:
		r""":math:`2\mathbf{F}\mathbf{S}` (not consistent with ``pk2``, on purpose)."""
		return 2.0 * self._kinematics.F * self.pk2


def _closed_forms() -> dict[str, np.ndarray]:
	r"""``numpy`` values of :math:`\mathbf{P}`, :math:`\mathbf{S}`, :math:`\boldsymbol{\sigma}` for ``GRAD_DEF``."""
	f = np.asarray(GRAD_DEF)
	jac = np.linalg.det(f)
	f_inv = np.linalg.inv(f)
	return {
		"pk1": MU * (f - f_inv.T),
		"pk2": MU * (np.eye(3) - np.linalg.inv(f.T @ f)),
		"cauchy": MU / jac * (f @ f.T - np.eye(3)),
	}


@pytest.mark.parametrize(
	("law_class", "derived"),
	[
		(_EnerOnly, ("pk1", "pk2", "cauchy")),
		(_Pk1Only, ("pk2", "cauchy")),
		(_Pk2Only, ("pk1", "cauchy")),
		(_CauchyOnly, ("pk1", "pk2")),
	],
)
def test_missing_stresses_are_derived_from_the_given_property(
	law_class: type, derived: tuple[str, ...], deform: Callable, tensor_mean: Callable
) -> None:
	r"""Each derived stress equals its closed form."""
	kin, mesh = deform(GRAD_DEF)
	law = law_class(kin, _NoParameters())
	expected = _closed_forms()
	for name in derived:
		np.testing.assert_allclose(tensor_mean(getattr(law, name), mesh), expected[name], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("law_class", [_Pk1Only, _Pk2Only, _CauchyOnly])
def test_ener_is_not_derived_from_a_stress(law_class: type, deform: Callable) -> None:
	r"""``ener`` raises ``NotImplementedError`` when only a stress is given."""
	kin, _ = deform(GRAD_DEF)
	with pytest.raises(NotImplementedError, match="ener cannot be derived"):
		_ = law_class(kin, _NoParameters()).ener


def test_overridden_property_is_used_as_written(deform: Callable, tensor_mean: Callable) -> None:
	r"""A hand-written ``pk1`` is kept even when ``pk2`` is given; ``cauchy`` follows the hand-written ``pk1``."""
	kin, mesh = deform(GRAD_DEF)
	law = _Pk2AndHandPk1(kin, _NoParameters())
	expected = _closed_forms()
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), 2.0 * expected["pk1"], rtol=1e-10, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), 2.0 * expected["cauchy"], rtol=1e-10, atol=1e-12)
