r"""Saint Venant-Kirchhoff law (re-implementation of the ``dolfin_mech`` one).

Unlike ``dolfin_mech``, the Lamé parameters may be fields (``Function``), not only constants.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Union

import dolfin
from dolfin_mech.kinematics import Kinematics

from ...materials import ConstitutiveLaw, MaterialParameters
from ...parameters_conversions import (
	lame_lambda_from_young_poisson,
	lame_mu_from_young_poisson,
	poisson_from_lame,
	young_from_lame,
)


def _as_coefficient(
	value: Union[float, dolfin.Constant, dolfin.Function, dolfin.MultiMeshFunction],
) -> Union[dolfin.Constant, dolfin.Function, dolfin.MultiMeshFunction]:
	r"""Wrap a float in a ``dolfin.Constant``; return ``dolfin`` coefficients unchanged."""
	if isinstance(value, (dolfin.Constant, dolfin.Function, dolfin.MultiMeshFunction)):
		return value
	return dolfin.Constant(value)


@dataclass(slots=True, frozen=True)
class Parameters(MaterialParameters):
	r"""Lamé parameters of the Kirchhoff energy (or use :meth:`from_young_poisson`).

	Attributes:
	    lame_lambda: First Lamé parameter :math:`\lambda` (floats become ``dolfin.Constant``).
	    lame_mu: Shear modulus :math:`\mu` (floats become ``dolfin.Constant``).
	    young: Read-only, :math:`E` computed from :math:`\lambda, \mu`.
	    poisson: Read-only, :math:`\nu` computed from :math:`\lambda, \mu`.
	"""

	lame_lambda: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	lame_mu: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction

	def __post_init__(self) -> None:
		r"""Convert float Lamé parameters to ``dolfin.Constant`` (UFL-compatible)."""
		object.__setattr__(self, "lame_lambda", _as_coefficient(self.lame_lambda))
		object.__setattr__(self, "lame_mu", _as_coefficient(self.lame_mu))

	@property
	def young(self) -> float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction:
		r"""Young's modulus :math:`E = \frac{\mu(3\lambda + 2\mu)}{\lambda + \mu}`."""
		return young_from_lame(self.lame_lambda, self.lame_mu)

	@property
	def poisson(self) -> float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction:
		r"""Poisson's ratio :math:`\nu = \frac{\lambda}{2(\lambda + \mu)}`."""
		return poisson_from_lame(self.lame_lambda, self.lame_mu)

	@classmethod
	def from_young_poisson(
		cls,
		young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "Parameters":
		r"""Build from Young's modulus and Poisson's ratio."""
		mu = lame_mu_from_young_poisson(young, poisson)
		lmbda = lame_lambda_from_young_poisson(young, poisson)
		return cls(lame_lambda=lmbda, lame_mu=mu)


class Constitutive(ConstitutiveLaw[Parameters]):
	r"""Saint Venant-Kirchhoff: linear elasticity written on the Green-Lagrange strain :math:`\mathbf{E}`.

	.. math::
		\Psi = \frac{\lambda}{2} \operatorname{tr}(\mathbf{E})^2 + \mu \operatorname{tr}(\mathbf{E}^2), \qquad
		\mathbf{S} = \lambda \operatorname{tr}(\mathbf{E})\, \mathbf{I} + 2\mu \mathbf{E}

	Args:
	    kinematics: ``dolfin_mech`` kinematics.
	    parameters: Lamé parameters.
	    name: Name of the law inside a composite.
	"""

	def __init__(self, kinematics: Kinematics, parameters: Parameters, name: str | None = None):
		r"""Build the law on ``kinematics`` with ``parameters``."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form:
		r"""Strain energy density :math:`\Psi`."""
		lmbda = self._parameters.lame_lambda
		mu = self._parameters.lame_mu
		gl_strain = self._kinematics.E

		return (lmbda / 2) * dolfin.tr(gl_strain) ** 2 + mu * dolfin.inner(gl_strain, gl_strain)

	@cached_property
	def pk2(self) -> dolfin.Form:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S}`."""
		lmbda = self._parameters.lame_lambda
		mu = self._parameters.lame_mu
		gl_strain = self._kinematics.E
		identity = self._kinematics.I

		return lmbda * dolfin.tr(gl_strain) * identity + 2 * mu * gl_strain

	@cached_property
	def pk1(self) -> dolfin.Form:
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P} = \mathbf{F}\mathbf{S}`."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J`."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
