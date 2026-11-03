r"""Base classes of material parameters and constitutive laws, and their sum (composite law)."""

from abc import ABC
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Generic, Sequence, TypeVar, cast

import dolfin
from dolfin_mech.kinematics import Kinematics
from ufl_legacy.core.expr import Expr as UflExpr

# =============================================================================
# Parameter Containers
# =============================================================================


class MaterialParameters(ABC):
	r"""Base type of every material parameter container."""

	pass


@dataclass(slots=True, frozen=True)
class CompositeParameters(MaterialParameters):
	r"""Parameters of a composite law, keyed by component name; built by ``law_a + law_b``.

	Example:
	    ``(law_bot + law_top).parameters.components["bottom_layer"].lame_mu``

	Attributes:
	    components: ``{law.name: law.parameters}``.
	"""

	components: dict[str, MaterialParameters]


T_Params = TypeVar("T_Params", bound=MaterialParameters, covariant=True)


def _sum(terms: Sequence[UflExpr]) -> UflExpr:
	r""":math:`\sum_i t_i` (at least one term).

	Args:
	    terms: UFL expressions of the same shape.

	Returns:
	    Their sum.
	"""
	total = terms[0]
	for term in terms[1:]:
		total = total + term
	return total


# =============================================================================
# Constitutive Laws
# =============================================================================


class ConstitutiveLaw(ABC, Generic[T_Params]):
	r"""Base constitutive law: ``ener``, ``pk2``, ``pk1``, ``cauchy`` on a ``dolfin_mech`` kinematics.

	A law overrides any non-empty subset of ``ener``, ``pk1``, ``pk2``, ``cauchy``; the others are derived from it,
	through :math:`\mathbf{P}`:

	.. math::
		\mathbf{P} = \frac{\partial \Psi}{\partial \mathbf{F}} = \mathbf{F}\mathbf{S}
		= J \boldsymbol{\sigma} \mathbf{F}^{-T}, \qquad
		\mathbf{S} = \mathbf{F}^{-1}\mathbf{P}, \qquad \boldsymbol{\sigma} = \frac{1}{J}\mathbf{P}\mathbf{F}^T

	A derived :math:`\mathbf{P}` comes from the first overridden of ``pk2``, ``cauchy``, ``ener`` (in this order).
	An overridden property is always used as written (hand-derived closed form). ``ener`` cannot be derived from a
	stress: it raises ``NotImplementedError`` unless overridden, and so does every property when none is.
	:math:`\partial\Psi/\partial\mathbf{F}` needs ``kinematics.F`` to be a UFL ``variable`` (as in ``dolfin_mech``).

	Laws sharing the same kinematics are summed with ``+`` into a :class:`CompositeConstitutiveLaw`.
	"""

	def __init__(self, kinematics: Kinematics, parameters: T_Params, name: str | None = None):
		r"""Store kinematics and parameters.

		Args:
		    kinematics: ``dolfin_mech`` kinematics.
		    parameters: Typed parameter container.
		    name: Name in a composite (default ``<ClassName>_<id>``).
		"""
		self._kinematics = kinematics
		self._parameters = parameters
		self.name = name or f"{self.__class__.__name__}_{id(self)}"

	@property
	def kinematics(self) -> Kinematics:
		r"""Kinematics (read-only)."""
		return self._kinematics

	@property
	def parameters(self) -> T_Params:
		r"""Parameter container (read-only)."""
		return self._parameters

	def set_k_step(self, k_step: int) -> None:
		r"""Hook at the start of step ``k_step``; no-op, overridden by step-dependent (active) laws."""
		pass

	def set_dt(self, dt: float) -> None:
		r"""Store the time increment of the integrator as ``current_dt``."""
		self.current_dt = dt

	def update_time(self, t_step: float) -> None:
		r"""Hook to update time-dependent parameters at normalized step time ``t_step``; no-op by default."""
		pass

	def __add__(self, other: Any) -> "CompositeConstitutiveLaw":
		r"""Sum two laws into a flat :class:`CompositeConstitutiveLaw` (no nested composites).

		Raises:
		    ValueError: If the laws do not share the same ``Kinematics`` object.
		"""
		if not isinstance(other, ConstitutiveLaw):
			return NotImplemented

		if self._kinematics is not other._kinematics:
			raise ValueError("Materials must share the same Kinematics object to be summed.")

		my_components = self.components if hasattr(self, "components") else (self,)
		other_components = other.components if hasattr(other, "components") else (other,)

		return CompositeConstitutiveLaw(*(my_components + other_components))

	def _overrides(self, name: str) -> bool:
		r"""True if the law's class redefines ``name`` (``ener``, ``pk1``, ``pk2`` or ``cauchy``)."""
		return getattr(type(self), name) is not getattr(ConstitutiveLaw, name)

	def _not_implemented(self, name: str) -> NotImplementedError:
		r"""Error raised when ``name`` is neither overridden nor derivable."""
		return NotImplementedError(
			f"'{name}' property has not been implemented for the material law: {self.__class__.__name__} "
			"(override at least one of ener, pk1, pk2, cauchy; ener cannot be derived from a stress)."
		)

	@cached_property
	def ener(self) -> UflExpr:
		r"""Strain energy density :math:`\Psi` (not derivable from a stress)."""
		raise self._not_implemented("ener")

	@cached_property
	def pk1(self) -> UflExpr:
		r"""First Piola-Kirchhoff stress, from ``pk2``, else ``cauchy``, else ``ener``.

		.. math::
			\mathbf{P} = \mathbf{F}\mathbf{S} \quad\text{or}\quad J \boldsymbol{\sigma} \mathbf{F}^{-T}
			\quad\text{or}\quad \frac{\partial \Psi}{\partial \mathbf{F}}
		"""
		kin = self._kinematics
		if self._overrides("pk2"):
			return kin.F * self.pk2
		if self._overrides("cauchy"):
			return kin.J * self.cauchy * dolfin.inv(kin.F).T
		if self._overrides("ener"):
			return cast(UflExpr, dolfin.diff(self.ener, kin.F))
		raise self._not_implemented("pk1")

	@cached_property
	def pk2(self) -> UflExpr:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S} = \mathbf{F}^{-1}\mathbf{P}` (``pk1`` given or derived)."""
		if not any(self._overrides(name) for name in ("pk1", "cauchy", "ener")):
			raise self._not_implemented("pk2")
		return dolfin.inv(self._kinematics.F) * self.pk1

	@cached_property
	def cauchy(self) -> UflExpr:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J` (``pk1`` given or derived)."""
		if not any(self._overrides(name) for name in ("pk1", "pk2", "ener")):
			raise self._not_implemented("cauchy")
		pk1 = self.pk1
		return pk1 * self._kinematics.F.T / self._kinematics.J


class CompositeConstitutiveLaw(ConstitutiveLaw[CompositeParameters]):
	r"""Sum of N constitutive laws: energy and stresses are the sums of the components' UFL forms.

	Step and time hooks are propagated to every component, so an active law inside a composite is still updated.

	Args:
	    *components: Constitutive laws to sum (same kinematics object, distinct names).

	Raises:
	    ValueError: If fewer than two components are given, if they do not share the same ``Kinematics`` object
	        (also checked by ``+``, repeated here for a direct construction), or if two components have the same
	        ``name`` (their parameters would overwrite each other in :class:`CompositeParameters`; this includes
	        summing a law with itself).
	"""

	def __init__(self, *components: Any):
		r"""Group the components and their parameters (:class:`CompositeParameters`) under the name ``composite``."""
		if len(components) < 2:
			raise ValueError("A CompositeConstitutiveLaw requires at least two materials to sum.")

		shared_kinematics = components[0]._kinematics
		if any(m._kinematics is not shared_kinematics for m in components):
			raise ValueError("Materials must share the same Kinematics object to be summed.")

		names = [m.name for m in components]
		duplicates = sorted({name for name in names if names.count(name) > 1})
		if duplicates:
			raise ValueError(
				f"Composite components must have distinct names (duplicated: {duplicates}); pass distinct `name=` "
				"to the laws (a law summed with itself also has a duplicated name)."
			)

		dict_params = {m.name: m.parameters for m in components}
		combined_params = CompositeParameters(dict_params)

		super().__init__(shared_kinematics, combined_params, name="composite")

		self.components: Sequence[ConstitutiveLaw[MaterialParameters]] = components

	def set_k_step(self, k_step: int) -> None:
		r"""Propagate ``set_k_step`` to every component."""
		for mat in self.components:
			mat.set_k_step(k_step)

	def set_dt(self, dt: float) -> None:
		r"""Store ``dt`` on the composite and propagate it to every component."""
		super().set_dt(dt)
		for mat in self.components:
			mat.set_dt(dt)

	def update_time(self, t_step: float) -> None:
		r"""Propagate ``update_time`` (normalized step time :math:`t_{step} \in [0, 1]`) to every component."""
		for mat in self.components:
			mat.update_time(t_step)

	@cached_property
	def ener(self) -> UflExpr:
		r""":math:`\Psi = \sum_i \Psi_i`."""
		return _sum([m.ener for m in self.components])

	@cached_property
	def pk2(self) -> UflExpr:
		r""":math:`\mathbf{S} = \sum_i \mathbf{S}_i`."""
		return _sum([m.pk2 for m in self.components])

	@cached_property
	def pk1(self) -> UflExpr:
		r""":math:`\mathbf{P} = \sum_i \mathbf{P}_i`."""
		return _sum([m.pk1 for m in self.components])

	@cached_property
	def cauchy(self) -> UflExpr:
		r""":math:`\boldsymbol{\sigma} = \sum_i \boldsymbol{\sigma}_i`."""
		return _sum([m.cauchy for m in self.components])
