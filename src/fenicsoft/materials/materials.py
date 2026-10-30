r"""Base classes of material parameters and constitutive laws, and their sum (composite law)."""

import operator
from abc import ABC
from dataclasses import dataclass
from functools import cached_property, reduce
from typing import Any, Generic, Sequence, TypeVar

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

# =============================================================================
# Constitutive Laws
# =============================================================================


class ConstitutiveLaw(ABC, Generic[T_Params]):
	r"""Base constitutive law: ``ener``, ``pk2``, ``pk1``, ``cauchy`` on a ``dolfin_mech`` kinematics.

	Each stress/energy property raises ``NotImplementedError`` unless overridden. Laws sharing the same kinematics
	are summed with ``+`` into a :class:`CompositeConstitutiveLaw`.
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

	@cached_property
	def ener(self) -> UflExpr:
		r"""Strain energy density :math:`\Psi`."""
		raise NotImplementedError(
			f"'ener' property has not been implemented for the material law: {self.__class__.__name__}."
		)

	@cached_property
	def pk2(self) -> UflExpr:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S}`."""
		raise NotImplementedError(
			f"'pk2' property has not been implemented for the material law: {self.__class__.__name__}."
		)

	@cached_property
	def pk1(self) -> UflExpr:
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P}`."""
		raise NotImplementedError(
			f"'pk1' property has not been implemented for the material law: {self.__class__.__name__}."
		)

	@cached_property
	def cauchy(self) -> UflExpr:
		r"""Cauchy stress :math:`\boldsymbol{\sigma}`."""
		raise NotImplementedError(
			f"'cauchy' property has not been implemented for the material law: {self.__class__.__name__}."
		)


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
			raise ValueError("A CompositeMaterial requires at least two materials to sum.")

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
		forms = [m.ener for m in self.components]
		return reduce(operator.add, forms)

	@cached_property
	def pk2(self) -> UflExpr:
		r""":math:`\mathbf{S} = \sum_i \mathbf{S}_i`."""
		forms = [m.pk2 for m in self.components]
		return reduce(operator.add, forms)

	@cached_property
	def pk1(self) -> UflExpr:
		r""":math:`\mathbf{P} = \sum_i \mathbf{P}_i`."""
		forms = [m.pk1 for m in self.components]
		return reduce(operator.add, forms)

	@cached_property
	def cauchy(self) -> UflExpr:
		r""":math:`\boldsymbol{\sigma} = \sum_i \boldsymbol{\sigma}_i`."""
		forms = [m.cauchy for m in self.components]
		return reduce(operator.add, forms)
