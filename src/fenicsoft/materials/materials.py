"""Abstract base classes for material parameter containers and constitutive laws."""

import operator
from abc import ABC
from dataclasses import dataclass
from functools import cached_property, reduce
from typing import Any, Generic, Sequence, TypeVar

import dolfin
from dolfin_mech.kinematics import Kinematics

# =============================================================================
# Parameter Containers
# =============================================================================


class MaterialParameters(ABC):
	"""Abstract base class for all material parameter containers.

	This class serves as a structural type for material parameters, ensuring
	consistency across different material models (e.g., HGO, Neo-Hookean).
	"""

	pass


@dataclass(slots=True, frozen=True)
class CompositeParameters(MaterialParameters):
	"""Container that groups the parameters of multiple summed materials.

	This is automatically generated when summing constitutive laws.

	Example:
		Combining multiple materials into a composite structure using the overloaded
		addition operator:

		.. code-block:: python

	                from fenicsoft.materials import Kirchhoff

	                # Define individual layers
	                mat_bot = Kirchhoff(kinematics=problem.kinematics, parameters=params_bot, name="bottom_layer")

	                mat_top = Kirchhoff(kinematics=problem.kinematics, parameters=params_top, name="top_layer")

	                # Create a composite material (stresses are summed automatically)
	                cornea_material = mat_bot + mat_top

	                # Verification of stress summation logic
	                assert cornea_material.pk1 == mat_bot.pk1 + mat_top.pk1

	                # Accessing nested parameters via the named components dictionary
	                mu_bot = cornea_material.parameters.components["bottom_layer"].lame_mu
	                lambda_top = cornea_material.parameters.components["top_layer"].lame_lambda

	                print(f"Bottom mu: {mu_bot}, Top lambda: {lambda_top}")

	"""

	components: dict[str, MaterialParameters]


T_Params = TypeVar("T_Params", bound=MaterialParameters, covariant=True)

# =============================================================================
# Constitutive Laws
# =============================================================================


class ConstitutiveLaw(ABC, Generic[T_Params]):
	"""Abstract base class for all material constitutive law containers.

	This class enforces a strict physics contract: all subclasses MUST
	implement strain energy, PK1, PK2, and Cauchy stress tensors.
	"""

	def __init__(self, kinematics: Kinematics, parameters: T_Params, name: str | None = None):
		"""Initializes the material with its kinematics and specific typed parameters."""
		self._kinematics = kinematics
		self._parameters = parameters
		self.name = name or f"{self.__class__.__name__}_{id(self)}"

	@property
	def kinematics(self) -> Kinematics:
		"""Read-only access to the underlying kinematics object."""
		return self._kinematics

	@property
	def parameters(self) -> T_Params:
		"""Read-only access to the material parameters container."""
		return self._parameters

	def set_k_step(self, k_step: int) -> None:
		"""Hook called when a new simulation phase/step starts.

		By default, does nothing. To be overridden by materials that
		depend on step-specific configurations (e.g., active materials).
		"""
		pass

	def set_dt(self, dt: float) -> None:
		"""Store the dynamic time increment provided by the integrator."""
		self.current_dt = dt

	def update_time(self, t_step: float) -> None:
		"""Update time-dependent parameters (to be overridden by active materials).

		By default, does nothing. This allows calling update_time on any material
		without checking its type.
		"""
		pass

	def __add__(self, other: Any) -> "CompositeConstitutiveLaw":
		"""Allows summing material laws together using the '+' operator.

		Ensure they are acting on the same kinematic field and flatten components to avoid deeply nested trees
		when summing N materials.

		Example:
		    total_material = matrix_law + fiber_law_1 + fiber_law_2
		"""
		if not isinstance(other, ConstitutiveLaw):
			return NotImplemented

		if self._kinematics is not other._kinematics:
			raise ValueError("Materials must share the same Kinematics object to be summed.")

		my_components = self.components if hasattr(self, "components") else (self,)
		other_components = other.components if hasattr(other, "components") else (other,)

		return CompositeConstitutiveLaw(*(my_components + other_components))

	@cached_property
	def ener(self) -> dolfin.Form:
		"""Strain energy density functional (Psi)."""
		raise NotImplementedError(
			f"'ener' property has not been implemented for the material law: {self.__class__.__name__}."
		)

	@cached_property
	def pk2(self) -> dolfin.Form:
		"""Second Piola-Kirchhoff stress tensor (S)."""
		raise NotImplementedError(
			f"'pk2' property has not been implemented for the material law: {self.__class__.__name__}."
		)

	@cached_property
	def pk1(self) -> dolfin.Form:
		"""First Piola-Kirchhoff stress tensor (P)."""
		raise NotImplementedError(
			f"'pk1' property has not been implemented for the material law: {self.__class__.__name__}."
		)

	@cached_property
	def cauchy(self) -> dolfin.Form:
		"""Cauchy stress tensor (sigma)."""
		raise NotImplementedError(
			f"'cauchy' property has not been implemented for the material law: {self.__class__.__name__}."
		)


class CompositeConstitutiveLaw(ConstitutiveLaw[CompositeParameters]):
	"""Dynamically generated material representing the sum of N constitutive laws.

	Its stresses and energy are the direct sum of its components' UFL graphs.

	Args:
		*components (Any): A variable number of MaterialConstitutiveLaw instances
			that will be summed together.

	Raises:
		ValueError: If fewer than two material components are provided, as a
			composite naturally requires at least two materials to sum.
	"""

	def __init__(self, *components: Any):
		"""Initializes the composite material by combining multiple constitutive laws.

		Args:
			*components (Any): A variable number of MaterialConstitutiveLaw instances
				that will be summed together.

		Raises:
			ValueError: If fewer than two material components are provided, as a
				composite naturally requires at least two materials to sum.
		"""
		if len(components) < 2:
			raise ValueError("A CompositeMaterial requires at least two materials to sum.")

		shared_kinematics = components[0]._kinematics
		dict_params = {m.name: m.parameters for m in components}
		combined_params = CompositeParameters(dict_params)

		super().__init__(shared_kinematics, combined_params, name="composite")

		self.components: Sequence[ConstitutiveLaw[MaterialParameters]] = components

	def set_k_step(self, k_step: int) -> None:
		"""Propagate the step update to every material in the composite."""
		for mat in self.components:
			mat.set_k_step(k_step)

	def set_dt(self, dt: float) -> None:
		"""Propagate the dt update to every material in the composite."""
		for mat in self.components:
			if hasattr(mat, "set_dt"):
				mat.set_dt(dt)

	def update_time(self, t_step: float) -> None:
		"""Propagate the time update to every material in the composite.

		This is the magic link: it ensures that if an ActiveStressMaterial is
		hidden inside the composite, it will still receive its update signal.
		"""
		for mat in self.components:
			mat.update_time(t_step)

	@cached_property
	def ener(self) -> dolfin.Form:
		"""Strain energy density functional (Psi) for the composite material.

		Returns:
			dolfin.Form: The sum of the strain energy density UFL forms from all components.
		"""
		forms = [m.ener for m in self.components]
		return reduce(operator.add, forms)

	@cached_property
	def pk2(self) -> dolfin.Form:
		"""Second Piola-Kirchhoff stress tensor (S) for the composite material.

		Returns:
			dolfin.Form: The sum of the Second Piola-Kirchhoff UFL forms from all components.
		"""
		forms = [m.pk2 for m in self.components]
		return reduce(operator.add, forms)

	@cached_property
	def pk1(self) -> dolfin.Form:
		"""First Piola-Kirchhoff stress tensor (P) for the composite material.

		Returns:
			dolfin.Form: The sum of the First Piola-Kirchhoff UFL forms from all components.
		"""
		forms = [m.pk1 for m in self.components]
		return reduce(operator.add, forms)

	@cached_property
	def cauchy(self) -> dolfin.Form:
		"""Cauchy stress tensor (sigma) for the composite material.

		Returns:
			dolfin.Form: The sum of the Cauchy stress UFL forms from all components.
		"""
		forms = [m.cauchy for m in self.components]
		return reduce(operator.add, forms)
