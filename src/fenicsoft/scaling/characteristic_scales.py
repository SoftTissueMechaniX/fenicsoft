# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            27-10-2026         #
# ----------------------------------- #

r"""Characteristic scales :math:`(L_0, \mu_0, t_0, \rho_0)` and the SI/dimensionless conversions.

Base scales:

.. math::
	L_0\ [\mathrm{m}], \qquad \mu_0\ [\mathrm{Pa}], \qquad
	t_0 = \frac{L_0^2 \eta}{k_{gel} \kappa_{gel}}\ [\mathrm{s}], \qquad
	\rho_0\ [\mathrm{kg\,m^{-3}}],

with :math:`t_0 = L_0^2/c_v` the gel consolidation time, :math:`c_v = (k_{gel}/\eta)\,\kappa_{gel}`
(:meth:`CharacteristicScales.from_consolidation_scale`). :math:`\kappa_{gel}` is the drained bulk modulus, not
:math:`\mu_0` (shear modulus); a 1D oedometric :math:`c_v` takes the oedometric modulus :math:`M` instead.

``nondimensionalize_X`` divides by the scale :math:`X_0` of X, ``redimensionalize_X`` multiplies by it:

.. math::
	\hat x = x / X_0, \qquad x = X_0\, \hat x,

exact inverses, valid on floats, NumPy arrays and UFL expressions (:data:`Quantity`). With :math:`R_k = \mathcal N_k
\hat R_k`, :math:`\mathcal N_k > 0`, the rescaled problem has the SI solution.
"""

from dataclasses import dataclass
from typing import Any

Quantity = Any
"""Float, NumPy array or UFL expression: each conversion is a product or a quotient by a positive float."""


@dataclass(frozen=True)
class CharacteristicScales:
	r"""Base scales :math:`L_0` (m), :math:`\mu_0` (Pa), :math:`t_0` (s), :math:`\rho_0` (kg/m³), all > 0.

	Attributes:
	    length: :math:`L_0` (sample size or drainage length).
	    stress: :math:`\mu_0` (gel shear modulus).
	    time: :math:`t_0`, see :meth:`from_consolidation_scale`.
	    density: :math:`\rho_0 = \rho_s` (substrate density, haptotaxis scale).
	"""

	length: float
	stress: float
	time: float
	density: float

	def __post_init__(self) -> None:
		r"""Check :math:`L_0, \mu_0, t_0, \rho_0 > 0`.

		Raises:
		    ValueError: If a base scale is not strictly positive.
		"""
		for field_name in ("length", "stress", "time", "density"):
			value = getattr(self, field_name)
			if value <= 0:
				raise ValueError(f"{field_name} must be strictly positive, got {value}.")

	@classmethod
	def from_consolidation_scale(
		cls,
		length: float,
		stress: float,
		density: float,
		permeability: float,
		viscosity: float,
		consolidation_modulus: float,
	) -> "CharacteristicScales":
		r"""Scales with the consolidation time :math:`t_0 = L_0^2 \eta / (k_{gel} \kappa_{gel})`.

		Only ``time`` is derived; :math:`\kappa_{gel}` and :math:`\mu_0` stay separate (see
		:attr:`permeability_over_viscosity`).

		Args:
		    length: :math:`L_0`, in m.
		    stress: :math:`\mu_0`, in Pa.
		    density: :math:`\rho_0`, in kg/m³.
		    permeability: :math:`k_{gel}`, in m² (> 0).
		    viscosity: :math:`\eta`, in Pa.s (> 0).
		    consolidation_modulus: :math:`\kappa_{gel}` of :math:`c_v = (k_{gel}/\eta)\,\kappa_{gel}`, in Pa (> 0):
		        drained bulk modulus, or the oedometric :math:`M` for a 1D Terzaghi column.

		Returns:
		    The base scales.

		Raises:
		    ValueError: If ``permeability``, ``viscosity``, ``consolidation_modulus`` or a base scale is not
		        strictly positive.
		"""
		if permeability <= 0:
			raise ValueError(f"permeability must be strictly positive, got {permeability}.")
		if viscosity <= 0:
			raise ValueError(f"viscosity must be strictly positive, got {viscosity}.")
		if consolidation_modulus <= 0:
			raise ValueError(f"consolidation_modulus must be strictly positive, got {consolidation_modulus}.")
		time = length**2 * viscosity / (permeability * consolidation_modulus)
		return cls(length=length, stress=stress, time=time, density=density)

	@classmethod
	def identity(cls) -> "CharacteristicScales":
		r"""Unit scales :math:`L_0 = \mu_0 = t_0 = \rho_0 = 1`: every conversion is the identity (SI solve).

		Returns:
		    ``CharacteristicScales(1, 1, 1, 1)``.
		"""
		return cls(length=1.0, stress=1.0, time=1.0, density=1.0)

	@property
	def velocity(self) -> float:
		"""Velocity scale :math:`L_0 / t_0`, in m/s."""
		return self.length / self.time

	@property
	def diffusivity(self) -> float:
		"""Diffusivity scale :math:`L_0^2 / t_0`, in m²/s."""
		return self.length**2 / self.time

	@property
	def rate(self) -> float:
		r"""Rate scale :math:`1 / t_0`, in 1/s (rate constants, e.g. :math:`1/\tau`)."""
		return 1.0 / self.time

	@property
	def permeability_over_viscosity(self) -> float:
		r"""Hydraulic conductivity scale :math:`L_0^2 / (\mu_0 t_0)`, in m²/(Pa.s).

		With :math:`t_0` from :meth:`from_consolidation_scale`:

		.. math::
			\frac{L_0^2}{\mu_0 t_0} = \frac{k_{gel}}{\eta}\,\frac{\kappa_{gel}}{\mu_0},
			\qquad
			\hat K_{gel} = \frac{k_{gel}/\eta}{L_0^2/(\mu_0 t_0)} = \frac{\mu_0}{\kappa_{gel}},

		so :math:`\hat K_{gel} = 1` only if ``stress == consolidation_modulus`` (e.g. :math:`\mu_0 = 1700` Pa,
		:math:`\kappa_{gel} = 1417` Pa: :math:`\hat K_{gel} = 1.20`).
		"""
		return self.length**2 / (self.stress * self.time)

	def nondimensionalize_length(self, value: Quantity) -> Quantity:
		r"""Length or displacement :math:`\hat x = x / L_0`.

		Args:
		    value: :math:`x`, in m.

		Returns:
		    :math:`\hat x`.
		"""
		return value / self.length

	def redimensionalize_length(self, value: Quantity) -> Quantity:
		r"""Length or displacement :math:`x = L_0 \hat x`.

		Args:
		    value: :math:`\hat x`.

		Returns:
		    :math:`x`, in m.
		"""
		return value * self.length

	def nondimensionalize_stress(self, value: Quantity) -> Quantity:
		r"""Stress or pressure :math:`\hat\sigma = \sigma / \mu_0`.

		Args:
		    value: :math:`\sigma`, in Pa.

		Returns:
		    :math:`\hat\sigma`.
		"""
		return value / self.stress

	def redimensionalize_stress(self, value: Quantity) -> Quantity:
		r"""Stress or pressure :math:`\sigma = \mu_0 \hat\sigma`.

		Args:
		    value: :math:`\hat\sigma`.

		Returns:
		    :math:`\sigma`, in Pa.
		"""
		return value * self.stress

	def nondimensionalize_time(self, value: Quantity) -> Quantity:
		r"""Time or duration :math:`\hat t = t / t_0`.

		Args:
		    value: :math:`t`, in s.

		Returns:
		    :math:`\hat t`.
		"""
		return value / self.time

	def redimensionalize_time(self, value: Quantity) -> Quantity:
		r"""Time or duration :math:`t = t_0 \hat t`.

		Args:
		    value: :math:`\hat t`.

		Returns:
		    :math:`t`, in s.
		"""
		return value * self.time

	def nondimensionalize_rate(self, value: Quantity) -> Quantity:
		r"""Rate constant :math:`\hat r = r\, t_0`.

		Args:
		    value: :math:`r`, in 1/s.

		Returns:
		    :math:`\hat r`.
		"""
		return value / self.rate

	def redimensionalize_rate(self, value: Quantity) -> Quantity:
		r"""Rate constant :math:`r = \hat r / t_0`.

		Args:
		    value: :math:`\hat r`.

		Returns:
		    :math:`r`, in 1/s.
		"""
		return value * self.rate

	def nondimensionalize_diffusivity(self, value: Quantity) -> Quantity:
		r"""Diffusivity :math:`\hat D = D\, t_0 / L_0^2`.

		Args:
		    value: :math:`D`, in m²/s.

		Returns:
		    :math:`\hat D`.
		"""
		return value / self.diffusivity

	def redimensionalize_diffusivity(self, value: Quantity) -> Quantity:
		r"""Diffusivity :math:`D = \hat D\, L_0^2 / t_0`.

		Args:
		    value: :math:`\hat D`.

		Returns:
		    :math:`D`, in m²/s.
		"""
		return value * self.diffusivity

	def nondimensionalize_permeability_over_viscosity(self, value: Quantity) -> Quantity:
		r"""Hydraulic conductivity :math:`\hat K = (k/\eta)\, \mu_0 t_0 / L_0^2`.

		Args:
		    value: :math:`k/\eta`, in m²/(Pa.s).

		Returns:
		    :math:`\hat K`.
		"""
		return value / self.permeability_over_viscosity

	def redimensionalize_permeability_over_viscosity(self, value: Quantity) -> Quantity:
		r"""Hydraulic conductivity :math:`k/\eta = \hat K\, L_0^2 / (\mu_0 t_0)`.

		Args:
		    value: :math:`\hat K`.

		Returns:
		    :math:`k/\eta`, in m²/(Pa.s).
		"""
		return value * self.permeability_over_viscosity

	def nondimensionalize_density(self, value: Quantity) -> Quantity:
		r"""Mass density :math:`\hat\rho = \rho / \rho_0`.

		Args:
		    value: :math:`\rho`, in kg/m³.

		Returns:
		    :math:`\hat\rho`.
		"""
		return value / self.density

	def redimensionalize_density(self, value: Quantity) -> Quantity:
		r"""Mass density :math:`\rho = \rho_0 \hat\rho`.

		Args:
		    value: :math:`\hat\rho`.

		Returns:
		    :math:`\rho`, in kg/m³.
		"""
		return value * self.density
