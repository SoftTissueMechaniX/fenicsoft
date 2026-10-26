r"""Isotropic active cell stress with a time-dependent contractile power :math:`p_{cell}(t)`."""

from dataclasses import dataclass
from functools import cached_property
from typing import Callable, Sequence, Union

import dolfin
import dolfin_mech as dmech
from dolfin_mech.kinematics import Kinematics

from .....integration import Step
from ....materials import ConstitutiveLaw, MaterialParameters


def _as_coefficient(value: Union[float, dolfin.Constant, dolfin.Function]) -> Union[dolfin.Constant, dolfin.Function]:
	r"""Wrap a float in a ``dolfin.Constant``; return ``dolfin.Function`` unchanged."""
	if isinstance(value, (dolfin.Constant, dolfin.Function)):
		return value
	return dolfin.Constant(value)


@dataclass(frozen=True)
class ActivePowerConfig:
	r"""Contractile power :math:`p_{cell}` over one simulation step: constant, linear ramp or :math:`f(t)`.

	Use :meth:`constant`, :meth:`ramp` or :meth:`function`. ``func`` takes the global time.

	Raises:
	    ValueError: If the fields mix several modes or define a ramp with one end only.
	"""

	k_step: int
	val: float | None = None
	val_ini: float | None = None
	val_fin: float | None = None
	func: Callable[[float], float] | None = None

	def __post_init__(self) -> None:
		r"""Check that exactly one mode is defined: ``val``, ``func`` or ramp (``val_ini`` and ``val_fin``)."""
		# Check 1: Func cannot be mixed with constants
		if self.func is not None:
			if any(v is not None for v in (self.val, self.val_ini, self.val_fin)):
				raise ValueError("ActivePowerConfig cannot have both a 'func' and constant values defined.")

		elif self.val is not None:
			if self.val_ini is not None or self.val_fin is not None:
				raise ValueError("ActivePowerConfig cannot define 'val' alongside 'val_ini' or 'val_fin'.")

		elif self.val_ini is not None or self.val_fin is not None:
			if self.val_ini is None or self.val_fin is None:
				raise ValueError("ActivePowerConfig ramp requires both 'val_ini' and 'val_fin' to be defined.")

		else:
			raise ValueError("ActivePowerConfig must define either 'val', 'func', or a ramp ('val_ini' and 'val_fin').")

	@classmethod
	def constant(cls, k_step: int, value: float) -> "ActivePowerConfig":
		r"""Constant power ``value`` on step ``k_step``."""
		return cls(k_step=k_step, val=value)

	@classmethod
	def ramp(cls, k_step: int, ini: float, fin: float) -> "ActivePowerConfig":
		r"""Linear ramp from ``ini`` to ``fin`` over step ``k_step``."""
		return cls(k_step=k_step, val_ini=ini, val_fin=fin)

	@classmethod
	def function(cls, k_step: int, func: Callable[[float], float]) -> "ActivePowerConfig":
		r"""Power ``func(t_global)`` on step ``k_step``."""
		return cls(k_step=k_step, func=func)

	def to_dict(self) -> dict[str, float | None]:
		r"""Keyword arguments of ``dolfin_mech.core.TimeVaryingConstant``."""
		return {"val": self.val, "val_ini": self.val_ini, "val_fin": self.val_fin}


@dataclass(slots=True, frozen=True)
class Parameters(MaterialParameters):
	r"""Parameters of the isotropic active cell stress.

	Attributes:
	    phi_c: Reference cell volume fraction :math:`\phi_c`.
	    power_configs: One :class:`ActivePowerConfig` per step.
	    simulation_steps: Global steps (durations, ``t_ini``, ``t_fin``).
	    lmbda: Saturation parameter :math:`\lambda` (dimensionless, default 50).
	"""

	phi_c: dolfin.Function | dolfin.Constant
	power_configs: Sequence[ActivePowerConfig]
	simulation_steps: Sequence[Step]
	lmbda: float | dolfin.Constant = 50.0

	def __post_init__(self) -> None:
		r"""Convert a float ``lmbda`` to ``dolfin.Constant`` (UFL-compatible)."""
		object.__setattr__(self, "lmbda", _as_coefficient(self.lmbda))


class Constitutive(ConstitutiveLaw[Parameters]):
	r"""Isotropic active cell stress, saturating with the Eulerian cell fraction.

	Non-conservative: no energy, only a stress.

	.. math::
		\sigma_{act} = \frac{p_{cell}(t)\, \phi_c / J}{1 + \lambda \phi_c / J}, \qquad
		\mathbf{S}_c = J \sigma_{act} \mathbf{C}^{-1}

	:math:`p_{cell}` is a single ``dolfin.Constant`` (``p_cell``) updated by :meth:`update_time`.
	"""

	def __init__(self, kinematics: Kinematics, parameters: Parameters, name: str | None = None):
		r"""Build one ``TimeVaryingConstant`` per non-``func`` step and start on the first step."""
		super().__init__(kinematics, parameters, name=name)

		self._configs = {config.k_step: config for config in parameters.power_configs}

		self._step_managers = {}
		for config in parameters.power_configs:
			if config.func is None:
				self._step_managers[config.k_step] = dmech.core.TimeVaryingConstant(**config.to_dict())

		initial_step = min(self._step_managers.keys()) if self._step_managers else 0
		self._current_config = self._configs.get(initial_step)
		self._current_manager = self._step_managers.get(initial_step)

		# The single UFL proxy constant
		self.p_cell = dolfin.Constant(0.0)

	def set_k_step(self, k_step: int) -> None:
		r"""Select the power configuration of step ``k_step`` (called by the operator at each step)."""
		self._current_config = self._configs.get(k_step)
		self._current_manager = self._step_managers.get(k_step)

	def update_time(self, t_step: float) -> None:
		r"""Assign :math:`p_{cell}` at the normalized step time ``t_step`` :math:`\in [0, 1]`.

		A ``func`` receives the global time :math:`t_{ini} + t_{step}(t_{fin} - t_{ini})`. No-op if the step has no
		configuration.
		"""
		if self._current_config is None:
			return

		if self._current_config.func is not None:
			step = self._parameters.simulation_steps[self._current_config.k_step]
			t_glob = step.t_ini + t_step * (step.t_fin - step.t_ini)

			self.p_cell.assign(self._current_config.func(t_glob))

		elif self._current_manager is not None:
			self._current_manager.set_value_at_t_step(t_step)
			self.p_cell.assign(float(self._current_manager.val))

		else:  # pragma: no cover
			pass

	@cached_property
	def pk2(self) -> dolfin.Form:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S}_c`."""
		kin = self._kinematics
		phi_c = self._parameters.phi_c
		lmbda = self._parameters.lmbda

		phi_c_euler = phi_c / kin.J
		sigma_act = (self.p_cell * phi_c_euler) / (1.0 + lmbda * phi_c_euler)

		return kin.J * sigma_act * kin.C_inv

	@cached_property
	def pk1(self) -> dolfin.Form:
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P} = \mathbf{F}\mathbf{S}_c`."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J`."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J

	@property
	def current_power(self) -> float:
		r"""Current value of :math:`p_{cell}`."""
		return float(self.p_cell)
