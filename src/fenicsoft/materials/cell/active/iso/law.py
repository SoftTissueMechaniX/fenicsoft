r"""Isotropic active cell stress with a time-dependent contractile power :math:`p_{cell}(t)`."""

from dataclasses import dataclass
from functools import cached_property
from typing import Sequence, Union

import dolfin
from dolfin_mech.kinematics import Kinematics

from .....integration import Step
from ....materials import ConstitutiveLaw, MaterialParameters
from ..activation import ActivationSchedule, ActivePowerConfig


def _as_coefficient(value: Union[float, dolfin.Constant, dolfin.Function]) -> Union[dolfin.Constant, dolfin.Function]:
	r"""Wrap a float in a ``dolfin.Constant``; return ``dolfin.Function`` unchanged."""
	if isinstance(value, (dolfin.Constant, dolfin.Function)):
		return value
	return dolfin.Constant(value)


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

	Attributes:
	    schedule: :class:`~fenicsoft.materials.cell.active.activation.ActivationSchedule` of :math:`p_{cell}(t)`.
	    p_cell: :math:`p_{cell}`, the schedule's single ``dolfin.Constant`` (``schedule.p_act``).
	"""

	def __init__(self, kinematics: Kinematics, parameters: Parameters, name: str | None = None):
		r"""Build the :class:`~fenicsoft.materials.cell.active.activation.ActivationSchedule` of :math:`p_{cell}`."""
		super().__init__(kinematics, parameters, name=name)
		self.schedule = ActivationSchedule(parameters.power_configs, parameters.simulation_steps)
		self.p_cell = self.schedule.p_act  # alias: the single UFL constant

	def set_k_step(self, k_step: int) -> None:
		r"""Select the power configuration of step ``k_step`` (called by the operator at each step)."""
		self.schedule.set_k_step(k_step)

	def update_time(self, t_step: float) -> None:
		r"""Assign :math:`p_{cell}` at the normalized step time ``t_step`` :math:`\in [0, 1]`.

		A ``func`` receives the global time :math:`t_{ini} + t_{step}(t_{fin} - t_{ini})`. No-op if the step has no
		configuration.
		"""
		self.schedule.update_time(t_step)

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
		return self.schedule.value
