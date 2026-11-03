# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            27-10-2026         #
# ----------------------------------- #

r"""Activation schedule :math:`\alpha(t)` of active cell laws (loading, not a material).

Owned by each active law (composition), e.g. :class:`.iso.law.Constitutive`.

Per step :math:`k`, :math:`\alpha` is either constant, a linear ramp in the step fraction
:math:`t_{step} \in [0, 1]`, or a function of the global time :math:`t`:

.. math::
	\alpha = \alpha_k, \qquad
	\alpha = \alpha_{ini} + t_{step}(\alpha_{fin} - \alpha_{ini}), \qquad
	\alpha = g_k(t)

The config of step :math:`k` can be carried by the step itself (:class:`ActivatedStep`); :func:`configs_from_steps`
then sets :math:`k` from the step position, so steps and configs cannot get out of order.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence

import dolfin
import dolfin_mech as dmech

from ....integration import Step


@dataclass(frozen=True)
class ActivePowerConfig:
	r""":math:`\alpha` on one step: ``val`` | (``val_ini``, ``val_fin``) | ``func(t)``, exclusively.

	Attributes:
	    k_step: Step index. ``None`` inside an :class:`ActivatedStep` (set by :func:`configs_from_steps`).
	    val: Constant :math:`\alpha_k`.
	    val_ini: Ramp start :math:`\alpha_{ini}`.
	    val_fin: Ramp end :math:`\alpha_{fin}`.
	    func: :math:`g_k(t)`, :math:`t` global time (solve units: s, or :math:`t_0` if scaled).

	Note:
	    Nondimensionalised time :math:`\hat t = t/t_0`: give ``func=lambda t_hat: g(t_hat * t0)`` for an SI law ``g``.
	"""

	k_step: int | None = None
	val: float | None = None
	val_ini: float | None = None
	val_fin: float | None = None
	func: Callable[[float], float] | None = None

	def __post_init__(self) -> None:
		"""Check that exactly one definition is given.

		Raises:
		    ValueError: Mixed or missing definitions.
		"""
		ramp = (self.val_ini, self.val_fin)
		if self.func is not None and any(v is not None for v in (self.val, *ramp)):
			raise ValueError("ActivePowerConfig cannot have both a 'func' and constant values defined.")
		if self.val is not None and any(v is not None for v in ramp):
			raise ValueError("ActivePowerConfig cannot define 'val' alongside 'val_ini' or 'val_fin'.")
		if self.func is None and self.val is None:
			if all(v is None for v in ramp):
				raise ValueError(
					"ActivePowerConfig must define either 'val', 'func', or a ramp ('val_ini' and 'val_fin')."
				)
			if any(v is None for v in ramp):
				raise ValueError("ActivePowerConfig ramp requires both 'val_ini' and 'val_fin' to be defined.")

	@classmethod
	def constant(cls, value: float, k_step: int | None = None) -> ActivePowerConfig:
		r""":math:`\alpha = \alpha_k` on step ``k_step``."""
		return cls(k_step=k_step, val=value)

	@classmethod
	def ramp(cls, ini: float, fin: float, k_step: int | None = None) -> ActivePowerConfig:
		r""":math:`\alpha: \alpha_{ini} \to \alpha_{fin}`, linear over step ``k_step``."""
		return cls(k_step=k_step, val_ini=ini, val_fin=fin)

	@classmethod
	def function(cls, func: Callable[[float], float], k_step: int | None = None) -> ActivePowerConfig:
		r""":math:`\alpha = g_k(t)` on step ``k_step``."""
		return cls(k_step=k_step, func=func)

	def to_dict(self) -> dict[str, float | None]:
		"""Keyword arguments of ``dolfin_mech.core.TimeVaryingConstant``."""
		return {"val": self.val, "val_ini": self.val_ini, "val_fin": self.val_fin}


@dataclass(frozen=True)
class ActivatedStep(Step):
	r""":class:`~fenicsoft.integration.Step` carrying its own :math:`\alpha` config.

	Attributes:
	    activation: :math:`\alpha` on this step, without ``k_step``. ``None``: keep the previous value.
	"""

	activation: ActivePowerConfig | None = None

	def __post_init__(self) -> None:
		"""Check the step fields and that ``activation`` has no ``k_step`` (set from the position).

		Raises:
		    ValueError: Invalid step fields, or ``activation.k_step`` given.
		"""
		super().__post_init__()
		if self.activation is not None and self.activation.k_step is not None:
			raise ValueError("ActivatedStep.activation must not set k_step: it is the step position.")


def configs_from_steps(steps: Sequence[Step]) -> list[ActivePowerConfig]:
	r"""One :class:`ActivePowerConfig` per step carrying one, with ``k_step`` = its position :math:`k` in ``steps``.

	Args:
	    steps: Load steps, in order (plain :class:`~fenicsoft.integration.Step` allowed: no config, previous
	        :math:`\alpha` kept).

	Returns:
	    Configs for :class:`ActivationSchedule` (``activation_configs`` / ``power_configs`` of the laws).
	"""
	return [
		replace(step.activation, k_step=k_step)
		for k_step, step in enumerate(steps)
		if isinstance(step, ActivatedStep) and step.activation is not None
	]


class ActivationSchedule:
	r"""Holds :math:`\alpha` as one ``dolfin.Constant`` (``p_act``) and updates it step by step.

	Args:
	    configs: One :class:`ActivePowerConfig` per activated step (steps without one keep the last value).
	    simulation_steps: ``problem.steps``, the ``dolfin_mech`` steps (``t_ini``, ``t_fin`` of each step), not the
	        :class:`~fenicsoft.integration.Step` definitions.

	Attributes:
	    p_act: :math:`\alpha`, UFL constant shared by every form using it.
	    time: Global time :math:`t` of the last :meth:`update_time` (solve units, as ``simulation_steps``).
	"""

	def __init__(self, configs: Sequence[ActivePowerConfig], simulation_steps: Sequence[Any]) -> None:
		"""Index the configs by step and create ``p_act = 0``.

		Until the first :meth:`set_k_step`, the current step is the first one with a constant or ramp config
		(function configs are skipped). Without any constant or ramp config, it is step 0, with its config if any
		(possibly a function one).

		Raises:
		    ValueError: A config without ``k_step`` (build them with :func:`configs_from_steps`).
		"""
		self._configs: dict[int, ActivePowerConfig] = {}
		for config in configs:
			if config.k_step is None:
				raise ValueError("ActivePowerConfig without k_step: use configs_from_steps(steps) for ActivatedStep.")
			self._configs[config.k_step] = config
		self._steps = simulation_steps
		self._managers = {
			k_step: dmech.core.TimeVaryingConstant(**config.to_dict())
			for k_step, config in self._configs.items()
			if config.func is None
		}
		first = min(self._managers) if self._managers else 0
		self._config = self._configs.get(first)
		self._manager = self._managers.get(first)
		self.p_act = dolfin.Constant(0.0)
		self.time = 0.0
		self._k_step = first

	def set_k_step(self, k_step: int) -> None:
		"""Select the config of step ``k_step``.

		Args:
		    k_step: Step index.
		"""
		self._k_step = k_step
		self._config = self._configs.get(k_step)
		self._manager = self._managers.get(k_step)

	def update_time(self, t_step: float) -> None:
		r"""Set :math:`\alpha` at the step fraction :math:`t_{step}`.

		Args:
		    t_step: :math:`(t - t_{ini})/(t_{fin} - t_{ini}) \in [0, 1]`.

		Raises:
		    IndexError: Function config on a step absent from ``simulation_steps``.
		"""
		if self._k_step < len(self._steps):
			step = self._steps[self._k_step]
			self.time = step.t_ini + t_step * (step.t_fin - step.t_ini)
		if self._config is None:
			return
		if self._config.func is not None:
			step = self._steps[self._k_step]  # IndexError on a missing step
			self.p_act.assign(self._config.func(step.t_ini + t_step * (step.t_fin - step.t_ini)))
		else:  # constant or ramp: a TimeVaryingConstant exists for this step
			assert self._manager is not None  # built for every config without func
			self._manager.set_value_at_t_step(t_step)
			self.p_act.assign(float(self._manager.val))

	@property
	def value(self) -> float:
		r"""Current :math:`\alpha`."""
		return float(self.p_act)
