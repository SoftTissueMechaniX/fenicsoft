r"""Implementation of an Anisotropic Active Stress material law (Hill-type).

This module provides a constitutive law for modeling the active contraction
of muscle cells (fibers) in a continuum mechanics framework. It acts as an
anisotropic active prestress applied along a defined fiber direction field.

Mathematical Formulation:
    The active contribution to the Second Piola-Kirchhoff stress tensor
    (:math:`\mathbf{S}_{act}`) is formulated as:

    .. math::
        \mathbf{S}_{act} = \phi_{c,euler} \, p_{act}(t) \, f_{FL}(\lambda_c) \, \mathbf{M}

    Where:
        - :math:`\mathbf{M} = \mathbf{f}_0 \otimes \mathbf{f}_0` is the structural tensor.
        - :math:`\mathbf{f}_0` is the unit vector field representing the fiber orientation.
        - :math:`\phi_{c,euler} = \frac{\phi_{c,ref}}{J}` is the Eulerian cellular volume fraction.
        - :math:`p_{act}(t) = P_{max} \alpha(t)` is the purely time-dependent activation.
        - :math:`f_{FL}(\lambda_c)` is the Force-Length relationship.

    The Force-Length relationship uses a Gaussian distribution:

    .. math::
        f_{FL}(\lambda_c) = \exp\left(-\left(\frac{\lambda_c - \lambda_{opt}}{W}\right)^2\right)

    With :math:`\lambda_c = \sqrt{I_4} = \sqrt{\mathbf{f}_0 \cdot \mathbf{C} \cdot \mathbf{f}_0}`
    being the fiber stretch. :math:`I_4` is floored at :math:`10^{-6}` before the
    square root (see :attr:`Constitutive.f_force_length`'s own ``.. warning::`` for
    the real-run crash this floor fixes) -- analytically :math:`I_4 > 0` always, but
    a not-yet-converged Newton trial iterate can transiently evaluate it at or below
    zero, which an unguarded/epsilon-only ``sqrt`` propagates as ``NaN``.

Example:
    .. code-block:: python

        import dolfin
        from dolfin_mech.kinematics import Kinematics
        from fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig, Constitutive, Parameters
        from fenicsoft.materials import fiber_orientation

        # 1. Define kinematics from displacement u
        mesh = dolfin.UnitCubeMesh(5, 5, 5)
        V = dolfin.VectorFunctionSpace(mesh, "CG", 1)
        u = dolfin.Function(V)
        kin = Kinematics(u)

        # 2. Define cellular volume fraction and fiber orientation
        phi_c = dolfin.Constant(0.3)
        f0 = fiber_orientation.from_spherical_angles(45.0, 0.0)

        # 3. Configure the activation over time
        power_cfg = ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=100.0)

        # 4. Instantiate the material law
        params = Parameters(
            phi_c=phi_c,
            f0=f0,
            activation_configs=[power_cfg],
            simulation_steps=[...],  # Provide actual Step objects here
            use_force_length=True,
            lmbda_opt=1.05,
            W=0.3,
        )
        active_law = Constitutive(kinematics=kin, parameters=params)

        # 5. Access the active PK2 stress (to sum with passive stress)
        S_active = active_law.pk2
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Sequence

import dolfin
import dolfin_mech as dmech
from dolfin_mech.kinematics import Kinematics
from ufl_legacy.core.expr import Expr as UflExpr

from ....materials import ConstitutiveLaw, MaterialParameters
from ..iso.law import ActivePowerConfig


@dataclass(slots=True, frozen=True)
class Parameters(MaterialParameters):
	r"""Parameters for anisotropic cellular active stress (Hill-type).

	Attributes:
	    phi_c: Cellular volume fraction :math:`\phi_c` in the reference configuration.
	    f0: Fiber direction field object generating the UFL vector :math:`\mathbf{f}_0`.
	    activation_configs: Sequence of ActivePowerConfig (one per step) defining
	        the time evolution of the active factor between 0 and 1.
	    f_max (float | dolfin.Constant): maximal unit cell force
	    simulation_steps: The global 'steps' list containing durations and
	        timing information for the simulation. usually accessible after problem.add_step() through problem.steps.
	    use_force_length: Flag to activate the :math:`f_{FL}(\lambda_c)` relationship.
	        Defaults to True.
	    lmbda_opt: Optimal stretch :math:`\lambda_{opt}` for maximum active force. Defaults to 1.05.
	    W: Width parameter :math:`W` of the Gaussian force-length curve. Defaults to 0.3.
	    inv4_floor: A strictly positive numerical lower bound applied to the :math:`I_4`
	        invariant before computing its square root. Safeguards the Newton solver from
	        evaluating NaN during transient, non-converged steps. Defaults to 1e-6.
	    default_force_length: The constant fallback value returned when `use_force_length`
	        is disabled (typically 1.0, representing unscaled activation). Defaults to 1.0.
	"""

	phi_c: dolfin.Function | dolfin.Constant | dolfin.MultiMeshFunction
	f0: UflExpr
	activation_configs: Sequence[ActivePowerConfig]
	f_max: float | dolfin.Constant
	simulation_steps: Sequence[dmech.core.Step]
	use_force_length: bool = True
	lmbda_opt: float | dolfin.Constant = 1.05
	W: float | dolfin.Constant = 0.3
	inv4_floor: float = 1e-6
	default_force_length: float = 1.0


class Constitutive(ConstitutiveLaw[Parameters]):
	"""Anisotropic active stress contribution (Hill-type).

	This class evaluates the purely active mechanical contribution of the
	muscle fibers. It does not contain an elastic potential and should be
	added to a passive hyperelastic material law to form a complete
	Hill-type macroscopic model.
	"""

	def __init__(
		self,
		kinematics: Kinematics,
		parameters: Parameters,
		name: str | None = None,
	) -> None:
		"""Initialize the anisotropic active constitutive law.

		Args:
			kinematics: The kinematics object derived from the displacement field.
			parameters: The typed parameters defining the active law properties.
			name: Optional custom name for this constitutive block.
		"""
		super().__init__(kinematics, parameters, name=name)

		self._configs = {config.k_step: config for config in parameters.activation_configs}

		self._step_managers = {}
		for config in parameters.activation_configs:
			if config.func is None:
				self._step_managers[config.k_step] = dmech.core.TimeVaryingConstant(**config.to_dict())

		initial_step = min(self._step_managers.keys()) if self._step_managers else 0
		self._current_config = self._configs.get(initial_step)
		self._current_manager = self._step_managers.get(initial_step)

		# The single UFL proxy constant for the active power
		self.p_act = dolfin.Constant(0.0)

	def set_k_step(self, k_step: int) -> None:
		"""Hook called when a new simulation phase/step starts.

		Args:
		    k_step: The index of the new simulation step.
		"""
		self._current_config = self._configs.get(k_step)
		self._current_manager = self._step_managers.get(k_step)

	def update_time(self, t_step: float) -> None:
		"""Update the internal active power based on normalized step time.

		Args:
		    t_step: The normalized time within the current step [0.0, 1.0].
		"""
		if self._current_config is None:
			return

		if self._current_config.func is not None:
			step = self._parameters.simulation_steps[self._current_config.k_step]
			t_glob = step.t_ini + t_step * (step.t_fin - step.t_ini)
			self.p_act.assign(self._current_config.func(t_glob))

		elif self._current_manager is not None:
			self._current_manager.set_value_at_t_step(t_step)
			self.p_act.assign(float(self._current_manager.val))

		else:  # pragma: no cover
			pass

	@property
	def current_activation(self) -> float:
		"""Returns the current numerical value of the active power (alpha)."""
		return float(self.p_act)

	@cached_property
	def f_force_length(self) -> Any:
		r"""Evaluate the Force-Length relationship :math:`f_{FL}(\lambda_c)`.

		If use_force_length is False, returns a constant 1.0.
		Otherwise, computes the Gaussian function based on fiber stretch.

		Returns:
		    The UFL expression for the force-length modulation factor.

		.. warning::
		    **Real-run fix: epsilon-only guard replaced with a genuine floor.**
		    :math:`I_4 = \mathbf{f}_0 \cdot \mathbf{C} \cdot \mathbf{f}_0` is
		    mathematically guaranteed strictly positive for any unit
		    :math:`\mathbf{f}_0` and any genuinely admissible (SPD)
		    :math:`\mathbf{C} = \mathbf{F}^T\mathbf{F}` -- but only *at* a valid
		    mechanical state. During a large, not-yet-converged Newton trial
		    iterate (especially with no line-search/relaxation damping, i.e.
		    ``relax`` fixed at 1.0), :math:`\mathbf{F}` can be transiently
		    near-singular or otherwise far from any admissible deformation at
		    some quadrature points, so the *discretely evaluated* :math:`I_4`
		    can come out at or below zero there, even though it is analytically
		    non-negative for any true deformation gradient. Since
		    :math:`d\sqrt{x}/dx = 1/(2\sqrt{x}) \to \infty` as :math:`x \to 0`,
		    the previous guard -- a plain epsilon shift,
		    ``dolfin.sqrt(inv4 + dolfin.DOLFIN_EPS)`` -- might be not enough: it only
		    nudges the argument away from *exact* zero, and does nothing once
		    :math:`I_4` is genuinely negative.
		"""
		if not self._parameters.use_force_length:
			return dolfin.Constant(self._parameters.default_force_length)

		kin = self._kinematics
		f0 = self._parameters.f0

		inv4 = dolfin.inner(kin.C * f0, f0)
		safe_inv4 = dolfin.conditional(inv4 > self._parameters.inv4_floor, inv4, self._parameters.inv4_floor)
		lmbda_c = dolfin.sqrt(safe_inv4)

		# Gaussian model for Force-Length relationship
		opt = self._parameters.lmbda_opt
		gauss_band = self._parameters.W
		return dolfin.exp(-(((lmbda_c - opt) / gauss_band) ** 2))

	@cached_property
	def pk2(self) -> dolfin.Form:
		r"""Compute the Second Piola-Kirchhoff active stress tensor :math:`\mathbf{S}_{act}`.

		Returns:
		    The UFL form of the active PK2 tensor.
		"""
		kin = self._kinematics
		f0 = self._parameters.f0
		phi_c = self._parameters.phi_c

		struct_tens = dolfin.outer(f0, f0)

		phi_c_euler = phi_c / kin.J

		# Final active stress weighted by cell presence
		return phi_c_euler * self._parameters.f_max * self.p_act * self.f_force_length * struct_tens

	@cached_property
	def pk1(self) -> dolfin.Form:
		r"""Compute the First Piola-Kirchhoff active stress tensor :math:`\mathbf{P}_{act}`.

		Returns:
		    The UFL form of the active PK1 tensor.
		"""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		r"""Compute the Cauchy active stress tensor :math:`\sigma_{act}`.

		Returns:
		    The UFL form of the active Cauchy tensor.
		"""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
