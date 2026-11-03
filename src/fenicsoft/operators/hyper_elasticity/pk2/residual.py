r"""Hyper-elastic term of :math:`R_u` with the second Piola-Kirchhoff stress :math:`\mathbf{S}`."""

from typing import Any

import dolfin
from dolfin_mech.operators import Operator

from ....materials import ConstitutiveLaw, MaterialParameters

################################################################################


class HyperElasticity(Operator):
	r"""Internal virtual work of the momentum row, PK2 form.

	.. math::
		R_u \mathrel{+}= s \int_{\Omega_0} \mathbf{S} : \delta\mathbf{E} \, \mathrm{d}V

	Args:
	    disp: Displacement :math:`\mathbf{u}`.
	    disp_test: Test function :math:`\delta\mathbf{u}`.
	    material: :class:`~fenicsoft.materials.ConstitutiveLaw` providing ``pk2`` and ``kinematics.E``.
	    measure: Integration measure.
	    k_step: Step index passed to the material by :meth:`set_value_at_t_step`.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    material: The constitutive law.
	    k_step: Step index.
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		disp: dolfin.Function,
		disp_test: Any,
		material: ConstitutiveLaw[MaterialParameters],
		measure: dolfin.Measure,
		k_step: int = 0,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = measure
		self.material = material
		self.k_step = k_step
		self.scale_factor = scale_factor
		de_test = dolfin.derivative(material.kinematics.E, disp, disp_test)
		self.res_form = scale_factor * dolfin.inner(material.pk2, de_test) * self.measure

	def set_value_at_t_step(self, t_step: float) -> None:
		r"""Pass ``k_step`` and the normalized step time to the material.

		Args:
		    t_step: Normalized time within the current step, :math:`t_{step} \in [0, 1]`.
		"""
		self.material.set_k_step(self.k_step)
		self.material.update_time(t_step)

	def set_dt(self, dt: float) -> None:
		r"""Pass :math:`\Delta t` to the material (every :class:`~fenicsoft.materials.ConstitutiveLaw` has ``set_dt``).

		Args:
		    dt: Time step.
		"""
		self.material.set_dt(dt)
