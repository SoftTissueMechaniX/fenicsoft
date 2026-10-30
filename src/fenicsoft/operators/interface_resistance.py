# coding=utf8

r"""Interface resistance in :math:`R_p`: leakage flux through a cell layer between a lumen and the porous gel."""

from typing import Any, Optional, Union

import dolfin
from dolfin_mech import operators

################################################################################


class InterfaceResistance(operators.Operator):
	r"""Surface term of the pressure row on the lumen interface :math:`\Gamma` (e.g. an endothelial monolayer).

	.. math::
		R_p \mathrel{+}= s \int_{\Gamma} \frac{p - P_{lum}}{R_{cell}}\, \delta p \, \mathrm{d}S

	With the Darcy row :math:`\int \nabla\delta p \cdot \mathbf{K}_l \nabla p` (see
	:class:`~fenicsoft.operators.darcy_gradient.DarcyGradient`), the boundary term of the mass balance is
	:math:`\int_\Gamma (\mathbf{w}\cdot\mathbf{N})\,\delta p`, so this operator imposes the outward Darcy flux
	:math:`\mathbf{w}\cdot\mathbf{N} = (p - P_{lum})/R_{cell}`: positive when fluid leaves the gel into the lumen
	(:math:`p > P_{lum}`), negative when it enters the gel (:math:`P_{lum} > p`). ``measure`` is integrated as
	given: with a reference-configuration measure, :math:`R_{cell}` is a resistance per unit reference area (no
	Nanson factor :math:`J \lVert \mathbf{F}^{-T}\mathbf{N} \rVert`).

	A ``TimeVaryingConstant`` lumen pressure is driven by :meth:`set_value_at_t_step`, i.e. ramped only when the
	operator is registered on a step (``problem.add_operator(..., k_step=k)``); the time integrator does not
	update global operators.

	Args:
	    p_pore: Pore pressure :math:`p` in the gel.
	    p_test: Test function :math:`\delta p`.
	    p_lumen: Lumen pressure :math:`P_{lum}`: float, ``dolfin.Constant``, UFL expression or
	        ``dolfin_mech.core.TimeVaryingConstant`` (its ``val`` enters the form).
	    resistance: Hydraulic resistance :math:`R_{cell} > 0` of the cell layer (float or scalar
	        ``dolfin.Constant``).
	    measure: Interface measure (required).
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Interface measure.
	    scale_factor: :math:`s`.
	    tv_p_lumen: The ``TimeVaryingConstant`` given as ``p_lumen``, else ``None``.
	    res_form: Residual form.

	Raises:
	    AssertionError: If ``measure`` is ``None`` or :math:`R_{cell} \le 0`.
	"""

	def __init__(
		self,
		p_pore: Any,
		p_test: Any,
		p_lumen: Any,
		resistance: Union[float, dolfin.Constant],
		measure: Optional[dolfin.Measure] = None,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form; asserts ``measure`` is given and :math:`R_{cell} > 0`."""
		assert measure is not None, "You must provide an interface measure dS."
		assert float(resistance) > 0, "Resistance must be strictly positive."

		self.measure = measure
		self.scale_factor = scale_factor
		self.tv_p_lumen = None

		if isinstance(p_lumen, (float, int)):
			p_lum_const = dolfin.Constant(p_lumen)
		elif hasattr(p_lumen, "val") and hasattr(p_lumen, "set_value_at_t_step"):  # core.TimeVaryingConstant
			self.tv_p_lumen = p_lumen
			p_lum_const = p_lumen.val
		else:
			p_lum_const = p_lumen

		r_cell = resistance if isinstance(resistance, dolfin.Constant) else dolfin.Constant(resistance)

		# Outward Darcy flux w.N = (p_pore - p_lumen) / R_cell: > 0 when fluid leaves the gel into the lumen
		self.res_form = scale_factor * ((p_pore - p_lum_const) / r_cell) * p_test * self.measure

	def set_value_at_t_step(self, t_step: float) -> None:
		r"""Ramp the lumen pressure to normalized step time ``t_step`` if it is a ``TimeVaryingConstant``.

		Args:
		    t_step: Normalized step time in :math:`[0, 1]`.
		"""
		if self.tv_p_lumen is not None:
			self.tv_p_lumen.set_value_at_t_step(t_step)
