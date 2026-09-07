# coding=utf8

# ------------------------------------ #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            07-09-2026         #
# ------------------------------------ #

r"""Length-scaled deformation kinematics for the nondimensionalized porous demo.

Status:
	Dormant / available-for-future-use. Built and unit-tested (see ``test/test_scaled_kinematics.py``)
	but **not currently wired into** ``playground_biaxial_porous_spherical.py``'s active pipeline.
	``initialise_problem`` there always builds the plain ``dolfin_mech.kinematics.Kinematics``,
	unconditionally, regardless of ``UserInputs.nondimensionalize``. Kept local to this demo
	(``src/``, tests in the sibling ``test/`` folder) in case a future variant of the
	nondimensionalization needs to rescale the displacement subsol *without* also rescaling the
	mesh coordinates (see "Why this is currently unused" below).

Why this exists
----------------
:class:`dolfin_mech.kinematics.Kinematics` computes :math:`\mathbf F = \mathbf I + \nabla
\mathbf u_s` directly from whatever ``dolfin.Function`` is handed to it as ``U``. If only the
*subsol* were rescaled to :math:`\hat{\mathbf u}_s = \mathbf u_s / L_0` while the mesh itself
stayed in physical coordinates (metres), ``dolfin.grad`` would differentiate w.r.t. the physical
coordinate and silently return :math:`\nabla \hat{\mathbf u}_s = \nabla \mathbf u_s / L_0`, off by
a factor of :math:`L_0` from the physical deformation gradient. This class exists to correct
exactly that mismatch: it redimensionalizes ``U`` by ``length_scale`` *before* taking the
gradient, so

.. math::
    \mathbf F = \mathbf I + L_0 \nabla \hat{\mathbf u}_s
              = \mathbf I + L_0 \nabla (\mathbf u_s / L_0)
              = \mathbf I + \nabla \mathbf u_s,

algebraically identical to the unscaled formulation -- a *value-preserving* reparametrization of
the Newton unknown, not a change to the physics.

Why this is currently unused
------------------------------
The active pipeline (see ``playground_biaxial_porous_spherical.py``'s module docstring, section
"10. Nondimensionalization") takes a different, more complete route: it rescales the **mesh
coordinates themselves** in-memory (:math:`\hat{\mathbf X} = \mathbf X / L_0`, right after
``io.load_mesh_data``, restored to physical before checkpointing) rather than only the
displacement subsol. Because the displacement subsol is then interpreted as the *same*
dimensionless field :math:`\hat{\mathbf u}_s = \mathbf u_s / L_0` on that rescaled mesh,

.. math::
    \nabla_{\hat{\mathbf X}} \hat{\mathbf u}_s = L_0 \nabla_{\mathbf X} \hat{\mathbf u}_s
                                                = L_0 \nabla_{\mathbf X} (\mathbf u_s / L_0)
                                                = \nabla_{\mathbf X} \mathbf u_s,

so the *plain*, unmodified ``dolfin_mech.kinematics.Kinematics`` already reproduces the exact
physical :math:`\mathbf F, J, \mathbf C, ...` with no wrapper needed -- the ``length_scale``
correction this class applies would double-count the :math:`L_0` factor already supplied by the
rescaled mesh's own ``dolfin.grad``. This class remains correct and independently useful for the
*mesh-left-physical* variant described above, hence it is kept, tested, and exported, but dormant.

What is deliberately left alone
--------------------------------
This module does not itself decide what else is or is not rescaled (mesh coordinates, time steps,
the cell-species transport coefficients, ``remodel_tau``, ...); see the demo's own module
docstring, "10. Nondimensionalization" section, for the full accounting of what the *active*
pipeline rescales and why.

Toggling
--------
Not currently toggled anywhere -- see "Status" above. A future caller wanting the
subsol-only-rescaling variant would construct this in place of ``dolfin_mech.kinematics.Kinematics``
with ``length_scale=scales.length`` and leave the mesh in physical coordinates.
"""

from __future__ import annotations

from typing import Any, Optional

import dolfin

###############################################################################


class ScaledKinematics:
	r"""Deformation kinematics built from a dimensionless displacement field.

	A drop-in replacement for ``dolfin_mech.kinematics.Kinematics`` (same constructor signature
	plus one extra keyword, same attribute set, same formulas) except that the deformation
	gradient redimensionalizes ``U`` by ``length_scale`` before taking its gradient:

	.. math::
	    \mathbf F = \mathbf I + L_0 \nabla \mathbf U .

	With ``length_scale=1.0`` (the default) this reduces byte-for-byte to
	``dolfin_mech.kinematics.Kinematics``'s own :math:`\mathbf F = \mathbf I + \nabla \mathbf U`,
	i.e. it is unconditionally backward compatible.

	Args:
	    U (dolfin.Function): Current displacement field. Dimensionless (:math:`\hat{\mathbf u}_s =
	        \mathbf u_s / L_0`) when ``length_scale`` is the same :math:`L_0`; physical (metres)
	        when ``length_scale=1.0``.
	    U_old (dolfin.Function, optional): Displacement field from the previous time step, in the
	        same units as ``U``. Defaults to None.
	    Q_expr (dolfin.Expression, optional): Rotation matrix for local coordinate systems.
	        Defaults to None.
	    length_scale (float): The characteristic length :math:`L_0` (metres) used to
	        redimensionalize ``U`` inside :math:`\mathbf F`. Must be strictly positive. Defaults to
	        ``1.0`` (backward compatible: ``U`` is then read as already being the physical
	        displacement, exactly recovering the base class's own behaviour).

	Attributes:
	    U (dolfin.Function): The current displacement field, as given.
	    length_scale (float): The length scale actually used for this instance (see the ``Args``
	        entry above); stored so it can be inspected or asserted against in tests.
	    dim (int): Spatial dimension.
	    I (dolfin.Identity): Identity tensor of dimension ``dim``.
	    F (ufl.core.expr.Expr): Deformation gradient, :math:`\mathbf F = \mathbf I + L_0 \nabla
	        \mathbf U`.
	    J (ufl.core.expr.Expr): :math:`J = \det(\mathbf F)`.
	    C (ufl.core.expr.Expr): Right Cauchy-Green tensor, :math:`\mathbf C = \mathbf F^T \mathbf
	        F`.
	    C_inv, IC, IIC (ufl.core.expr.Expr): :math:`\mathbf C^{-1}`, :math:`\mathrm{tr}(\mathbf C)`,
	        second invariant of :math:`\mathbf C`.
	    E (ufl.core.expr.Expr): Green-Lagrange strain, :math:`\mathbf E = (\mathbf C - \mathbf
	        I)/2`.
	    E_sph, E_dev (ufl.core.expr.Expr): Spherical and deviatoric parts of ``E``.
	    F_bar, C_bar, C_bar_inv, IC_bar, IIC_bar, E_bar (ufl.core.expr.Expr): Isochoric (``bar``)
	        counterparts of the above, :math:`\bar{\mathbf F} = J^{-1/\dim}\mathbf F`.
	    U_old, F_old, J_old, C_old, E_old, F_bar_old, C_bar_old, E_bar_old (ufl.core.expr.Expr):
	        Same quantities evaluated at the previous time step. Only set when ``U_old`` is given.
	    F_mid, J_mid, C_mid, E_mid, F_bar_mid, C_bar_mid, E_bar_mid (ufl.core.expr.Expr): Midpoint
	        (average of current/old) counterparts. Only set when ``U_old`` is given.
	    Q_expr (dolfin.Expression): The rotation matrix, as given. Only set when ``Q_expr`` is
	        given.
	    E_loc, E_bar_loc (ufl.core.expr.Expr): ``E``/``E_bar`` rotated into the local frame,
	        :math:`\mathbf Q \mathbf E \mathbf Q^T`. Only set when ``Q_expr`` is given.
	    E_old_loc, E_bar_old_loc (ufl.core.expr.Expr): Same, at the previous time step. Only set
	        when both ``U_old`` and ``Q_expr`` are given.
	"""

	def __init__(
		self,
		U: Any,  # noqa: N803 -- mirrors dolfin_mech.kinematics.Kinematics's own signature
		U_old: Optional[Any] = None,  # noqa: N803
		Q_expr: Optional[Any] = None,  # noqa: N803
		length_scale: float = 1.0,
	) -> None:
		"""Compute and store every kinematic quantity, redimensionalizing U by length_scale."""
		if not (length_scale > 0.0):
			raise ValueError(f"length_scale must be strictly positive, got {length_scale}.")

		self.U = U
		self.length_scale = length_scale

		self.dim = self.U.ufl_shape[0]
		self.I = dolfin.Identity(self.dim)

		self.F = self.I + length_scale * dolfin.grad(self.U)
		self.F = dolfin.variable(self.F)  # type: ignore
		self.J = dolfin.det(self.F)
		self.C = self.F.T * self.F
		self.C = dolfin.variable(self.C)  # type: ignore
		self.C_inv = dolfin.inv(self.C)
		self.IC = dolfin.tr(self.C)
		self.IIC = (dolfin.tr(self.C) * dolfin.tr(self.C) - dolfin.tr(self.C * self.C)) / 2
		self.E = (self.C - self.I) / 2
		self.E = dolfin.variable(self.E)  # type: ignore

		self.E_sph = dolfin.tr(self.E) / self.dim * self.I
		self.E_dev = self.E - self.E_sph

		self.F_bar = self.J ** (-1 / self.dim) * self.F
		self.C_bar = self.F_bar.T * self.F_bar
		self.C_bar_inv = dolfin.inv(self.C_bar)
		self.IC_bar = dolfin.tr(self.C_bar)
		self.IIC_bar = (dolfin.tr(self.C_bar) * dolfin.tr(self.C_bar) - dolfin.tr(self.C_bar * self.C_bar)) / 2
		self.E_bar = (self.C_bar - self.I) / 2

		if U_old is not None:
			self.U_old = U_old

			self.F_old = self.I + length_scale * dolfin.grad(U_old)
			self.J_old = dolfin.det(self.F_old)
			self.C_old = self.F_old.T * self.F_old
			self.E_old = (self.C_old - self.I) / 2

			self.F_bar_old = self.J_old ** (-1 / self.dim) * self.F_old
			self.C_bar_old = self.F_bar_old.T * self.F_bar_old
			self.E_bar_old = (self.C_bar_old - self.I) / 2

			self.F_mid = (self.F_old + self.F) / 2
			self.J_mid = (self.J_old + self.J) / 2
			self.C_mid = (self.C_old + self.C) / 2
			self.E_mid = (self.E_old + self.E) / 2

			self.F_bar_mid = (self.F_bar_old + self.F_bar) / 2
			self.C_bar_mid = (self.C_bar_old + self.C_bar) / 2
			self.E_bar_mid = (self.E_bar_old + self.E_bar) / 2

		if Q_expr is not None:
			self.Q_expr = Q_expr

			self.E_loc = self.Q_expr * self.E * self.Q_expr.T
			self.E_bar_loc = self.Q_expr * self.E_bar * self.Q_expr.T

			if U_old is not None:
				self.E_old_loc = self.Q_expr * self.E_old * self.Q_expr.T
				self.E_bar_old_loc = self.Q_expr * self.E_bar_old * self.Q_expr.T
