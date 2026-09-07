# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Domain-split initial volume fractions and the pillar-interior constraint, for the porous demo.

**Global saturation** (mirroring ``main_internal_variable.py``'s own triphasic
mixture): :math:`\phi_s + \phi_f + \phi_c = 1` everywhere.

* **Pillars** (theoretically fully solid PDMS): :math:`\phi_{s,0} = 1`,
  :math:`\Phi_c(\mathbf{x}, 0) = 0`, and :math:`\Phi_c \equiv 0` for **all**
  later times too -- via two complementary mechanisms, both purely local:
  a Dirichlet BC on the gel/pillar interface (the native
  ``SIDE_PILLARS_*`` facet tags -- see ``microtissue_pillars.py``'s own
  module docstring, section 3), which pins the interface exactly, and
  :class:`PillarInteriorIdentity` below, which pins every dof strictly
  interior to a pillar exactly. Neither depends on the other; see that
  class's own docstring for why both are cheap to keep together.
* **Gel** (everywhere else): :math:`\phi_{s,0} =` :attr:`UserInputs.phi_s_gel_init`
  (0.25 by spec), :math:`\Phi_c(\mathbf{x}, 0) =` :attr:`UserInputs.phi_c_init`
  (the usual ``seeding_density_m3 * v_ci`` construction), and the fluid takes
  up the complement, :math:`\phi_{f,0} = 1 - \phi_{s,0} - \Phi_c(\mathbf{x},0)`
  -- not built here as its own field (the fluid fraction is a *derived*
  Eulerian quantity, :math:`\phi_f = 1 - (\Phi_{s,0} + \Phi_c)/J`, exactly as
  in ``main_internal_variable.set_qois_fois``'s own ``current_fluid_fraction``
  FOI), but validated at construction time so a bad ``phi_s_gel_init``/
  ``phi_c_init`` combination fails loudly instead of silently going negative.
"""

from __future__ import annotations

from typing import Any, Sequence

import dolfin
from dolfin_mech import operators
from domain_fields import build_domain_split_dg0_field


def build_initial_phi_s0_field(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	pillar_markers: Sequence[int],
	phi_s_gel_init: float,
	name: str = "phi_s0",
) -> dolfin.Function | dolfin.MultiMeshFunction:
	r"""Build the initial (reference) solid volume fraction field, domain-split gel/pillar.

	Args:
	    mesh (dolfin.Mesh): The computational domain (gel + pillars).
	    domains_mf (dolfin.MeshFunction): Cell-wise volume markers.
	    pillar_markers (Sequence[int]): The ``PILLAR_*`` marker values (as ``int``).
	    phi_s_gel_init (float): Initial solid fraction in the gel (0.25 by spec).
	    name (str): Name given to the returned field.

	Returns:
	    dolfin.Function: DG0 field, ``1.0`` in ``PILLAR_*`` cells (pillars are
	    theoretically fully solid), ``phi_s_gel_init`` in every ``GEL_*`` cell.
	"""
	return build_domain_split_dg0_field(
		mesh=mesh,
		domains_mf=domains_mf,
		pillar_markers=pillar_markers,
		pillar_value=1.0,
		gel_value=phi_s_gel_init,
		name=name,
	)


def build_initial_phi_c_field(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	pillar_markers: Sequence[int],
	phi_c_gel_init: float,
	family: str,
	degree: int,
	name: str = "phi_c_init",
) -> dolfin.Function | dolfin.MultiMeshFunction:
	r"""Build the initial cellular reference volume fraction field, domain-split gel/pillar, on a CG space.

	Unlike :func:`build_initial_phi_s0_field` (a DG0 *data* field, never solved for), this
	builds the actual initial guess/data for the :math:`\Phi_c` **subsol** itself, which must
	live on the same (CG) space it is solved on (see this package's own module docstring for
	why :math:`\Phi_c` is CG, not DG0). A CG field has no interior dofs to assign per-cell the
	way :func:`build_initial_phi_s0_field` does (``dofmap.entity_dofs(mesh, tdim, cells)`` is
	empty for e.g. P1 Lagrange -- every dof lives on a lower-dimensional entity instead), so
	this zeros every **vertex dof whose incident cells are *all* pillar-tagged** (a vertex
	strictly interior to a pillar, not touching the gel) and leaves every other dof (gel
	interior and gel/pillar interface vertices alike) at ``phi_c_gel_init``. Interface vertices
	default to the gel's own value here purely as a Newton *initial guess*; the Dirichlet BC on
	the native ``SIDE_PILLARS_*`` interface facets overrides them to exactly zero as soon as the
	constraint is applied, so this choice has no effect on the converged solution. Only vertex-associated
	dofs are set exactly this way -- for a
	higher-order (e.g. P2) space, edge-midpoint dofs strictly inside the pillar are left at
	``phi_c_gel_init`` as an (equally harmless) initial-guess approximation; this project's own
	pairing (``pressure_degree = displacement_degree - 1 = 1``, i.e. plain P1) has no such dofs
	to begin with.

	**MPI safety.** ``dolfin.vertices(mesh)`` iterates every vertex this process can see,
	including vertices on a partition boundary that this process does *not* own (only
	incident to cells owned by a neighboring rank). ``dofmap.entity_dofs`` still returns a
	valid *local* dof index for such a vertex -- in dolfin's local dof numbering, owned dofs
	occupy indices ``[0, local_vec.size)`` and any off-process-owned ("ghost") dofs are
	appended immediately after, at indices ``>= local_vec.size`` (``local_vec`` comes from
	``vector().get_local()``, which spans only the owned range). Writing into one of those
	appended indices with a plain ``local_vec[dof] = 0.0`` raises an ``IndexError`` under
	``mpirun`` (each rank sees a different local dof count), so every dof index is bounds-checked
	against ``local_vec.size`` before assignment: the rank that actually owns a given shared
	vertex is guaranteed to see it as an in-range, owned dof and zero it there, so nothing is
	lost by skipping the other ranks' out-of-range views of the same vertex.

	Args:
	    mesh (dolfin.Mesh): The computational domain (gel + pillars).
	    domains_mf (dolfin.MeshFunction): Cell-wise volume markers.
	    pillar_markers (Sequence[int]): The ``PILLAR_*`` marker values (as ``int``).
	    phi_c_gel_init (float): Initial cell fraction in the gel (``seeding_density_m3 * v_ci``).
	    family (str): FE family to build this field on -- must match ``phic_subsol``'s own
	        (``user_inputs.cell_fraction_family``, ``"CG"``).
	    degree (int): FE degree to build this field on -- must match ``phic_subsol``'s own
	        (``problem.pressure_degree``).
	    name (str): Name given to the returned field.

	Returns:
	    dolfin.Function: CG field, ``0.0`` on every vertex dof strictly interior to a pillar,
	    ``phi_c_gel_init`` everywhere else (gel interior and gel/pillar interface alike).
	"""
	space = dolfin.FunctionSpace(mesh, family, degree)
	field = dolfin.interpolate(dolfin.Constant(phi_c_gel_init), space)

	tdim = mesh.topology().dim()
	mesh.init(0, tdim)  # vertex -> incident-cell connectivity

	pillar_set = {int(m) for m in pillar_markers}
	tags = domains_mf.array()
	dofmap = space.dofmap()

	local_vec = field.vector().get_local()
	n_owned = local_vec.size
	for vertex in dolfin.vertices(mesh):
		incident_cells = vertex.entities(tdim)
		if len(incident_cells) == 0:
			continue
		all_pillar = all(int(tags[int(cell_idx)]) in pillar_set for cell_idx in incident_cells)
		if not all_pillar:
			continue
		for dof in dofmap.entity_dofs(mesh, 0, [vertex.index()]):
			if dof < n_owned:  # skip ghost dofs; the owning rank sees this same vertex as in-range.
				local_vec[dof] = 0.0

	field.vector().set_local(local_vec)
	field.vector().apply("insert")
	field.rename(name, name)
	return field


def validate_gel_saturation(phi_s_gel_init: float, phi_c_gel_init: float) -> float:
	r"""Validate the gel's own initial saturation split and return the implied fluid fraction.

	Args:
	    phi_s_gel_init (float): Initial gel solid fraction.
	    phi_c_gel_init (float): Initial gel cell fraction.

	Returns:
	    float: The implied initial gel fluid fraction, :math:`\phi_{f,0} = 1 - \phi_{s,0} - \Phi_{c,0}`
	    (at :math:`t=0`, :math:`J=1`, so :math:`\Phi_c = \phi_c` there).

	Raises:
	    ValueError: If :math:`\phi_{s,0} + \Phi_{c,0} \geq 1` (negative/zero fluid fraction) or either
	        input is negative.
	"""
	if phi_s_gel_init < 0.0 or phi_c_gel_init < 0.0:
		raise ValueError(f"phi_s_gel_init ({phi_s_gel_init}) and phi_c_gel_init ({phi_c_gel_init}) must both be >= 0.")
	phi_f_gel_init = 1.0 - phi_s_gel_init - phi_c_gel_init
	if phi_f_gel_init <= 0.0:
		raise ValueError(
			f"phi_s_gel_init + phi_c_gel_init ({phi_s_gel_init + phi_c_gel_init}) must be strictly less "
			"than 1, so the complement (fluid fraction) is strictly positive."
		)
	return phi_f_gel_init


class PillarInteriorIdentity(operators.Operator):
	r"""Force :math:`\Phi_c` to :math:`0` over a pillar measure, safe even for CG (not just DG0).

	**Why this still works for CG1.** Registering
	:math:`\int_{\Omega_0^{\text{pillar}}} \Phi_c\,\delta c\,dV = 0` with the *global* CG test
	function ``problem.phic_subsol.dsubtest`` is, for a dof strictly interior to the pillar (its
	own basis function's support entirely inside pillar cells, touching no gel cell at all), the
	equation :math:`\mathbf{M}_{\text{pillar}}\,\Phi_c = 0` restricted to that dof's own row --
	where :math:`\mathbf{M}_{\text{pillar}}` is the pillar-restricted CG mass matrix, symmetric
	positive definite on that sub-block. That system has the unique solution
	:math:`\Phi_c = 0`, exactly as clean as the plain per-cell DG0 trick was, just now expressed
	through a real (positive-definite) mass matrix instead of a diagonal one. For a dof sitting
	*on* the gel/pillar interface (basis support straddling both), this operator only
	contributes the pillar-side portion of that dof's own row -- but since the interface itself
	already carries an exact Dirichlet ``Phi_c = 0`` BC (on the native ``SIDE_PILLARS_*`` facet
	tags, see ``microtissue_pillars.py``), that dof's row is overwritten by the constraint
	regardless, so this operator's own contribution there is redundant, not incorrect.

	**Why keep both mechanisms.** With this operator active over the *whole* pillar volume, the
	gel-side transport operators (``ChangeRate``/``IsotropicDiffusion``/haptotaxis/proliferation)
	no longer need to be registered over the pillar at all -- cheaper (no meaningless-physics
	assembly there) and cleaner than the whole-mesh-registration alternative. The interface
	Dirichlet BC is kept anyway for interface-dof exactness independent of solver tolerance on
	this operator's own (unscaled, :math:`O(1)`) mass-matrix magnitude.

	Args:
	    function (Any): The subsol's current-iterate UFL expression (``problem.phic_subsol.subfunc``).
	    test (Any): The subsol's own (global CG) test function (``problem.phic_subsol.dsubtest``).
	    measure (dolfin.Measure): The **pillar-restricted** measure (``problem.dV(int(PILLAR_marker))``
	        -- must not be the whole-mesh measure).
	    scale_factor (float): Multiplies the whole residual contribution. Defaults to ``1.0``
	        (backward compatible with every existing caller). This operator has no natural
	        coefficient argument to pre-scale (unlike, e.g., ``ChangeRate``'s ``dt``), so it is
	        the "orphan constant" case that motivated adding ``scale_factor`` in the first
	        place: with a nondimensionalized problem, the rest of R_c (gel-side transport)
	        carries a natural :math:`L_0^3/t_0` rate normalization, while this pillar-only
	        identity term does not -- pass ``scale_factor=1/characteristic_scales.rate`` (or the
	        block's own normalization constant) to make this term's magnitude consistent with
	        the rest of the rescaled residual instead of silently reintroducing an SI-scale
	        block. See this demo's own LaTeX note, section on nondimensionalized residuals.

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    scale_factor (float): The scale factor actually used for this instance (see the
	        ``Args`` entry above); stored so it can be inspected or asserted against in tests.
	    res_form (dolfin.Form): The residual :math:`\text{scale\_factor} \int_{\text{pillar}}
	        \Phi_c\, \delta c\, dV`.
	"""

	def __init__(self, function: Any, test: Any, measure: dolfin.Measure, scale_factor: float = 1.0) -> None:
		"""Initialize the pillar-interior identity operator."""
		self.measure = measure
		self.scale_factor = scale_factor
		self.res_form = scale_factor * function * test * self.measure
