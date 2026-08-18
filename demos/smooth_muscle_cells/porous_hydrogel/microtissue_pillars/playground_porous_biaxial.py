r"""Porous sibling of the monophasic BMT microtissue-pillars demo (Stage A).

This is Stage A of a three-script, MPI-safe pipeline mirroring the
monophasic sibling's own (see that module's own module docstring, section
1, for the full rationale for why the mesh cut must be its own, always-serial
script): this script (Stage A, run under ``mpirun``) checkpoints its
converged displacement/fiber/pressure/cell-fraction fields via
:func:`checkpoint_solution`; ``cut_to_core.py`` (run serially, never under
``mpirun``) reloads them, extracts the ``CORE``-only submesh, and transfers
all four fields onto it; ``playground_uniaxial_release.py`` (Stage B, run
under ``mpirun`` again) loads that cut submesh and continues the simulation
with the two side patches released. See ``cut_to_core.py`` and
``playground_uniaxial_release.py``'s own module docstrings for what is
genuinely new/harder here relative to the monophasic pipeline (transferring
two additional, truly-solved poro subsols; rebuilding the domain-restriction
geometry for only the ``CORE`` patch's own pillars; and the new physical
decision needed for the freshly-cut gel face's own hydraulic boundary
condition).

Same geometry, same 12-pillar biaxial ("BMT") clamp, and the same in-plane
isotropic anisotropic-fiber active material as
``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars/playground_biaxial.py``
(see that module's docstring for the full geometric/loading rationale, which
is not repeated here). The difference is purely constitutive: the gel is now
a genuine **porous** medium (interstitial liquid pressure :math:`p_l` and a
**solved** cell volume fraction :math:`\Phi_c`, with real proliferation and
diffusion, rather than a prescribed :math:`\phi_c(\mathbf{x})` profile) --
the pillars remain purely single-phase solid (PDMS, impermeable, no cells).

1. Governing equations
--------------------------
Displacement :math:`\mathbf{u}_s` is solved **everywhere** (gel and
pillars). Liquid pressure :math:`p_l` and cell fraction :math:`\Phi_c`
(reference-configuration, Lagrangian) are only *physically meaningful* in
the gel -- see section 4 for how that restriction is actually implemented,
since dolfin 2019 has no built-in mixed-dimensional/restricted-subspace
support (no ``multiphenics`` dependency in this project; see
``pyproject.toml``).

**Momentum balance** (gel and pillars):

.. math::
    \int_{\Omega_0} \left( \mathbf{P}_{s} - p_l J \mathbf{F}^{-T} \right)
    : \nabla_X(\delta \mathbf{u}_s) \, dX = 0

where :math:`\mathbf{P}_s` is the solid skeleton's own first
Piola-Kirchhoff stress (passive Neo-Hookean + quadratic volumetric penalty,
plus the anisotropic Hill-type active fiber term in the gel only -- see
section 3) and the :math:`-p_l J \mathbf{F}^{-T}` term
(:class:`fenicsoft.operators.fluid_stress.triphasic.pk1.FluidStress`) is
only assembled over the gel (in the pillars, :math:`p_l` is a pinned,
non-physical placeholder, see section 4, and this term is simply never
added there).

**Total mixture mass balance** (gel only):

.. math::
    \int_{\Omega_0} \left[ \frac{J - J^n}{\Delta t} \delta p_l
    + \nabla_X \delta p_l \cdot \mathbf{K}_L \cdot \nabla_X p_l \right] dX = 0

(:class:`fenicsoft.operators.ChangeRate` for the first term,
:class:`fenicsoft.operators.DarcyGradient` for the second -- a linearized,
reference-configuration Darcy flux, matching
``demos/smooth_muscle_cells/porous_hydrogel/cube_iso_contraction/main_internal_variable.py``'s
own convention).

**Cell species conservation** (gel only):

.. math::
    \int_{\Omega_0} \left[ \frac{\Phi_c - \Phi_c^n}{\Delta t} \delta c
    - \mathbf{Q}_{diff} \cdot \nabla_X \delta c
    - r(\mathbf{x}) \left(1 - \frac{\Phi_c}{\Phi_{c,max}}\right) \Phi_c \, \delta c \right] dX = 0

with :math:`\mathbf{Q}_{diff} = -D_\phi J \mathbf{C}^{-1} \nabla_X(\Phi_c/J)`
(:class:`fenicsoft.operators.cell.IsotropicDiffusion`) and a **saturated**
logistic proliferation source
(:class:`fenicsoft.operators.cell.proliferation.saturated.SaturatedProliferation`)
whose rate :math:`r(\mathbf{x})` is spatially gated (section 5), not a bare
constant -- unlike ``cube_iso_contraction``, which uses a uniform rate.
Haptotaxis is deliberately **not** included in this first version (scope
control -- see the "Still not done" note at the end of this docstring).

2. Domain and boundary conditions
-------------------------------------
**Mechanical (Dirichlet):** identical to the monophasic sibling -- every
pillar base clamped, :math:`\mathbf{u}_s = \mathbf{0}`, for every load step.

**Hydraulic (Dirichlet):** :math:`p_l = 0` on the gel's own *free* exterior
surface -- see the docstring's final section for the physical reasoning
behind this choice, and :func:`_GelFreeSurface` for how it is identified
geometrically (there is currently no dedicated facet marker for it; see
section 4).

**Hydraulic/cellular (regularizing pin):** :math:`p_l = \Phi_c = 0`
throughout the pillar's own footprint (any :math:`z`) -- not a physical
boundary condition, a numerical regularization, see section 4.

3. Cellular fibers and active stress
-----------------------------------------
Identical to the monophasic sibling: the same in-plane-isotropic random
initial fiber field
(:func:`fenicsoft.materials.orientation_factory_methods.from_random_planar_field`),
the same two-step (ramp, then hold) activation schedule, and the same
:class:`~fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`
wiring for fiber remodeling. The one substantive change: the anisotropic
active material's :math:`\phi_c` weight is now the **solved**, current
(Eulerian) cell fraction :math:`\Phi_c / J` (from :attr:`problem.phic_subsol`)
rather than a prescribed field -- cellular activation now genuinely couples
to however many cells the proliferation/diffusion system has actually put
in a given element, rather than assuming a fixed distribution from the
start.

4. Domain restriction without ``multiphenics``
---------------------------------------------------
This project's ``dolfin_mech`` stack has no true mixed-dimensional/
block-restricted function space support (checked: no ``multiphenics``
dependency, and ``dolfin_mech.problems.Problem`` has no domain-restricted
subsol mechanism of its own -- confirmed by reading its source directly).
Every existing porous_hydrogel demo in this repository
(``cube_iso_contraction``, ``cylinder_jellyfish_contraction``) sidesteps
this by being a single, homogeneous poroelastic domain -- neither has ever
needed a poro/non-poro split. This demo is, as far as this codebase goes,
the first to need one, so the mechanism is new:

1. :attr:`problem.pl_subsol` and :attr:`problem.phic_subsol` are built over
   the **whole** mesh (gel and pillars), exactly like every other subsol --
   there is no way to make them exist "only in the gel" at the
   ``FunctionSpace`` level with this stack.
2. Every poro-physics operator (Darcy, the two ``ChangeRate`` terms,
   ``FluidStress``, diffusion, proliferation) is registered with
   ``measure=problem.dV(int(marker))`` for **gel markers only** -- mirroring
   this codebase's own established one-operator-per-tag multi-material
   convention (see the monophasic sibling's ``set_weak_form_and_bcs``). This
   means ``dolfin_mech.problems.Problem.set_variational_formulation``'s
   assembled residual has **zero** contribution from any poro equation for
   any test function supported *only* on pillar cells.
3. That is a problem for :math:`p_l`/:math:`\Phi_c` degrees of freedom whose
   entire nodal support lies strictly inside a pillar (no adjacent gel
   cell): their residual row is identically zero for *any* trial value --
   a structurally singular Jacobian, not merely an ill-conditioned one.
   Nodes exactly *at* the gel-pillar interface are fine (their basis
   function's support extends into an adjacent gel cell too, where the
   poro operators are active) -- restricting the operators' own measure to
   gel cells already gives the correct, physically-appropriate **natural
   (zero-flux) boundary condition** there for free, with no extra effort:
   an impermeable pillar wall should not let fluid or cells flux across it,
   and that is exactly what "the poro weak form simply isn't assembled on
   the other side" already enforces.
4. The truly-interior pillar DOFs are regularized by pinning them to a
   fixed, physically meaningless placeholder value (:math:`p_l = \Phi_c = 0`)
   via a **pointwise**, purely geometric
   :class:`dolfin.SubDomain` (:func:`_PillarInterior` below) rather than any
   mesh-function-based constraint -- ``method="pointwise"`` applies to any
   matching degree of freedom regardless of whether it sits on a boundary
   facet, which a standard ``method="topological"`` constraint cannot do
   for genuinely interior DOFs. For simplicity this uses a single radius
   (:attr:`UserInputs.pillar_lid_radius`, the larger of the pillar's two
   cross-sectional radii) at every :math:`z`, rather than tapering it to
   the true, smaller shaft radius below the lid -- a minor, documented
   over-inclusion (a thin annulus of otherwise-legitimate gel-side
   interface DOFs, between the shaft and lid radii, gets pinned too,
   slightly overriding the natural zero-flux condition there with a
   Dirichlet one) rather than a structural problem.

5. Proliferation confined to the tissue's central region
-------------------------------------------------------------
"Cells do not proliferate around the pillars, only in the central region"
(explicit user instruction) is implemented the same way the monophasic
sibling already suppresses :math:`\phi_c` near the clamped perimeter:
:func:`build_proliferation_gate_field` reuses
:func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_rectangle_interior`
(with ``max_val=1.0``, i.e. a pure :math:`[0, 1]` weight, not a volume
fraction) to build a smoothed indicator that saturates to 1 deep in the
tissue's interior and falls to 0 near every outer edge (where all 12
pillars sit, see the monophasic sibling's module docstring, section 1).
The actual proliferation rate fed to
:class:`~fenicsoft.operators.cell.proliferation.saturated.SaturatedProliferation`
is :attr:`UserInputs.prol_coeff` times this gate, not a bare constant --
:math:`r(\mathbf{x}) = r_0 \cdot g(\mathbf{x})`.

.. note::
    **On** :math:`p_l = 0` **on "all free gel surfaces", and whether that
    is right for this paper.** Explicitly asked by the user; answered here
    for the record. Mostert et al. (2026) (see the monophasic sibling's
    module docstring for the full citation) embeds cardiac cells in a
    **collagen hydrogel bathed in culture medium** -- a fully immersed,
    free-draining boundary. In poroelasticity/consolidation theory
    (Biot), the standard boundary condition at a surface in direct contact
    with an open fluid reservoir at ambient pressure is exactly
    :math:`p_l = 0` (relative interstitial pressure equal to the
    surrounding bath, i.e. no build-up of excess pore pressure there,
    fluid free to drain in or out) -- this is the poroelastic analogue of a
    "drained" boundary, and is what
    ``cube_iso_contraction``/``cylinder_jellyfish_contraction`` already
    apply on their own single free (top) surface. Applying it to *every*
    truly free gel surface (top, bottom, and the four outer side walls --
    see :func:`_GelFreeSurface`) rather than only one face is the correct
    generalization for a microtissue immersed on all exposed sides, not an
    overreach. The one place :math:`p_l = 0` would be **wrong** is at the
    gel-pillar contact surface (the pillar shaft/lid walls): PDMS is
    impermeable, so that interface needs a **no-flux** condition, not a
    fixed pressure -- which is exactly what section 4 above already gives
    for free, by construction, rather than needing a second, explicit BC.

.. note::
    **Still not done / explicit scope limits of this first version.**
    Haptotaxis is omitted entirely (unlike ``cube_iso_contraction``, which
    includes a smoothed haptotaxis flux toward the substrate density) --
    added complexity not requested here; a natural follow-up once this
    demo actually runs. The gel/pillar (kappa, shear modulus) pairs are
    reused as-is from the monophasic sibling (Suppl. Table 2) as the solid
    skeleton's own
    (drained) properties -- a simplification, not a fit to any
    poroelastic-specific modulus. ``permeability``/``viscosity_pa_s``/
    ``phi_c_init``/``phi_c_max``/``cellular_diffusion`` are reused directly
    from ``cube_iso_contraction`` as order-of-magnitude placeholders, not
    fit to this geometry or paper. ``prol_coeff`` is set from a ~24 h cell
    doubling time (:math:`r_0 = \ln(2) / T_{double}`), a physically
    reasonable placeholder for actively proliferating cells in culture, not
    a measured value for this specific system. None of this has been
    executed (no ``dolfin``/``dolfin_mech`` available in the sandbox this
    was written in) -- expect a first real run to surface issues, per this
    whole issue's established workflow.
"""

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import dolfin
import dolfin_mech

from fenicsoft import io, materials, operators
from fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig
from fenicsoft.materials.cell.active.aniso.law import Constitutive as ActiveMaterial
from fenicsoft.materials.cell.active.aniso.law import Parameters as ActiveParams
from fenicsoft.mesh_geometries import (
	GmshKeys,
	MeshOptions,
	MicrotissuePillarsGeometry,
	MicrotissuePillarsMarker,
	MicrotissuePillarsMeshGenerator,
	RefinementZone,
)
from fenicsoft.operators.hyper_elasticity.pk1 import HyperElasticity

# MPI setup.
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

_GEL_MARKERS: Tuple[MicrotissuePillarsMarker, ...] = (
	MicrotissuePillarsMarker.GEL_SIDE_LEFT,
	MicrotissuePillarsMarker.GEL_CORE,
	MicrotissuePillarsMarker.GEL_SIDE_RIGHT,
)
_PILLAR_MARKERS: Tuple[MicrotissuePillarsMarker, ...] = (
	MicrotissuePillarsMarker.PILLAR_SIDE_LEFT,
	MicrotissuePillarsMarker.PILLAR_CORE,
	MicrotissuePillarsMarker.PILLAR_SIDE_RIGHT,
)
_PILLAR_BASE_MARKERS: Tuple[MicrotissuePillarsMarker, ...] = (
	MicrotissuePillarsMarker.PILLAR_BASE_SIDE_LEFT,
	MicrotissuePillarsMarker.PILLAR_BASE_CORE,
	MicrotissuePillarsMarker.PILLAR_BASE_SIDE_RIGHT,
)
_PILLAR_LID_TOP_MARKERS: Tuple[MicrotissuePillarsMarker, ...] = (
	MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_LEFT,
	MicrotissuePillarsMarker.PILLAR_LID_TOP_CORE,
	MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_RIGHT,
)
"""Same four marker tuples as the monophasic sibling -- see its module docstring."""


@dataclass(slots=True, frozen=True)
class UserInputs:
	r"""Configuration parameters for the porous-gel Stage A (BMT, all-clamped) simulation.

	Only fields that differ in *meaning* from
	``demos.smooth_muscle_cells.monophasic_environment.microtissue_pillars.playground_biaxial.UserInputs``
	are documented in full here; geometry/mesh/passive-material/fiber/
	activation/remodeling fields are identical in name, value, and intent --
	see that module's own docstring for their full documentation.

	Attributes:
	    project_prefix (Path): Root directory for this (porous) simulation's outputs.
	    stem_name (str): Base filename for this simulation's output files.
	    stem_mesh_name (str): Base name for the generated mesh files.
	    regenerate_mesh (bool): If True, forces mesh regeneration.

	    side_length_x (float): See the monophasic sibling.
	    core_length_x (float): See the monophasic sibling.
	    width_y (float): See the monophasic sibling.
	    gel_thickness_z (float): See the monophasic sibling.
	    pillar_radius (float): See the monophasic sibling.
	    pillar_lid_radius (float): See the monophasic sibling.
	    lid_thickness (float): See the monophasic sibling.
	    pillar_height (float): See the monophasic sibling.
	    pillar_edge_margin (float): See the monophasic sibling.
	    mesh_min_size (float): See the monophasic sibling.
	    mesh_max_size (float): See the monophasic sibling.
	    mesh_refine_min_size (float): See the monophasic sibling.
	    mesh_refine_dist_min (float): See the monophasic sibling.
	    mesh_refine_dist_max (float): See the monophasic sibling.

	    displacement_family (str): Finite element family for the displacement subsol.
	    displacement_name (str): Name given to the displacement subsol.
	    displacement_degree (int): Polynomial degree for the displacement field (P2).
	    pressure_family (str): Finite element family for the liquid-pressure subsol.
	    pressure_name (str): Name given to the liquid-pressure subsol.
	    pressure_degree (int): Polynomial degree for :math:`p_l` (P1, one below
	        displacement -- Taylor-Hood-like pairing, matching
	        ``porous_hydrogel/cube_iso_contraction``).
	    cell_fraction_family (str): Finite element family for the (now solved)
	        cell-fraction subsol.
	    cell_fraction_name (str): Name given to the cell-fraction subsol.
	    cell_fraction_degree (int): Polynomial degree for :math:`\Phi_c` (P1).
	    foi_degree (int): Polynomial degree for the fields of interest.
	    quadrature_degree (int): Polynomial degree for the quadrature.

	    gel_kappa (float): See the monophasic sibling (reused as the solid
	        skeleton's own drained bulk modulus -- see the module docstring's
	        "Still not done" note).
	    gel_shear_modulus (float): See the monophasic sibling.
	    pillar_kappa (float): See the monophasic sibling.
	    pillar_shear_modulus (float): See the monophasic sibling.

	    permeability (float): Intrinsic gel permeability, in m^2 (placeholder,
	        reused from ``cube_iso_contraction``, not fit to this geometry).
	    viscosity_pa_s (float): Interstitial fluid dynamic viscosity, in Pa.s
	        (water, placeholder).
	    phi_c_init (float): Initial (reference-configuration) cell volume
	        fraction seeded throughout the gel before any proliferation runs.
	    phi_c_max (float): Steric saturation limit for the cell fraction,
	        entering both the diffusion/proliferation operators.
	    cellular_diffusion (float): Cell motility diffusion coefficient, in m^2/s.
	    prol_coeff (float): Baseline (unsuppressed) proliferation rate
	        :math:`r_0`, in 1/s -- see :func:`build_proliferation_gate_field`
	        for how it is spatially suppressed near the pillars.
	    cell_boundary_margin (float): Inset, in meters, from every outer edge
	        of the assembled 3-patch rectangle within which the proliferation
	        *gate* (not a volume fraction here, see section 5 of the module
	        docstring) is suppressed entirely. Same value/geometric role as
	        the monophasic sibling's own field of the same name.
	    cell_transition_eps (float): Transition width for that same gate.

	    fiber_family (str): See the monophasic sibling.
	    fiber_degree (int): See the monophasic sibling.
	    fiber_name (str): See the monophasic sibling.
	    fiber_initial_name (str): See the monophasic sibling.
	    fiber_random_seed (int): See the monophasic sibling.
	    fiber_projection_solver_type (str): See the monophasic sibling.
	    fiber_projection_preconditioner_type (str): See the monophasic sibling.

	    active_f_max (float): See the monophasic sibling.
	    active_lmbda_opt (float): See the monophasic sibling.
	    active_width (float): See the monophasic sibling.
	    activation_ini (float): See the monophasic sibling.
	    activation_fin (float): See the monophasic sibling.

	    gel_isochoric_name (str): See the monophasic sibling.
	    gel_volumetric_name (str): See the monophasic sibling.
	    active_material_name (str): See the monophasic sibling.
	    pillar_isochoric_name (str): See the monophasic sibling.
	    pillar_volumetric_name (str): See the monophasic sibling.

	    remodel_tau (float): See the monophasic sibling (same literature
	        grounding, unchanged).
	    remodel_threshold (float): See the monophasic sibling.

	    steps (Sequence[fenicsoft.io.Step]): Identical schedule to the
	        monophasic sibling (600 s ramp, then 172800 s / 2 day hold) --
	        "keep the same anisotropic case", per explicit user instruction.

	    qoi_disp_z_name (str): Name given to the core-top-center vertical displacement QOI.
	    qoi_fiber_remodel_trigger_name (str): Name given to the fiber-remodeling
	        callable-trigger QOI.
	    qoi_cellular_activation_name (str): Name given to the cellular-activation QOI.
	    qoi_pressure_name (str): Name given to the core-top-center liquid-pressure QOI.

	    solver_parameters (Dict[str, Any]): dolfin_mech Newton solver parameters
	        (three tolerances now, one per subsol: displacement, pressure, cell fraction).
	    integrator_parameters (Dict[str, Any]): dolfin_mech adaptive time-stepping parameters.

	    checkpoint_displacement_name (str): File stem (no ``.xdmf`` suffix) for
	        the converged displacement field's exact-restart checkpoint,
	        written by :func:`checkpoint_solution` into
	        ``simulation_paths.results_folder`` -- read back by
	        ``cut_to_core.py`` (via :func:`fenicsoft.io.read_function_checkpoint`)
	        to seed the Stage B (core-only) sibling, exactly mirroring the
	        monophasic sibling's own three-script pipeline (see
	        ``playground_uniaxial_release.py``'s module docstring).
	    checkpoint_fiber_name (str): File stem for the (possibly remodeled)
	        fiber orientation field's exact-restart checkpoint, written/read
	        the same way as ``checkpoint_displacement_name``.
	    checkpoint_pressure_name (str): File stem for the converged liquid
	        pressure subsol's exact-restart checkpoint -- unlike the
	        monophasic sibling, this demo has two additional poro subsols
	        (:math:`p_l`, :math:`\Phi_c`) that are genuine solved state, not
	        prescribed fields, and so must be checkpointed and transferred
	        exactly like displacement/fibers rather than simply rebuilt on the
	        cut submesh (see ``cut_to_core.py``'s module docstring).
	    checkpoint_cell_fraction_name (str): File stem for the converged cell
	        fraction subsol's exact-restart checkpoint, written/read the same
	        way as ``checkpoint_pressure_name``.
	"""

	project_prefix: Path = Path("./outputs_biaxial_porous")
	stem_name: str = "microtissue_biaxial_porous"
	stem_mesh_name: str = "microtissue_pillars_mesh"
	regenerate_mesh: bool = True

	# --- Exact-restart checkpoint file stems (see checkpoint_solution and
	# cut_to_core.py) ---
	checkpoint_displacement_name: str = "checkpoint_displacement"
	checkpoint_fiber_name: str = "checkpoint_fiber_orientation"
	checkpoint_pressure_name: str = "checkpoint_liquid_pressure"
	checkpoint_cell_fraction_name: str = "checkpoint_cell_fraction"

	# --- Geometry (identical to the monophasic sibling) ---
	side_length_x: float = 200e-6
	core_length_x: float = 475e-6
	width_y: float = 875e-6
	gel_thickness_z: float = 50e-6
	pillar_radius: float = 37.5e-6
	pillar_lid_radius: float = 62.5e-6
	lid_thickness: float = 10e-6
	pillar_height: float = 200e-6
	pillar_edge_margin: float = 110e-6
	mesh_min_size: float = lid_thickness / 2
	mesh_max_size: float = gel_thickness_z / 3
	mesh_refine_min_size: float = mesh_min_size
	mesh_refine_dist_min: float = 0.0
	mesh_refine_dist_max: float = pillar_lid_radius

	# --- Finite element setup ---
	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	displacement_degree: int = 2
	pressure_family: str = "CG"
	pressure_name: str = "liquid_pressure"
	pressure_degree: int = 1
	cell_fraction_family: str = "CG"
	cell_fraction_name: str = "cell_fraction"
	cell_fraction_degree: int = 1
	foi_degree: int = 0
	quadrature_degree: int = 4

	# --- Material parameters (Mostert et al. 2026, Supplementary Table 2) ---
	gel_kappa: float = 1417.0
	gel_shear_modulus: float = 1700.0
	pillar_kappa: float = 833.0e3
	pillar_shear_modulus: float = 385.0e3

	# --- Poroelastic / cellular parameters (placeholders, see module docstring) ---
	permeability: float = 1.8e-15
	viscosity_pa_s: float = 1e-3
	phi_c_init: float = 0.05
	phi_c_max: float = 0.15
	# 4e-3 mm^2/day (cube_iso_contraction's own value) converted to m^2/s.
	cellular_diffusion: float = (4e-3 * 1e-6) / 86400.0
	# r_0 = ln(2) / T_double, for a ~24 h doubling time (placeholder, see
	# module docstring) -- NOT a per-day rate like cube_iso_contraction's
	# prol_coeff, since this demo's whole time base is seconds.
	prol_coeff: float = math.log(2.0) / 86400.0

	# --- Proliferation gate (same geometric role as the monophasic
	# sibling's cell_boundary_margin/cell_transition_eps, but weighting a
	# [0, 1] proliferation-rate gate rather than phi_c itself -- see the
	# module docstring, section 5) ---
	cell_boundary_margin: float = pillar_edge_margin + pillar_lid_radius
	cell_transition_eps: float = 10e-6

	# --- Fiber orientation & cellular remodeling (identical to the
	# monophasic sibling) ---
	fiber_family: str = "DG"
	fiber_degree: int = 0
	fiber_name: str = "fiber_orientation"
	fiber_initial_name: str = "fiber_orientation_initial"
	fiber_random_seed: int = 42
	fiber_projection_solver_type: str = "cg"
	fiber_projection_preconditioner_type: str = "jacobi"

	active_f_max: float = 10e3
	active_lmbda_opt: float = 1.05
	active_width: float = 0.3
	activation_ini: float = 0.0
	activation_fin: float = 1.0

	# --- Constitutive-law component names (bookkeeping/debug labels) ---
	gel_isochoric_name: str = "gel_isochoric"
	gel_volumetric_name: str = "gel_volumetric"
	active_material_name: str = "gel_fibers"
	pillar_isochoric_name: str = "pillar_isochoric"
	pillar_volumetric_name: str = "pillar_volumetric"

	# 1 hour, in seconds -- same literature grounding as the monophasic sibling.
	remodel_tau: float = 3600.0
	remodel_threshold: float = 0.3

	# --- Loading: identical two-step schedule to the monophasic sibling,
	# including its hold-step init_dt/min_dt correction (see the monophasic
	# sibling's own UserInputs.steps docstring for the full post-mortem: a
	# real devcontainer run showed the original 1800.0/300.0 values let fiber
	# remodeling take a ~50%-magnitude reorientation jump in a single step,
	# diverging the very next Newton solve, and the failed step's retries
	# never undo that jump since f0 is a known field, not a subsol). ---
	steps: Sequence[io.Step] = field(
		default_factory=lambda: (
			io.Step(duration=30.0, init_dt=30.0, min_dt=5.0),  # step 0: 0% -> 100% ramp, 10 min
			io.Step(duration=100.0, init_dt=100.0, min_dt=30.0),  # step 1: 100% hold, 2 days
		)
	)

	# --- QOI names ---
	qoi_disp_z_name: str = "core_top_center_disp_z"
	qoi_fiber_remodel_trigger_name: str = "fiber_remodel_trigger"
	qoi_cellular_activation_name: str = "cellular_activation"
	qoi_pressure_name: str = "core_top_center_pressure"

	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6, 1e-6, 1e-6],
			"n_iter_max": 32,
		}
	)

	integrator_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 1.5,
			"decel_coeff": 1.5,
		}
	)

	@property
	def hydraulic_conductivity_scalar(self) -> float:
		r"""Effective hydraulic conductivity :math:`k = \text{permeability} / \text{viscosity}`, in m^4/(N.s)."""
		return self.permeability / self.viscosity_pa_s

	@property
	def hydraulic_conductivity_tensor(self) -> Any:
		r"""Isotropic hydraulic conductivity tensor :math:`\mathbf{K}_L = k \mathbf{I}`."""
		k = self.hydraulic_conductivity_scalar
		return dolfin.as_tensor([[k, 0, 0], [0, k, 0], [0, 0, k]])

	@property
	def core_top_center_point(self) -> Tuple[float, float, float]:
		"""The (x, y, z) point at the top-center of the CORE patch, used for QOI probes."""
		mid_x = self.side_length_x + self.core_length_x / 2.0
		return (mid_x, self.width_y / 2.0, self.gel_thickness_z)


def build_geometry(user_inputs: UserInputs) -> MicrotissuePillarsGeometry:
	"""Construct the pure-Python (gmsh-independent) microtissue geometry description.

	Equivalent to the monophasic sibling's own (private) ``_build_geometry``
	-- the geometry itself does not change between the monophasic and porous
	versions, only the physics solved on top of it. Kept public (unlike the
	monophasic sibling's version) because ``playground_uniaxial_release.py``
	needs it directly, to rebuild :class:`GelFreeSurface`/:class:`PillarInterior`
	for only the ``CORE`` patch's own pillars on the cut submesh.

	Args:
	    user_inputs (UserInputs): Simulation configuration.

	Returns:
	    MicrotissuePillarsGeometry: The geometry description (not yet meshed).
	"""
	return MicrotissuePillarsGeometry(
		side_length_x=user_inputs.side_length_x,
		core_length_x=user_inputs.core_length_x,
		width_y=user_inputs.width_y,
		gel_thickness_z=user_inputs.gel_thickness_z,
		pillar_radius=user_inputs.pillar_radius,
		pillar_lid_radius=user_inputs.pillar_lid_radius,
		lid_thickness=user_inputs.lid_thickness,
		pillar_height=user_inputs.pillar_height,
		pillar_edge_margin=user_inputs.pillar_edge_margin,
	)


def build_mesh(user_inputs: UserInputs) -> io.SimulationPaths:
	"""Build (or reuse) the 3-patch microtissue mesh.

	Identical mesh-generation settings to the monophasic sibling's own
	``build_mesh`` (same ``Mesh.Algorithm``/``Geometry.Tolerance``/Netgen-off
	fixes -- see that function's docstring and ``ISSUE_64_description.md``
	for the full diagnostic trail behind each one; not repeated here since
	none of it is specific to the porous physics added in this module).

	Args:
	    user_inputs (UserInputs): Simulation configuration.

	Returns:
	    fenicsoft.io.SimulationPaths: The resolved output/mesh/results paths.
	"""
	simulation_paths = io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	if not mesh_file_path.exists() or user_inputs.regenerate_mesh:
		geometry = build_geometry(user_inputs)

		refinements = [
			RefinementZone(
				marker=marker,
				min_size=user_inputs.mesh_refine_min_size,
				dist_min=user_inputs.mesh_refine_dist_min,
				dist_max=user_inputs.mesh_refine_dist_max,
			)
			for marker in _PILLAR_LID_TOP_MARKERS
		]

		mesh_options = MeshOptions(
			min_size=user_inputs.mesh_min_size,
			max_size=user_inputs.mesh_max_size,
			refinements=refinements,
			# See the monophasic sibling's build_mesh docstring / ISSUE_64_description.md
			# for why Mesh.OptimizeNetgen is left off and Mesh.Algorithm is forced
			# to MeshAdapt (1) on this geometry.
			extra_opts={
				GmshKeys.OPTIMIZE: 1,
				GmshKeys.SMOOTHING: 10,
				GmshKeys.GEOMETRY_TOLERANCE: 1e-6,
				GmshKeys.ALGORITHM_2D: 1,
			},
		)

		msh_file = None
		if rank == 0:
			begin_t = time.time()
			with MicrotissuePillarsMeshGenerator(geometry, mesh_options, simulation_paths.mesh_folder) as generator:
				msh_file = generator.generate(user_inputs.stem_mesh_name)
			io.convert_msh_to_xdmf(msh_file)
			logging.getLogger(__name__).info(f"Mesh creation completed in {time.time() - begin_t:.2f}s.")

		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	return simulation_paths


def build_fiber_field(mesh: dolfin.Mesh, user_inputs: UserInputs) -> Tuple[dolfin.Function, dolfin.Function]:
	r"""Build a fresh, in-plane-isotropic initial fiber orientation field on a DG0 space.

	Identical to the monophasic sibling's own ``build_fiber_field`` -- see
	that function's docstring (and
	:func:`fenicsoft.materials.orientation_factory_methods.from_random_planar_field`'s
	own docstring) for the full literature grounding and rationale. Repeated
	here only because this demo does not import the monophasic sibling as a
	module (unlike ``playground_uniaxial_release.py`` importing
	``playground_biaxial``, this is a structurally different -- poroelastic
	-- problem, not a later stage of the same one, so it is kept
	self-contained per this project's own convention for sibling demos, e.g.
	``porous_hydrogel/cube_iso_contraction`` vs.
	``monophasic_environment/rectangle_iso_contracted``).

	Args:
	    mesh (dolfin.Mesh): The full Stage A mesh.
	    user_inputs (UserInputs): Configuration dataclass with the fiber
	        field's family/degree/name and random seed.

	Returns:
	    Tuple[dolfin.Function, dolfin.Function]: ``(f0, f0_initial)``.
	"""
	f0_expr = materials.fiber_orientation.from_random_planar_field(mesh, seed=user_inputs.fiber_random_seed)

	fiber_space = dolfin.VectorFunctionSpace(mesh, user_inputs.fiber_family, user_inputs.fiber_degree)
	f0: dolfin.Function = dolfin.project(  # type: ignore
		f0_expr,
		fiber_space,
		solver_type=user_inputs.fiber_projection_solver_type,
		preconditioner_type=user_inputs.fiber_projection_preconditioner_type,
	)
	f0.rename(user_inputs.fiber_name, user_inputs.fiber_name)

	f0_initial = dolfin.Function(fiber_space)
	f0_initial.assign(f0)
	f0_initial.rename(user_inputs.fiber_initial_name, user_inputs.fiber_initial_name)

	return f0, f0_initial


def build_proliferation_gate_field(mesh: dolfin.Mesh, user_inputs: UserInputs) -> dolfin.Function:
	r"""Build the spatial proliferation-rate gate :math:`g(\mathbf{x}) \in [0, 1]`.

	Reuses
	:func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_rectangle_interior`
	with ``max_val=1.0`` -- i.e. a pure weight, not a volume fraction --
	saturating to 1 deep within a shrunken interior rectangle (inset by
	:attr:`UserInputs.cell_boundary_margin` from every outer edge of the
	assembled 3-patch footprint, exactly as the monophasic sibling's own
	:math:`\phi_c(\mathbf{x})` profile) and falling to :math:`\approx 0`
	near every outer edge -- where all 12 pillars sit (see the monophasic
	sibling's module docstring, section 1) -- rather than only in small
	disks around each individual pillar axis. Implements "cells do not
	proliferate around the pillars, but in the central region" (explicit
	user instruction): the actual source term used by
	:func:`set_weak_form_and_bcs` is ``user_inputs.prol_coeff * gate``, not
	a bare constant rate.

	Args:
	    mesh (dolfin.Mesh): The computational domain mesh.
	    user_inputs (UserInputs): Configuration dataclass with the gate's
	        geometry parameters and the assembled footprint's own dimensions.

	Returns:
	    dolfin.Function: The interpolated gate field, with values strictly
	    within :math:`[0, 1]`.
	"""
	geometry = build_geometry(user_inputs)
	m = user_inputs.cell_boundary_margin
	lx = geometry.total_length_x
	w = user_inputs.width_y

	gate = materials.cell_fraction.from_distance_to_rectangle_interior(
		mesh,
		x_bounds=(m, lx - m),
		y_bounds=(m, w - m),
		max_val=1.0,
		transition_eps=user_inputs.cell_transition_eps,
	)
	gate.rename("proliferation_gate", "proliferation_gate")
	return gate


class GelFreeSurface(dolfin.SubDomain):
	"""The gel's own free (bathed-in-medium, or freshly cut) exterior surface.

	Top face (:math:`z = T`) minus every retained pillar's *lid* footprint
	(radius ``lid_radius``, since the lid sits flush with the gel's top --
	see ``fenicsoft.mesh_geometries.microtissue_pillars``'s own docstring),
	bottom face (:math:`z = 0`) minus every retained pillar's (narrower)
	*shaft* footprint (radius ``shaft_radius``, since only the shaft -- not
	the lid -- crosses the gel's own bottom face), and the four in-plane
	boundary walls given by ``x_bounds``/``y_bounds`` (no pillar exclusion
	needed there: every pillar sits strictly inside
	:attr:`~MicrotissuePillarsGeometry.pillar_edge_margin` of an edge,
	confirmed by that class's own geometric-consistency validation, so
	pillars never reach the outer perimeter). Used, with
	``method="topological"`` (the default for a genuine ``on_boundary``
	test), for the :math:`p_l = 0` boundary condition -- see the module
	docstring's note on why this is the physically appropriate choice here.

	Deliberately parameterized over an explicit ``pillar_centers``/bounds
	list rather than a full :class:`MicrotissuePillarsGeometry`: this same
	class is reused, unchanged, by the Stage B (core-only, post-cut) sibling
	demo with a *different* (smaller) pillar list and a *different* in-plane
	extent (the ``CORE`` patch's own footprint, not the full 3-patch one) --
	see ``playground_uniaxial_release.py``'s own module docstring.
	"""

	def __init__(
		self,
		pillar_centers: Sequence[Tuple[float, float]],
		lid_radius: float,
		shaft_radius: float,
		gel_top_z: float,
		x_bounds: Tuple[float, float],
		y_bounds: Tuple[float, float],
		tol: float = 1e-9,
	) -> None:
		"""Cache the pillar centers/radii and footprint bounds needed by ``inside``.

		Args:
			pillar_centers (Sequence[Tuple[float, float]]): The :math:`(x, y)`
				center of every pillar whose lid/shaft footprint should be
				excluded from the top/bottom free-surface faces -- the full
				12-pillar list for Stage A, or only the retained patch's own
				pillars for a cut submesh.
			lid_radius (float): Pillar lid radius, excluded from the top face.
			shaft_radius (float): Pillar shaft radius, excluded from the
				bottom face.
			gel_top_z (float): The gel's own top-face :math:`z` coordinate
				(its bottom face is always assumed to be at :math:`z = 0`).
			x_bounds (Tuple[float, float]): The :math:`(x_{min}, x_{max})`
				extent of the mesh's own in-plane footprint -- the full
				assembled rectangle's bounds for Stage A, or the ``CORE``
				patch's own (narrower) bounds for a cut submesh, where the
				newly-exposed faces at ``x_bounds`` are genuine new free/cut
				surfaces (see ``playground_uniaxial_release.py``'s module
				docstring).
			y_bounds (Tuple[float, float]): The :math:`(y_{min}, y_{max})`
				extent of the mesh's own in-plane footprint.
			tol (float): Absolute tolerance for the coordinate comparisons.
		"""
		super().__init__()
		self._centers = list(pillar_centers)
		self._lid_radius = lid_radius
		self._shaft_radius = shaft_radius
		self._gel_top_z = gel_top_z
		self._x_bounds = x_bounds
		self._y_bounds = y_bounds
		self._tol = tol

	def _clear_of_every_pillar(self, x0: float, x1: float, radius: float) -> bool:
		"""Whether ``(x0, x1)`` lies outside every pillar's footprint of the given ``radius``."""
		for cx, cy in self._centers:
			if (x0 - cx) ** 2 + (x1 - cy) ** 2 < radius**2:
				return False
		return True

	def inside(self, x: Any, on_boundary: bool) -> bool:  # noqa: D102 -- dolfin.SubDomain's own signature
		if not on_boundary:
			return False
		tol = self._tol
		if abs(x[2] - self._gel_top_z) < tol:
			return self._clear_of_every_pillar(x[0], x[1], self._lid_radius)
		if abs(x[2] - 0.0) < tol:
			return self._clear_of_every_pillar(x[0], x[1], self._shaft_radius)
		x_min, x_max = self._x_bounds
		y_min, y_max = self._y_bounds
		if abs(x[0] - x_min) < tol or abs(x[0] - x_max) < tol:
			return True
		if abs(x[1] - y_min) < tol or abs(x[1] - y_max) < tol:
			return True
		return False


class PillarInterior(dolfin.SubDomain):
	r"""Points within a given set of pillars' own (in-plane) footprint, at any :math:`z`.

	Used, with ``method="pointwise"``, to pin the otherwise-unconstrained
	:math:`p_l`/:math:`\Phi_c` degrees of freedom strictly inside the
	pillars -- see the module docstring, section 4, for why this
	regularization is needed and why a single (the larger, lid) radius is
	used at every :math:`z` as a documented simplification. Parameterized
	the same way as :class:`GelFreeSurface`, for the same Stage
	A/Stage-B-reuse reason (see that class's own docstring).
	"""

	def __init__(self, pillar_centers: Sequence[Tuple[float, float]], radius: float) -> None:
		"""Cache the pillar centers/radius needed by ``inside``.

		Args:
			pillar_centers (Sequence[Tuple[float, float]]): The :math:`(x, y)`
				center of every pillar to pin -- the full 12-pillar list for
				Stage A, or only the retained patch's own pillars for a cut
				submesh.
			radius (float): The (in-plane) pinning radius around each center.
		"""
		super().__init__()
		self._centers = list(pillar_centers)
		self._radius = radius

	def inside(self, x: Any, on_boundary: bool) -> bool:  # noqa: D102 -- dolfin.SubDomain's own signature
		for cx, cy in self._centers:
			if (x[0] - cx) ** 2 + (x[1] - cy) ** 2 <= self._radius**2:
				return True
		return False


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initialize the poromechanical problem: 3 subsols, function spaces, and steps.

	Unlike the monophasic sibling's single ``displacement_subsol``, this
	problem has three sub-solutions -- displacement (P2, everywhere),
	liquid pressure and cell fraction (both P1, over the whole mesh but only
	physically meaningful in the gel, see the module docstring, section 4).

	Args:
	    mesh (dolfin.Mesh): The computational domain mesh.
	    domains_mf (dolfin.MeshFunction): Subdomain (volume) markers.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    points_mf (dolfin.MeshFunction): Point markers (unused here).
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem container, with
	    the two load steps built up front and the *known* (non-subsol)
	    ``f0``/``f0_initial``/``proliferation_gate`` fields attached.
	"""
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)
	problem.pl_subsol = problem.add_scalar_subsol(
		name=user_inputs.pressure_name,
		family=user_inputs.pressure_family,
		degree=user_inputs.pressure_degree,
		init_val=0.0,
	)
	problem.phic_subsol = problem.add_scalar_subsol(
		name=user_inputs.cell_fraction_name,
		family=user_inputs.cell_fraction_family,
		degree=user_inputs.cell_fraction_degree,
		init_val=user_inputs.phi_c_init,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)

	# Two dolfin_mech load steps, identical schedule to the monophasic
	# sibling -- see UserInputs.steps docstring.
	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	# "Known" (not solved) fields, mirroring the monophasic sibling's own
	# known-field idiom.
	problem.f0, problem.f0_initial = build_fiber_field(mesh, user_inputs)
	problem.proliferation_gate = build_proliferation_gate_field(mesh, user_inputs)

	return problem


def build_materials(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	activation_configs: Optional[Sequence[Any]] = None,
) -> Tuple[
	materials.CompositeConstitutiveLaw,
	materials.CompositeConstitutiveLaw,
	ActiveMaterial,
]:
	r"""Build the gel and pillar hyperelastic constitutive laws.

	Identical to the monophasic sibling's own ``build_materials``, with one
	change: the anisotropic active material's ``phi_c`` weight is the
	**solved**, current (Eulerian) cell fraction
	``problem.phic_subsol.subfunc / problem.kinematics.J`` -- the reference
	-configuration subsol pulled forward to the current configuration --
	rather than a prescribed field. See the module docstring, section 3.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem providing the
	        shared kinematics, step bookkeeping, and known fields
	        (``problem.f0``) the gel's active material is built from.
	    user_inputs (UserInputs): Configuration dataclass.
	    activation_configs (Optional[Sequence[Any]]): Override for the
	        activation schedule (see the monophasic sibling's own
	        ``build_materials`` docstring for the full rationale). Defaults
	        to the same two-step ramp/hold schedule.

	Returns:
	    Tuple[materials.CompositeConstitutiveLaw, materials.CompositeConstitutiveLaw,
	    ActiveMaterial]: ``(gel_material, pillar_material, active_material)``.
	"""
	gel_iso_params = materials.iso.neo_hooke.Parameters.from_shear_modulus(mu=user_inputs.gel_shear_modulus)
	gel_vol_params = materials.volumetric.VolumetricPenaltyParameters(kappa=user_inputs.gel_kappa)
	passive_gel_material = materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=gel_iso_params, name=user_inputs.gel_isochoric_name
	) + materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=gel_vol_params, name=user_inputs.gel_volumetric_name
	)

	if activation_configs is None:
		activation_configs = [
			ActivePowerConfig.ramp(k_step=0, ini=user_inputs.activation_ini, fin=user_inputs.activation_fin),
			ActivePowerConfig.constant(k_step=1, value=user_inputs.activation_fin),
		]

	# Eulerian (current) cell fraction, pulled forward from the solved,
	# reference-configuration Phi_c subsol -- see this function's own
	# docstring for why this differs from the monophasic sibling.
	phi_c_eulerian = problem.phic_subsol.subfunc / problem.kinematics.J

	active_params = ActiveParams(
		phi_c=phi_c_eulerian,
		f0=problem.f0,
		f_max=user_inputs.active_f_max,
		activation_configs=activation_configs,
		simulation_steps=problem.steps,
		use_force_length=True,
		lmbda_opt=user_inputs.active_lmbda_opt,
		W=user_inputs.active_width,
	)
	active_material = ActiveMaterial(problem.kinematics, active_params, name=user_inputs.active_material_name)

	gel_material = passive_gel_material + active_material

	pillar_iso_params = materials.iso.neo_hooke.Parameters.from_shear_modulus(mu=user_inputs.pillar_shear_modulus)
	pillar_vol_params = materials.volumetric.VolumetricPenaltyParameters(kappa=user_inputs.pillar_kappa)
	pillar_material = materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=pillar_iso_params, name=user_inputs.pillar_isochoric_name
	) + materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=pillar_vol_params, name=user_inputs.pillar_volumetric_name
	)

	return gel_material, pillar_material, active_material


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Assemble the poromechanical weak form and every boundary condition/pin.

	See the module docstring for the full governing equations (section 1),
	boundary conditions (section 2), and the domain-restriction mechanism
	(section 4) this function implements.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    boundaries_mf (dolfin.MeshFunction): Facet markers (unused directly --
	        kept for signature parity with the monophasic sibling; the
	        hydraulic BC here is geometric, see :class:`GelFreeSurface`).
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: The fully configured problem.
	"""
	gel_material, pillar_material, active_material = build_materials(problem, user_inputs)
	geometry = build_geometry(user_inputs)
	all_pillar_centers = [(x, y) for x, y, _ in geometry.pillar_centers()]

	gel_free_surface = GelFreeSurface(
		pillar_centers=all_pillar_centers,
		lid_radius=geometry.pillar_lid_radius,
		shaft_radius=geometry.pillar_radius,
		gel_top_z=geometry.gel_thickness_z,
		x_bounds=(0.0, geometry.total_length_x),
		y_bounds=(0.0, geometry.width_y),
	)
	pillar_interior = PillarInterior(pillar_centers=all_pillar_centers, radius=geometry.pillar_lid_radius)

	conductivity = user_inputs.hydraulic_conductivity_tensor
	proliferation_rate = user_inputs.prol_coeff * problem.proliferation_gate

	for step_idx in range(len(problem.steps)):
		# --- Momentum balance: everywhere (gel + pillars), mirroring the
		# monophasic sibling's own per-(marker, step) HyperElasticity wiring. ---
		for marker in _GEL_MARKERS:
			problem.add_operator(
				HyperElasticity(
					disp=problem.displacement_subsol.subfunc,
					disp_test=problem.displacement_subsol.dsubtest,
					material=gel_material,
					measure=problem.dV(int(marker)),
					k_step=step_idx,
				),
				k_step=step_idx,
			)
		for marker in _PILLAR_MARKERS:
			problem.add_operator(
				HyperElasticity(
					disp=problem.displacement_subsol.subfunc,
					disp_test=problem.displacement_subsol.dsubtest,
					material=pillar_material,
					measure=problem.dV(int(marker)),
					k_step=step_idx,
				),
				k_step=step_idx,
			)

		# --- Poro physics: gel markers ONLY (see module docstring, section 4). ---
		for marker in _GEL_MARKERS:
			gel_dv = problem.dV(int(marker))

			problem.add_operator(
				operators.fluid_stress.triphasic.pk1.FluidStress(
					kinematics=problem.kinematics,
					function=problem.pl_subsol.subfunc,
					phi_c=problem.phic_subsol.subfunc,
					test=problem.displacement_subsol.dsubtest,
					measure=gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				operators.DarcyGradient(
					function=problem.pl_subsol.subfunc,
					test=problem.pl_subsol.dsubtest,
					conductivity=conductivity,
					dx=gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				operators.ChangeRate(
					function=problem.kinematics.J,
					function_old=problem.kinematics.J_old,
					test=problem.pl_subsol.dsubtest,
					dx=gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				operators.ChangeRate(
					function=problem.phic_subsol.subfunc,
					function_old=problem.phic_subsol.func_old,
					test=problem.phic_subsol.dsubtest,
					dx=gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				operators.cell.IsotropicDiffusion(
					problem.phic_subsol.subfunc,
					problem,
					user_inputs.cellular_diffusion,
					problem.phic_subsol.dsubtest,
					gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				operators.cell.SaturatedProliferation(
					problem.phic_subsol.subfunc,
					proliferation_rate,
					user_inputs.phi_c_max,
					problem.phic_subsol.dsubtest,
					gel_dv,
				),
				k_step=step_idx,
			)

		# --- Mechanical BC: every pillar base clamped (identical to the
		# monophasic sibling). ---
		for marker in _PILLAR_BASE_MARKERS:
			problem.add_constraint(
				V=problem.displacement_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=int(marker),
				val=[0.0, 0.0, 0.0],
				k_step=step_idx,
			)

		# --- Hydraulic BC: p_l = 0 on the gel's own free surface (see the
		# module docstring's note on why this is the right choice here). ---
		problem.add_constraint(
			V=problem.pl_subsol.fs,
			sub_domain=gel_free_surface,
			val=0.0,
			k_step=step_idx,
		)

		# --- Regularizing pins: p_l = Phi_c = 0 strictly inside the pillar
		# footprint (see module docstring, section 4). ---
		problem.add_constraint(
			V=problem.pl_subsol.fs,
			sub_domain=pillar_interior,
			val=0.0,
			method="pointwise",
			k_step=step_idx,
		)
		problem.add_constraint(
			V=problem.phic_subsol.fs,
			sub_domain=pillar_interior,
			val=0.0,
			method="pointwise",
			k_step=step_idx,
		)

	# Fiber remodeling -- identical wiring to the monophasic sibling.
	remodeler = materials.fiber_orientation.RemodelTriggerStrain(
		f0_target=problem.f0,
		kinematics=problem.kinematics,
		tau=user_inputs.remodel_tau,
		active_material=active_material,
		remodel_threshold=user_inputs.remodel_threshold,
		initial_dt=user_inputs.steps[0].init_dt,
	)
	problem.add_qoi(
		name=user_inputs.qoi_fiber_remodel_trigger_name,
		expr=remodeler,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	def _current_cellular_activation(_: float) -> float:
		"""Direct-QOI probe: report ``active_material``'s current activation level."""
		return active_material.current_activation

	problem.add_qoi(
		name=user_inputs.qoi_cellular_activation_name,
		expr=_current_cellular_activation,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	# Proactive fix (see checkpoint_solution's own warning above for the full
	# post-mortem): subfunc is a UFL split view with 3 subsols, so
	# .set_allow_extrapolation() would raise AttributeError; subsol.func is
	# the genuine, standalone, no-lag Function to use instead.
	problem.displacement_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=problem.displacement_subsol.func[2],
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)
	problem.pl_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_pressure_name,
		expr=problem.pl_subsol.func,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)
	problem.add_foi(name=user_inputs.fiber_name, expr=problem.f0, fs=problem.vfoi_fs, update_type="project")
	problem.add_foi(
		name=user_inputs.fiber_initial_name, expr=problem.f0_initial, fs=problem.vfoi_fs, update_type="project"
	)
	problem.add_foi(
		name="proliferation_gate", expr=problem.proliferation_gate, fs=problem.sfoi_fs, update_type="project"
	)

	return problem


def solve_problem(
	problem: dolfin_mech.problems.Problem, simulation_paths: io.SimulationPaths, user_inputs: UserInputs
) -> bool:
	"""Run the Newton-Raphson solve with adaptive time stepping.

	Identical to the monophasic sibling's own ``solve_problem``.

	Args:
	    problem (dolfin_mech.problems.Problem): The fully configured problem.
	    simulation_paths (fenicsoft.io.SimulationPaths): Output path bundle.
	    user_inputs (UserInputs): Configuration dataclass with solver settings.

	Returns:
	    bool: True if the integrator reached completion successfully.
	"""
	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(problem=problem, parameters=user_inputs.solver_parameters),
		parameters=user_inputs.integrator_parameters,
		print_out=str(simulation_paths.outputs_base_name),  # type: ignore
		print_sta=str(simulation_paths.outputs_base_name),  # type: ignore
		write_qois=str(simulation_paths.results_base_name),  # type: ignore
		write_sol=str(simulation_paths.results_base_name),  # type: ignore
	)

	begin_t = time.time()
	success = integrator.integrate()
	comm.Barrier()
	elapsed_s = time.time() - begin_t

	if rank == 0:
		hours, remainder = divmod(int(elapsed_s), 3600)
		minutes, seconds = divmod(remainder, 60)
		logging.getLogger(__name__).info(
			f"Solve wall-clock time: {hours:02d}h{minutes:02d}m{seconds:02d}s ({elapsed_s:.1f}s total, "
			f"success={success})."
		)

	return success


def checkpoint_solution(
	problem: dolfin_mech.problems.Problem,
	simulation_paths: io.SimulationPaths,
	user_inputs: UserInputs,
) -> None:
	r"""Write the converged displacement, fiber, pressure, and cell-fraction fields as checkpoints.

	This is the piece of state ``cut_to_core.py`` needs to perform the
	Stage A -> Stage B mesh cut without ever running ``dolfin.SubMesh`` under
	MPI (see that script's module docstring for the full rationale, shared
	with the monophasic sibling). Unlike the monophasic sibling's
	:func:`playground_biaxial.checkpoint_solution` (two fields), this poro
	demo has two additional genuinely-solved subsols
	(:math:`p_l`, :math:`\Phi_c`) that must be checkpointed the same way --
	see :attr:`UserInputs.checkpoint_pressure_name`'s docstring.

	Writes four files into ``simulation_paths.results_folder``:
	``<checkpoint_displacement_name>.xdmf`` (:math:`\mathbf{u}_s`),
	``<checkpoint_fiber_name>.xdmf`` (the converged, possibly remodeled
	:math:`\mathbf{f}_0`), ``<checkpoint_pressure_name>.xdmf`` (:math:`p_l`),
	and ``<checkpoint_cell_fraction_name>.xdmf`` (:math:`\Phi_c`).

	Args:
	    problem (dolfin_mech.problems.Problem): The converged Stage A problem.
	    simulation_paths (fenicsoft.io.SimulationPaths): Stage A's own output
	        path bundle (from :func:`build_mesh`).
	    user_inputs (UserInputs): Configuration dataclass with the checkpoint
	        file stems and field names.

	.. warning::
	    **Proactive fix, ported from the monophasic theta sibling's own
	    real-run post-mortem** (see
	    ``monophasic_environment/microtissue_pillars_theta/playground_biaxial_theta.py``'s
	    ``checkpoint_solution``/``DESIGN.md`` section 9 for the full three-attempt
	    history). With **three** subsols packed into one mixed ``dolfin_mech``
	    solution space (``displacement_subsol``, ``pl_subsol``, ``phic_subsol``),
	    ``subsol.subfunc`` is a UFL *split view* (``dolfin.split()``-style), not a
	    standalone ``dolfin.Function`` -- ``io.write_function_checkpoint`` calls
	    ``.rename()``, which only exists on a genuine ``Function``. This demo had
	    never actually been run for real yet, so this bug was latent, not yet hit
	    -- caught by inspecting ``dolfin_mech.problems.Problem.set_solution_functions``
	    directly rather than waiting for the same crash to resurface here.

	    ``subsol.func_old`` (also a genuine ``Function``) is *not* the right
	    substitute either: real-run data from the theta sibling proved it lags
	    exactly one converged step behind. The correct attribute is
	    ``subsol.func`` -- a *third*, separate, standalone ``Function`` per
	    subsol that ``dolfin_mech`` already refreshes to the current converged
	    step with no lag (see that same post-mortem). Used here directly (no new
	    JIT compile either way).
	"""
	io.write_function_checkpoint(
		problem.displacement_subsol.func,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_displacement_name}.xdmf",
		name=user_inputs.displacement_name,
	)
	io.write_function_checkpoint(
		problem.f0,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_fiber_name}.xdmf",
		name=user_inputs.fiber_name,
	)
	io.write_function_checkpoint(
		problem.pl_subsol.func,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_pressure_name}.xdmf",
		name=user_inputs.pressure_name,
	)
	io.write_function_checkpoint(
		problem.phic_subsol.func,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_cell_fraction_name}.xdmf",
		name=user_inputs.cell_fraction_name,
	)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Run the porous-gel Stage A (BMT, all-clamped) microtissue simulation.

	Args:
	    user_inputs (UserInputs): Simulation configuration. Defaults to a
	        standard :class:`UserInputs` instance.

	Returns:
	    bool: True if the simulation converged successfully.
	"""
	simulation_paths = build_mesh(user_inputs)
	mesh, domains_mf, boundaries_mf, points_mf = io.load_mesh_data(
		simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	)

	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)
	problem = set_weak_form_and_bcs(problem, boundaries_mf, user_inputs)

	success = solve_problem(problem, simulation_paths, user_inputs)
	assert success, "Porous Stage A (biaxial clamp) integration failed. Aborting."

	checkpoint_solution(problem, simulation_paths, user_inputs)

	if rank == 0:
		logging.getLogger(__name__).info("Porous Stage A (BMT, all pillars clamped) simulation finished successfully.")

	return success


if __name__ == "__main__":
	io.configure_logging(rank)

	sim_success = main()

	# Force quit since for large sims tends to get stuck deadlock for longer
	# sims. Needs this to come back to terminal (same convention as the
	# monophasic sibling).
	import os
	import sys

	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		sys.exit(1)

	os._exit(0)
