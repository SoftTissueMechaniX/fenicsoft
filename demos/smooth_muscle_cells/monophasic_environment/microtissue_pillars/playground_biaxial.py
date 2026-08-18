r"""Stage A of the Mostert et al. (2026) microtissue reproduction: biaxial clamp (BMT).

Reproduces the "biaxially constrained microtissue" (BMT) configuration of
Mostert, D. et al. (2026), *Restoration of structural organization in
engineered cardiac microtissues is promoted by cardiomyocyte beating*, Commun
Biol, https://doi.org/10.1038/s42003-026-10121-2 — the full 3-patch gel slab
(:class:`fenicsoft.mesh_geometries.MicrotissuePillarsGeometry`) with all
twelve supporting micropillars clamped at their base, i.e. every side of the
tissue mechanically restrained.

1. Scope: monophasic mechanics, with cellular fibers and remodeling
---------------------------------------------------------------------
This is the *monophasic* environment mentioned in ``ISSUE_64_description.md``:
the only *solved* unknown is the solid displacement :math:`\mathbf{u}_s` —
there is still no interstitial pressure :math:`p_l`, and the cellular volume
fraction :math:`\phi_c` is a *prescribed*, spatially varying field (built by
:func:`build_cell_fraction_field`) rather than a solved PDE field (both
remain deferred to the triphasic follow-up; see
:class:`fenicsoft.materials.cell.active.aniso.law.Parameters`'s ``phi_c``
type annotation, which explicitly allows a plain ``dolfin.Function``).

Within that constraint, this demo *does* include the paper's actual cellular
physics: each gel patch carries an anisotropic Hill-type active fiber term
(:mod:`fenicsoft.materials.cell.active.aniso`) on top of the passive
isotropic matrix, driven by a fiber orientation field :math:`\mathbf{f}_0`
that dynamically **remodels** during the solve via
:class:`fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`
(see section 3 below). The pillars remain purely passive PDMS supports —
no fibers, no cells, :math:`\mathbf{u}_s` only — exactly as originally
scoped.

See the module docstring of ``fenicsoft.mesh_geometries.microtissue_pillars``
for the domain layout this demo consumes.

Every gel sub-volume shares the same passive matrix and the same composite
(passive + active) material; the pillars are a distinct, much stiffer,
purely passive material. Cellular contraction is **not** restricted to a
geometric subset of the gel: instead, the cellular volume fraction
:math:`\phi_c` entering the active term (section 3) is a smooth function of
position that is small near every pillar and saturates to its bulk value
away from them, so the same active material operates over the *whole* gel
volume with a spatially varying "how many cells are actually here" weight,
rather than a hard on/off geometric switch (see the note in
``fenicsoft.mesh_geometries.microtissue_pillars``'s module docstring,
section 2, for why a hard geometric buffer was tried first and dropped).
Everything is split by the physical-group tags from
:class:`fenicsoft.mesh_geometries.MicrotissuePillarsMarker`, each restricted
via a genuine subdomain-tagged UFL measure ``problem.dV(TAG)`` (confirmed
against the actual ``dolfin_mech.problems.Problem.set_measures`` source):

* **Gel** (``GEL_SIDE_LEFT`` + ``GEL_CORE`` + ``GEL_SIDE_RIGHT``): a soft,
  compressible Neo-Hookean isotropic matrix, parametrized directly from the
  bulk/shear moduli reported in the paper's Supplementary Table 2
  (:attr:`UserInputs.gel_kappa`, :attr:`UserInputs.gel_shear_modulus`) via
  :meth:`fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus` and
  :class:`fenicsoft.materials.volumetric.VolumetricPenaltyParameters`,
  **plus** the active fiber term described in section 3.
* **Pillars** (``PILLAR_SIDE_LEFT`` + ``PILLAR_CORE`` + ``PILLAR_SIDE_RIGHT``):
  the same isochoric + volumetric constitutive form, but with the PDMS
  moduli from the same table (:attr:`UserInputs.pillar_kappa`,
  :attr:`UserInputs.pillar_shear_modulus`), roughly 500x stiffer than the gel
  — stiff enough to act as an effectively rigid support without requiring a
  genuine kinematic rigid-body constraint. Each pillar is a genuine
  through-hole in the gel (see
  ``fenicsoft.mesh_geometries.microtissue_pillars``'s module docstring,
  section 2): no cells and no gel material occupy its volume.

Each material is assigned via one :class:`
fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity` operator per
physical-group tag (three gel operators, three pillar-group operators)
rather than a single combined operator per material — mirroring
dolfin_mech's own multi-material convention
(``ProblemHyperElasticity.add_elasticity_operators`` iterates one
``subdomain_id`` at a time) instead of relying on an unverified UFL
measure-addition shortcut.

2. Boundary conditions and loading
--------------------------------------
**Dirichlet:** :math:`\mathbf{u}_s = \mathbf{0}` on all twelve pillar bases
(``PILLAR_BASE_SIDE_LEFT``, ``PILLAR_BASE_CORE``, ``PILLAR_BASE_SIDE_RIGHT``,
four pillars per group)
— the "all sides clamped" biaxial configuration.

**Loading:** there is no external Neumann load. The only driving mechanism
is the active fiber material's own contraction (section 3), scheduled over
**two** dolfin_mech load steps (:attr:`UserInputs.steps`), now in real
physical seconds rather than an abstract pseudo-time count: step 0 ramps
activation from :attr:`UserInputs.activation_ini` to
:attr:`UserInputs.activation_fin` over 600 s (10 minutes); step 1 then holds
activation constant at :attr:`UserInputs.activation_fin` for 85800 s, so
steps 0+1 total exactly 86400 s (**24 h**) -- the manuscript's own reported
"remodeling step of 24h under biaxial constraints" (Supplementary Methods),
giving fiber remodeling (section 3) the *same* physical window the paper
itself uses, rather than an arbitrarily chosen multiple of
:attr:`UserInputs.remodel_tau` (~24 characteristic times at
:attr:`UserInputs.remodel_tau` = 1 h). The
resulting internal contractile stress in the cell zone, reacted against the
clamped pillar bases, produces the pillar deflection -- this is what the
paper's cells actually do, replacing an earlier placeholder surface pressure
load on the gel's top face (removed along with the now-untagged ``GEL_TOP``
marker, see ``fenicsoft.mesh_geometries.microtissue_pillars``'s module
docstring, section 4).

3. Cellular fibers, active stress and remodeling
--------------------------------------------------
Every gel operator uses a composite material: the passive isotropic law
from section 1, plus an anisotropic Hill-type active stress term
(:class:`fenicsoft.materials.cell.active.aniso.law.Constitutive`) built from

* :func:`build_cell_fraction_field` — the cellular volume fraction
  :math:`\phi_c(\mathbf{x})`, a spatially varying ``dolfin.Function`` built
  by :func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_rectangle_interior`:
  a smoothed step, saturating to :attr:`UserInputs.cell_fraction_max` deep
  within a shrunken interior rectangle (inset by
  :attr:`UserInputs.cell_boundary_margin` from every outer edge of the
  assembled 3-patch footprint) and falling to :math:`\approx 0` near *every*
  outer edge at once, with the transition's sharpness set by
  :attr:`UserInputs.cell_transition_eps` -- mirroring the smoothed flat-top
  :math:`\phi_c(z)` pattern already used in ``demos/.../hill_cylinder_remodelling``,
  generalized from a 1D (:math:`z`) profile to an in-plane
  distance-to-rectangle-boundary profile. Since all 12 pillars sit within
  :attr:`UserInputs.pillar_edge_margin` of an outer edge (see
  ``fenicsoft.mesh_geometries.microtissue_pillars``'s module docstring,
  section 1), this suppresses cells along the tissue's entire clamped
  perimeter, not merely in small disks around each individual pillar (an
  earlier, corrected version of this profile used
  :func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_points`
  on the geometry's own
  :meth:`~fenicsoft.mesh_geometries.microtissue_pillars.MicrotissuePillarsGeometry.pillar_centers`
  for exactly that, which a render then showed populating almost the whole
  gel except those small disks -- not the tissue's actual central region).
  This single field is shared by all three gel operators;
* :func:`build_fiber_field` — an initial fiber orientation field
  :math:`\mathbf{f}_0`, built as a genuine ``dolfin.Function`` on a DG0
  vector space (one unit vector per cell) via
  :func:`fenicsoft.materials.orientation_factory_methods.from_random_planar_field`,
  in-plane-isotropic (see that function's docstring for the maths and the
  Mostert et al. (2026) literature grounding for treating this
  biaxially-constrained starting state as isotropic rather than aligned
  along any axis) and spatially correlated (drawn on a continuous space
  before the final DG0 projection) -- a physically motivated proxy, not fit
  to the manuscript's own (paywalled) measured pre-release angle
  distribution -- built over the *whole* mesh for simplicity, though only
  the cell-zone cells' values are ever read by an active-material operator;
* a two-step activation schedule (:attr:`UserInputs.steps`), in real
  physical seconds: a ramp (:attr:`UserInputs.activation_ini` /
  :attr:`UserInputs.activation_fin`) over 600 s (10 min, load step 0), then a
  constant hold at :attr:`UserInputs.activation_fin` over 85800 s (load step
  1), so steps 0+1 total exactly 86400 s (24 h) -- the manuscript's own
  "remodeling step of 24h under biaxial constraints" (Supplementary
  Methods) -- the simulation's sole driving load (section 2), not merely
  a placeholder for the fiber-remodeling trigger to gate on, and now
  structured so remodeling gets the *same* physical hold-phase window the
  paper itself uses (~24 remodel_tau time constants, see the remodel_tau
  docstring) rather than an arbitrarily chosen multiple.

:class:`fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`
is wired in as a callable, direct-evaluation QOI (``fiber_remodel_trigger``)
— the same trick already used in
``demos/smooth_muscle_cells/monophasic_environment/hill_cylinder_remodelling``:
``dolfin_mech``'s ``QOI.update_direct`` calls the trigger once per converged
substep on every MPI rank (each rank computes the same scalar, so averaging
across ranks is idempotent), which in turn mutates :math:`\mathbf{f}_0` in
place toward the dominant eigenvector of the right Cauchy-Green tensor
whenever the local activation exceeds :attr:`UserInputs.remodel_threshold`.
No bespoke ``TimeIntegrator`` subclassing is needed.

The resulting (possibly remodeled) :math:`\mathbf{f}_0` field is exactly the
kind of genuine, persistent state that must survive the Stage A -> Stage B
mesh cut alongside the displacement field — see that module's docstring for
why this matters (unlike stress, which is an algebraic function of
:math:`\mathbf{u}_s` in this purely hyperelastic formulation, the remodeled
fiber orientation is *not* recoverable from :math:`\mathbf{u}_s` alone).

4. MPI-safe handoff to Stage B
---------------------------------
This script only runs Stage A; it does **not** perform the mesh cut itself.
After the solve converges, :func:`checkpoint_solution` writes
:math:`\mathbf{u}_s` and :math:`\mathbf{f}_0` to XDMF via
:func:`fenicsoft.io.write_function_checkpoint` — an ordinary, MPI-collective
dolfin checkpoint write, safe to call from a genuinely parallel (``mpirun``)
run. The actual geometric cut (``dolfin.SubMesh`` extraction, facet-tag
projection, and field transfer onto the reduced mesh) happens in a
**separate, deliberately serial** script, ``cut_to_core.py`` — see its module
docstring for why ``dolfin.SubMesh`` must never run under MPI, and
``playground_uniaxial_release.py``'s module docstring for the full
three-script pipeline (``playground_biaxial.py`` -> ``cut_to_core.py`` ->
``playground_uniaxial_release.py``).

.. note::
    **Confirmed vs. still-placeholder geometric/material assumptions.**
    The micropillar shaft/lid dimensions (:attr:`UserInputs.pillar_radius`,
    :attr:`UserInputs.pillar_lid_radius`, :attr:`UserInputs.pillar_height`),
    the gel/pillar (kappa, shear modulus) pairs, and the 12-pillar (4 corner
    + 8 edge-post) count are now confirmed/matched against the manuscript
    (see ``fenicsoft.mesh_geometries.microtissue_pillars``'s module
    docstring, section 1, for the exact layout). Still **not** confirmed:
    the gel thickness (:attr:`UserInputs.gel_thickness_z`), the lid
    thickness (:attr:`UserInputs.lid_thickness`, not given in the paper at
    all -- halved this session, from 20 to 10 um, alongside a finer global
    ``mesh_min_size`` and a local :class:`~fenicsoft.mesh_geometries.mesh_geometries.RefinementZone`
    around each pillar's lid (:attr:`UserInputs.mesh_refine_min_size`,
    :attr:`UserInputs.mesh_refine_dist_min`, :attr:`UserInputs.mesh_refine_dist_max`
    -- see :func:`build_mesh`), so the thinner lid stays properly resolved
    without inflating the element count over the whole gel), the pillar
    edge margin (:attr:`UserInputs.pillar_edge_margin`, chosen only to
    satisfy
    :class:`~fenicsoft.mesh_geometries.microtissue_pillars.MicrotissuePillarsGeometry`'s
    own geometric-consistency validation, not fit to any specific
    micrograph), and the :math:`\phi_c(\mathbf{x})` profile parameters
    (:attr:`UserInputs.cell_boundary_margin`,
    :attr:`UserInputs.cell_transition_eps`,
    :attr:`UserInputs.cell_fraction_max`) -- all modeling choices, not
    measured quantities. :attr:`UserInputs.active_f_max` is now the
    manuscript's own calibrated 160 kPa best fit for the non-beating cFB
    reference case (see its own docstring for the full sourcing) -- no
    longer an untuned placeholder -- but :attr:`UserInputs.active_lmbda_opt`
    and :attr:`UserInputs.active_width` (the Force-Length Gaussian's shape
    parameters) remain untuned, since the manuscript's own Force-Length
    relation (Suppl. Eq. for :math:`f_i(\varepsilon)`, Table 2's
    :math:`\varepsilon_0`/:math:`\varepsilon_1`) is not a Gaussian and does
    not map onto this Hill-type model's parameterization directly. The step
    durations (600 s ramp, carved out of an 86400 s / 24 h total for Stage A;
    see :attr:`UserInputs.steps`'s own docstring) now match the manuscript's
    own reported protocol exactly, as does :attr:`UserInputs.remodel_tau`'s
    hold-phase *window* (though not its underlying single-:math:`\tau`
    relaxation-ODE form, which remains a simplification of the manuscript's
    own multi-parameter stress-fiber formation/dissociation kinetics, Suppl.
    Table 2's stress-fiber row).

    .. note::
        **On the noisy interior displacement/fiber pattern and the small
        overall contraction magnitude** seen in early real-run visualizations
        (ParaView renders of ``displacement`` Magnitude and ``fiber_orientation``
        glyphs showing a mottled, speckled pattern in the tissue interior,
        with only ~100-500 nm of pillar deflection): both were believed to
        share one root cause. :func:`build_fiber_field` originally seeded
        :math:`\mathbf{f}_0` via
        :func:`fenicsoft.materials.orientation_factory_methods.from_random_field`
        -- i.i.d. uniform noise over the full 3D sphere, assigned
        independently to *each DG0 element*, with no spatial correlation
        length. Since the active PK1 stress acts along
        :math:`\mathbf{f}_0 \otimes \mathbf{f}_0` and fiber remodeling
        (:func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`)
        is a purely *local*, per-element ODE with no neighbor-to-neighbor
        coupling or diffusion term, nothing forced spatially coherent
        alignment: neighboring elements could (and did) pull in essentially
        unrelated directions, producing high local stress/strain gradients
        (the speckled pattern) that partially cancel at the macroscopic
        scale, well before the passive matrix's own (measured, Suppl. Table
        2) stiffness is what limits net pillar deflection. **Fix applied**:
        :func:`build_fiber_field` now uses
        :func:`fenicsoft.materials.orientation_factory_methods.from_random_planar_field`
        instead (see its docstring for the full rationale/literature
        grounding) -- isotropic *within the tissue's own plane* rather than
        over the full sphere (matching the paper's own framing of the
        un-released BMT state as isotropic, not a fit to any particular
        axis, which also rules out
        :func:`~fenicsoft.materials.orientation_factory_methods.from_dispersed_direction`,
        as that requires a preferred mean direction), and drawn on a
        continuous ("CG") space *before* the final DG0 projection, giving
        the projected field genuine spatial correlation instead of
        uncorrelated per-element noise. The literature grounding for
        :attr:`remodel_tau` above further helps (it sets how fast each
        element converges to its own local principal-stretch target) but
        does not by itself add spatial coherence -- that is what the
        planar-field change targets directly. Awaiting a real run to
        confirm the speckle is actually reduced. Should contraction
        magnitude still look too small once that is confirmed, the
        remaining lever to consider is not softening the (measured)
        gel/pillar moduli, but revisiting :attr:`UserInputs.active_f_max`,
        the one active-material parameter still explicitly flagged as an
        untuned placeholder.

    .. note::
        **Recalibrated to the manuscript's non-beating cFB reference (this
        session).** :attr:`UserInputs.active_f_max` is now 160 kPa (was
        20 kPa, itself an unfit placeholder) and the loading schedule now
        totals exactly 86400 s (24 h, was 172800 s / 48 h) -- both taken
        directly from the Supplementary Methods and Table 2, targeting
        Figs. S3/S5/S6's corner/center-post deflection calibration. A real
        devcontainer run comparing pillar deflection against those figures
        (rather than the previously mismatched displacement scale/pattern,
        diagnosed against the beating-CM-appropriate 20 kPa case) has not
        yet been done. If that comparison instead needs the *beating
        co-culture* reference, :attr:`UserInputs.active_f_max` should move
        to the paper's ~16 kPa fit (5-30 kPa swept range, Suppl. Fig. S6),
        not the 160 kPa used here.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import dolfin
import dolfin_mech

import fenicsoft
from fenicsoft import io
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
"""The three lid-top boundary markers used as :class:`RefinementZone` targets in
:func:`build_mesh` -- see that function and
``fenicsoft.mesh_geometries.microtissue_pillars``'s module docstring, section 3."""


@dataclass(slots=True, frozen=True)
class UserInputs:
	r"""Configuration parameters for the Stage A (BMT, all-clamped) simulation.

	Attributes:
	    project_prefix (Path): Root directory for simulation outputs.
	    stem_name (str): Base filename for output files.
	    stem_mesh_name (str): Base name for the generated mesh files.
	    regenerate_mesh (bool): If True, forces mesh regeneration.

	    side_length_x (float): Extent along x of each side patch, in meters.
	    core_length_x (float): Extent along x of the core patch, in meters.
	        Sized together with ``side_length_x`` so the assembled tissue
	        matches the paper's 875 um BMT footprint by default.
	    width_y (float): Extent along y of every patch, in meters.
	    gel_thickness_z (float): Gel slab thickness, in meters (placeholder,
	        see the module docstring; halved twice this session, 200 -> 100 ->
	        50 um, alongside mesh_max_size to keep the bulk mesh's element count
	        through the thickness roughly constant despite the thinner slab).
	    pillar_radius (float): Micropillar shaft radius, in meters (37.5 um,
	        from the manuscript's 75 um shaft diameter).
	    pillar_lid_radius (float): Micropillar anchoring-lid radius, in meters
	        (62.5 um, from the manuscript's 125 um lid diameter).
	    lid_thickness (float): Micropillar lid thickness along z, in meters
	        (placeholder -- not given in the manuscript, see the module docstring;
	        halved from an earlier 20 um placeholder -- thinner, only mesh-viable
	        alongside the finer mesh_min_size and the local refinement wired into
	        :func:`build_mesh`).
	    pillar_height (float): Total micropillar length (shaft + lid), in
	        meters (200 um, from the manuscript), measured from its clamped
	        base up to the gel's top face.
	    pillar_edge_margin (float): Inset distance from every outer edge of
	        the assembled 3-patch rectangle to the nearest pillar center,
	        shared by all 12 pillars (placeholder, chosen to satisfy the
	        geometry's own consistency validation -- see the module docstring).
	    mesh_min_size (float): Global minimum mesh element size, in meters --
	        a floor fine enough to resolve ``lid_thickness`` with a few element
	        layers, though that resolution is only *forced* locally (see
	        ``mesh_refine_*`` below); the bulk gel relaxes up to ``mesh_max_size``.
	    mesh_max_size (float): Global maximum mesh element size, in meters --
	        the element size in the bulk gel, away from every pillar; sized as
	        ``gel_thickness_z / 3`` so the (thin) gel slab is resolved by ~3
	        element layers through its own thickness even far from any local
	        refinement zone (a thin slab meshed too coarsely through its
	        thickness is a classic source of degenerate/inverted elements).
	    mesh_refine_min_size (float): Element size held within
	        ``mesh_refine_dist_min`` of each pillar's lid-top face (see
	        :func:`build_mesh`), in meters.
	    mesh_refine_dist_min (float): Distance from a pillar's lid-top face
	        within which the element size is held at ``mesh_refine_min_size``,
	        in meters.
	    mesh_refine_dist_max (float): Distance from a pillar's lid-top face at
	        which the element size has grown back to ``mesh_max_size``, in meters.

	    displacement_family (str): Finite element family for the displacement subsol.
	    displacement_name (str): Name given to the displacement subsol.
	    displacement_degree (int): Polynomial degree for the displacement field.
	    foi_degree (int): Polynomial degree for the fields of interest.
	    quadrature_degree (int): Polynomial degree for the quadrature.

	    gel_kappa (float): Gel isotropic matrix bulk modulus, in Pa (Suppl. Table 2).
	    gel_shear_modulus (float): Gel isotropic matrix shear modulus, in Pa (Suppl. Table 2).
	    pillar_kappa (float): Micropillar (PDMS) bulk modulus, in Pa (Suppl. Table 2).
	    pillar_shear_modulus (float): Micropillar (PDMS) shear modulus, in Pa (Suppl. Table 2).

	    fiber_family (str): Finite element family for the fiber orientation field
	        :math:`\mathbf{f}_0` (must be a cell-wise constant space, see :func:`build_fiber_field`).
	    fiber_degree (int): Polynomial degree for the fiber orientation field (0 for DG0).
	    fiber_name (str): Name given to the (mutable, possibly remodeled) fiber
	        orientation ``dolfin.Function`` and its FOI.
	    fiber_initial_name (str): Name given to the frozen copy of the fiber field's
	        starting state and its FOI.
	    fiber_random_seed (int): Numpy random seed for the initial, in-plane-isotropic
	        fiber distribution built by
	        :func:`fenicsoft.materials.orientation_factory_methods.from_random_planar_field`.
	    fiber_projection_solver_type (str): Linear solver used to project the initial
	        fiber field onto its DG0 space (see :func:`build_fiber_field`).
	    fiber_projection_preconditioner_type (str): Preconditioner used for that same projection.

	    cell_fraction_max (float): The cellular volume fraction :math:`\phi_c` deep in
	        the tissue's interior (monophasic simplification: a prescribed spatial
	        profile, not a solved PDE unknown, see the module docstring section 3).
	    cell_boundary_margin (float): Inset, in meters, from every outer edge of the
	        assembled 3-patch rectangle within which :math:`\phi_c` is suppressed
	        entirely -- the interior rectangle's own edge for the
	        :math:`\phi_c(\mathbf{x})` profile built by :func:`build_cell_fraction_field`
	        (placeholder, see the module docstring, section 3; chosen large enough to
	        clear every pillar's own lid footprint, since cells are excluded from the
	        tissue's whole clamped perimeter, not merely local disks around each pillar).
	    cell_transition_eps (float): Transition width :math:`\epsilon` controlling how
	        sharply :math:`\phi_c` falls from :attr:`cell_fraction_max` to 0 across the
	        interior rectangle's own boundary (placeholder).
	    cell_fraction_family (str): Finite element family for the :math:`\phi_c(\mathbf{x})`
	        field. Defaults to "DG" (Discontinuous Galerkin).
	    cell_fraction_degree (int): Polynomial degree for the :math:`\phi_c(\mathbf{x})`
	        field. Defaults to 0 (constant per element).
	    cell_fraction_name (str): Name given to the cellular volume fraction FOI.
	    active_f_max (float): Maximal unit-cell active force :math:`f_{max}` of the Hill-type
	        active stress law, in Pa. Set to 160e3 (160 kPa), the manuscript's own
	        calibrated best fit for the **non-beating cFB (fibroblast-only)
	        reference case** -- Supplementary Methods: "an optimal maximum cell
	        traction value of 160 kPa was determined as the best fit for both
	        corner and center micropillars ... in biaxial microtissues after 48 h
	        of culture", within the sensitivity-swept 50-300 kPa range reported
	        for :math:`\sigma_{sf,max}` in Supplementary Table 2, and consistent
	        with Supplementary Figs. S3A/S5A/S6 (corner/center post deflection
	        vs. :math:`\sigma_{max}`). This deliberately targets the *fibroblast*
	        reference (Figs. S3, S5, S6), not the *beating co-culture* (hPSC-CM)
	        case, whose own best fit is an order of magnitude lower
	        (:math:`\sigma_{cm,max} \approx` 16 kPa, within a 5-30 kPa swept
	        range, Supplementary Fig. S6) -- switch back to a value in that
	        range if this demo is ever repointed at the beating-tissue
	        reference instead. No longer an untuned placeholder.
	    active_lmbda_opt (float): Optimal fiber stretch :math:`\lambda_{opt}` of the
	        Force-Length Gaussian relationship (placeholder).
	    active_width (float): Width parameter :math:`W` of the Force-Length Gaussian
	        relationship (placeholder).
	    activation_ini (float): Initial value of the placeholder cellular activation ramp
	        (0 to 1), standing in for the deferred cell-contraction PDE term.
	    activation_fin (float): Final value of the placeholder cellular activation ramp.

	    gel_isochoric_name (str): Name given to the gel's isochoric Neo-Hookean
	        constitutive-law component.
	    gel_volumetric_name (str): Name given to the gel's volumetric-penalty
	        constitutive-law component.
	    active_material_name (str): Name given to the gel's active fiber
	        constitutive-law component.
	    pillar_isochoric_name (str): Name given to the pillar's isochoric Neo-Hookean
	        constitutive-law component.
	    pillar_volumetric_name (str): Name given to the pillar's volumetric-penalty
	        constitutive-law component.

	    remodel_tau (float): Characteristic time constant :math:`\tau` (seconds) of the
	        fiber-remodeling relaxation ODE
	        (:func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`).
	        Set to 3600 s (1 hour), grounded in the mechanobiology literature on
	        smooth-muscle/stress-fiber realignment under sustained mechanical
	        stimulus: actin stress fibers reorient within ~15 minutes, and the
	        *majority* of cells complete body-axis reorientation within 1-3
	        hours of stretch (see e.g. Hayakawa, Sato & Obinata (2001),
	        *J Cell Biol*, on A10 smooth-muscle-derived cells). A first-order
	        relaxation with :math:`\tau` = 1 h reaches ~63% alignment after 1 h,
	        ~86% after 2 h, and ~95% after 3 h -- consistent with that reported
	        window. No longer a bare placeholder (unlike the untuned
	        active-material force parameters below).
	    remodel_threshold (float): Cellular activation level above which fiber remodeling is
	        allowed to run (see :class:`fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`).
	        Left unchanged (placeholder) per explicit user instruction.

	    steps (Sequence[fenicsoft.io.Step]): The two dolfin_mech load steps
	        driving Stage A, in real physical seconds. Total duration is now
	        86400 s (**24 h**), matching the manuscript's own protocol exactly
	        -- Supplementary Methods: "a three-step loading sequence was
	        implemented: (1) a remodeling step of 24h under biaxial
	        constraints, (2) an intermediate step of 10s when the constraints
	        are released in one direction, and (3) a remodeling step of 24h
	        under uniaxial constraints. A maximum time step of 100 s was
	        adopted for the remodeling steps of all simulations." Step (1) is
	        this module's own ``steps``; steps (2)-(3) are
	        ``playground_uniaxial_release.py``'s (see that module's own
	        ``UserInputs.steps`` docstring).

	        - step 0 -- the activation ramp (:attr:`activation_ini` ->
	          :attr:`activation_fin`) over 600 s (10 minutes). Not itself part
	          of the manuscript's 24 h figure: the paper's own stress-fiber
	          formation kinetics (:math:`k_0^f`, :math:`k_1^f`, Suppl. Table 2)
	          ramp up contractility smoothly as an intrinsic ODE, whereas this
	          simplified Hill-type model takes :attr:`active_f_max` as a
	          constant target -- this ramp is this codebase's own numerical
	          regularization (avoiding a discontinuous activation onset), not a
	          reproduction of a reported protocol step, so its 600 s is carved
	          out of the 86400 s total rather than added on top of it (below).
	          ``init_dt`` = 30 s (20 substeps resolving the ramp curve),
	          ``min_dt`` = 5 s (headroom for the adaptive stepper to shrink
	          further near full activation, the stiffest part of the
	          nonlinear loading path).
	        - step 1 -- the constant-activation hold at :attr:`activation_fin`,
	          over 85800 s (86400 - 600, so step 0 + step 1 total exactly the
	          paper's 24 h), giving fiber remodeling
	          (:class:`~fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`,
	          gated on activation > :attr:`remodel_threshold`) the *same*
	          physical window the manuscript itself uses before its own
	          release step, rather than an arbitrarily chosen multiple of
	          :attr:`remodel_tau`. ``init_dt`` = 100 s, **exactly the
	          manuscript's own reported maximum time step** ("A maximum time
	          step of 100 s was adopted for the remodeling steps of all
	          simulations. Higher simulation times and lower values of
	          maximum time step did not affect the results.") -- no longer
	          derived from this codebase's own :math:`\Delta t/\tau` margin.
	          ``min_dt`` = 10 s, a 10x safety floor below that ceiling (not
	          itself specified by the manuscript, which reports only the
	          adaptive stepper's cap).

	          .. note::
	              **Root cause of an earlier, since-corrected divergence**
	              (kept for reference; not itself changed by this session's
	              160 kPa / 24 h recalibration). This step originally used
	              ``init_dt`` = 1800 s (30 min), on the reasoning that a
	              coarse remodeling step was fine here "since the mechanical
	              load itself is not changing during this step". That
	              reasoning was wrong: ``dolfin_mech.core.timeintegrator.
	              TimeIntegrator.integrate`` only calls ``problem.update_qois``
	              (which is what actually triggers
	              :func:`~fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`,
	              since :class:`~fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`
	              is wired in as a callable, direct-evaluation QOI) **once,
	              right after a time step converges** -- so ``f0`` gets
	              mutated by an explicit-Euler step of size
	              :math:`\alpha = \min(dt/\tau_{eff}, 1)` *instantaneously*,
	              with the just-converged displacement left completely
	              unaware of the new fiber direction. At ``dt`` = 1800 s
	              (:math:`\alpha \approx 0.5`, i.e. a ~50% reorientation in
	              one shot), the very next time step's Newton solve started
	              from a badly out-of-equilibrium state (old displacement +
	              new ``f0``) and diverged (NaN residual). Worse: on Newton
	              failure, ``TimeIntegrator.integrate`` restores
	              ``sol_func``/``sol_old_func`` (the subsols) but never
	              touches ``f0`` (a known field, not a subsol) -- so every
	              halved-``dt`` retry re-attempted the *exact same*
	              already-mutated ``f0``, which is why the failure was
	              bit-for-bit identical across every retried ``dt``. This was
	              later confirmed, via direct XDMF/H5 post-hoc analysis of a
	              real (tightened-``dt``) run, to actually be a *cumulative*,
	              near-domain-wide drift (~99% of elements past
	              :func:`~fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`'s
	              own ``trigger_threshold``, still not plateaued after
	              hundreds of seconds of hold) rather than a single anomalous
	              step -- so reducing ``dt`` delays but does not, by itself,
	              structurally remove the failure mode; see the historical
	              note in ``ISSUE_64_description.md`` for the full post-mortem
	              and the discarded/not-yet-implemented alternatives
	              considered (a ``max_effective_dt`` cap inside
	              :class:`~fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`,
	              or an iterated fiber/mechanics coupling within a single
	              time step).
	          .. note::
	              **Why 100 s is trusted here rather than re-derived.** Unlike
	              the earlier, this-codebase-only 180 s choice, 100 s is the
	              manuscript's *own* reported operating point, explicitly
	              stated to be insensitive to further refinement ("lower
	              values of maximum time step did not affect the results").
	              Combined with :attr:`active_f_max` now also matching the
	              manuscript's own calibrated 160 kPa (rather than an
	              untuned placeholder), a divergence at this exact
	              (:math:`dt`, :math:`\sigma_{max}`) operating point would be
	              informative in its own right about a remaining modeling gap
	              (e.g. stress-fiber formation kinetics vs. this codebase's
	              single-:math:`\tau` relaxation ODE, or element type/mesh
	              resolution through the gel thickness -- see the module
	              docstring's calibration note), not merely a numerical
	              step-size artifact to retune away.

	          Note ``fenicsoft.io.Step`` (unlike dolfin_mech's own ``Step``)
	          exposes no ``dt_max``, so ``dt_max`` defaults to ``dt_ini`` (see
	          ``dolfin_mech.core.step.Step``): the adaptive stepper can only
	          shrink toward ``min_dt``, never grow past ``init_dt`` -- so each
	          step's ``init_dt`` is chosen as the steady-state pace desired
	          for that phase (and, for this step specifically, is now simply
	          the manuscript's own reported ceiling), not merely a starting
	          guess.

	    qoi_disp_z_name (str): Name given to the core-top-center vertical displacement QOI.
	    qoi_fiber_remodel_trigger_name (str): Name given to the fiber-remodeling
	        callable-trigger QOI.
	    qoi_cellular_activation_name (str): Name given to the cellular-activation QOI.
	    qoi_max_alignment_potential_name (str): Name given to the diagnostic
	        direct-QOI probe reporting ``max(f0.C.f0)`` (the same invariant as
	        ``fenicsoft.materials.cell.active.aniso.law.Constitutive``'s own
	        ``inv4``) over the whole mesh, at the last converged step. Mirrors
	        the identical probe added to the theta variant's own Stage A/B
	        (see ``demos/smooth_muscle_cells/monophasic_environment/
	        microtissue_pillars_theta/DESIGN.md``, section 14) to check whether
	        the same pillar-hole-edge stress concentration found there (a
	        genuine, geometry-driven effect -- gel/pillar stiffness contrast at
	        a curved boundary -- unrelated to fiber remodeling specifically) is
	        also present in this, the original vector-``f0`` variant sharing the
	        identical mesh/materials. Diagnostic-only.
	    qoi_min_jacobian_name (str): Name given to the diagnostic direct-QOI
	        probe reporting ``min(J)`` (``J = det(F)``, ``problem.kinematics.J``)
	        over the whole mesh, at the last converged step -- see
	        ``qoi_max_alignment_potential_name`` above. Diagnostic-only.
	    foi_alignment_potential_name (str): Name given to the diagnostic spatial
	        (per-element) FOI companion to ``qoi_max_alignment_potential_name``,
	        letting ParaView show *where* the extremes sit rather than only a
	        single domain-wide number. Diagnostic-only.
	    foi_jacobian_name (str): Name given to the diagnostic spatial FOI
	        companion to ``qoi_min_jacobian_name``. Diagnostic-only.

	    checkpoint_displacement_name (str): File stem (no ``.xdmf`` suffix) for the
	        converged displacement field's exact-restart checkpoint, written by
	        :func:`checkpoint_solution` into ``simulation_paths.results_folder``
	        (Stage A) or ``simulation_paths.mesh_folder`` (Stage B, post-cut --
	        see ``cut_to_core.py``). Read back by
	        :func:`fenicsoft.io.read_function_checkpoint`.
	    checkpoint_fiber_name (str): File stem for the (possibly remodeled)
	        fiber orientation field's exact-restart checkpoint, written/read the
	        same way as ``checkpoint_displacement_name``.

	    solver_parameters (Dict[str, Any]): dolfin_mech Newton solver parameters.
	    integrator_parameters (Dict[str, Any]): dolfin_mech adaptive time-stepping parameters.
	"""

	project_prefix: Path = Path("./outputs_biaxial")
	stem_name: str = "microtissue_biaxial"
	stem_mesh_name: str = "microtissue_pillars_mesh"
	regenerate_mesh: bool = True

	# --- Geometry (BMT footprint: 2 * side_length_x + core_length_x = 875 um) ---
	side_length_x: float = 200e-6
	core_length_x: float = 475e-6
	width_y: float = 875e-6
	# Halved twice now (200 -> 100 -> 50 um): still an unconfirmed placeholder
	# (see the module docstring), but a thin slab meshed too coarsely through
	# its own thickness is a classic source of degenerate elements -- see
	# mesh_max_size below, now sized specifically to keep ~3 element layers
	# through this (thinner) thickness everywhere in the bulk gel.
	gel_thickness_z: float = 50e-6
	# Pillar dimensions confirmed from the manuscript: cylindrical shaft
	# 75 um diameter x 200 um length, capped with a 125 um-diameter disc lid.
	pillar_radius: float = 37.5e-6
	pillar_lid_radius: float = 62.5e-6
	# Halved from an earlier 20e-6 placeholder: thinner (and arguably more
	# realistic) anchoring disc, only made mesh-viable by shrinking the
	# element size in step (mesh_min_size below) together with the local
	# refinement wired into build_mesh (see the module docstring, section 3,
	# and fenicsoft.mesh_geometries.microtissue_pillars's own module
	# docstring, section 3, on why a hard global element-size cut would be
	# prohibitively expensive over the whole gel).
	lid_thickness: float = 10e-6
	pillar_height: float = 200e-6
	pillar_edge_margin: float = 110e-6
	# Global floor: fine enough to resolve lid_thickness with a few element
	# layers through its own thickness (see the note above); actual
	# resolution that fine is only enforced *locally*, near each pillar's
	# lid, via mesh_refine_min_size/mesh_refine_dist_min/mesh_refine_dist_max
	# below -- the bulk gel, away from every pillar, still relaxes up to
	# mesh_max_size.
	mesh_min_size: float = lid_thickness / 2
	# Bulk (away-from-pillar) element size, now driven by gel_thickness_z
	# rather than pillar_radius: a thin slab meshed too coarsely through its
	# own thickness is a classic source of degenerate/inverted elements, and
	# the previous pillar_radius-based size (75 um) left barely one element
	# layer through the (100 um, then 50 um) gel thickness almost everywhere
	# in the bulk -- not just near a pillar, where local refinement already
	# helps. Targeting ~3 element layers through gel_thickness_z instead.
	mesh_max_size: float = gel_thickness_z / 3
	# Local refinement (RefinementZone, one per PILLAR_LID_TOP_* marker, see
	# build_mesh): element size is held at mesh_refine_min_size within
	# mesh_refine_dist_min of a pillar's lid-top face, then grows linearly
	# back up to mesh_max_size by mesh_refine_dist_max.
	mesh_refine_min_size: float = mesh_min_size
	mesh_refine_dist_min: float = 0.0
	mesh_refine_dist_max: float = pillar_lid_radius

	# --- Finite element setup ---
	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	displacement_degree: int = 2
	foi_degree: int = 0
	quadrature_degree: int = 4

	# --- Material parameters (Mostert et al. 2026, Supplementary Table 2) ---
	gel_kappa: float = 1417.0
	gel_shear_modulus: float = 1700.0
	pillar_kappa: float = 833.0e3
	pillar_shear_modulus: float = 385.0e3

	# --- Fiber orientation & cellular remodeling (monophasic: phi_c is a
	# prescribed spatial profile, not a solved PDE unknown -- see module
	# docstring, section 3) ---
	fiber_family: str = "DG"
	fiber_degree: int = 0
	fiber_name: str = "fiber_orientation"
	fiber_initial_name: str = "fiber_orientation_initial"
	fiber_random_seed: int = 42
	fiber_projection_solver_type: str = "cg"
	fiber_projection_preconditioner_type: str = "jacobi"

	cell_fraction_max: float = 0.15
	# Inset from every outer edge of the assembled 3-patch rectangle within
	# which phi_c is suppressed entirely -- large enough to clear every
	# pillar's own lid footprint (pillar_edge_margin + pillar_lid_radius),
	# since all 12 pillars sit within pillar_edge_margin of an edge (see
	# fenicsoft.mesh_geometries.microtissue_pillars's module docstring,
	# section 1). Placeholder, not fit to any measured cell-populated region.
	cell_boundary_margin: float = pillar_edge_margin + pillar_lid_radius
	cell_transition_eps: float = 10e-6
	cell_fraction_family: str = "DG"
	cell_fraction_degree: int = 0
	cell_fraction_name: str = "cell_fraction"
	# 160 kPa: manuscript's own calibrated best fit for the non-beating cFB
	# reference (Suppl. Methods + Figs. S3A/S5A/S6) -- see the Attributes
	# docstring above for the full sourcing and the beating-CM alternative (~16 kPa).
	# avec theta, 16e3 ok. sans non, passé à 10e3. 50kPa ne converge pas à
	# iter 9 avec theta et iter 8 avec f0 vecteur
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

	# 1 hour, in seconds -- see the docstring above for the literature grounding.
	# remodel_tau: float = 300.0
	remodel_tau: float = 3600.0
	remodel_threshold: float = 0.3

	# --- Loading: driven solely by cellular contraction (see module docstring).
	# Two dolfin_mech steps in real physical seconds, totalling 86400 s (24 h)
	# -- the manuscript's own "remodeling step of 24h under biaxial
	# constraints" (Suppl. Methods). See UserInputs.steps docstring above for
	# the full sourcing. ---
	steps: Sequence[io.Step] = field(
		default_factory=lambda: (
			io.Step(duration=600.0, init_dt=30.0, min_dt=5.0),  # step 0: 0% -> 100% ramp, 10 min
			# io.Step(duration=30.0, init_dt=30.0, min_dt=5.0),  # debug one step
			# step 1: 100% hold, 85800 s (86400 - 600 ramp = 24 h total).
			# init_dt=100.0/min_dt=10.0: init_dt is the manuscript's own
			# reported maximum time step for all remodeling steps -- see the
			# steps docstring's notes above (both the historical dt/f0-rollback
			# post-mortem and why 100 s is trusted here rather than re-derived).
			# io.Step(duration=85000.0, init_dt=1000.0, min_dt=20.0),
			io.Step(duration=42000.0, init_dt=1000.0, min_dt=20.0),
			# io.Step(duration=1000.0, init_dt=100.0, min_dt=10.0),
			# io.Step(duration=100.0, init_dt=100.0, min_dt=10.0),  # debug one step
		)
	)

	# --- QOI names ---
	qoi_disp_z_name: str = "core_top_center_disp_z"
	qoi_fiber_remodel_trigger_name: str = "fiber_remodel_trigger"
	qoi_cellular_activation_name: str = "cellular_activation"
	qoi_max_alignment_potential_name: str = "max_alignment_potential"
	qoi_min_jacobian_name: str = "min_jacobian"
	foi_alignment_potential_name: str = "alignment_potential_field"
	foi_jacobian_name: str = "jacobian_field"

	# --- Exact-restart checkpoint file stems (see checkpoint_solution and
	# cut_to_core.py) ---
	checkpoint_displacement_name: str = "checkpoint_displacement"
	checkpoint_fiber_name: str = "checkpoint_fiber_orientation"

	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6],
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
	def core_top_center_point(self) -> Tuple[float, float, float]:
		"""The (x, y, z) point at the top-center of the CORE patch, used for the QOI probe."""
		mid_x = self.side_length_x + self.core_length_x / 2.0
		return (mid_x, self.width_y / 2.0, self.gel_thickness_z)


def _build_geometry(user_inputs: UserInputs) -> MicrotissuePillarsGeometry:
	"""Construct the pure-Python (gmsh-independent) microtissue geometry description.

	Shared by :func:`build_mesh` (which also meshes it) and
	:func:`build_cell_fraction_field` (which only needs
	:meth:`MicrotissuePillarsGeometry.pillar_centers`), so the two can never
	drift apart into inconsistent pillar layouts.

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


def build_mesh(user_inputs: UserInputs) -> fenicsoft.io.SimulationPaths:
	"""Build (or reuse) the 3-patch microtissue mesh.

	The global element size ranges from ``user_inputs.mesh_min_size`` (floor)
	to ``user_inputs.mesh_max_size`` (the bulk gel, away from every pillar).
	On top of that, one :class:`~fenicsoft.mesh_geometries.mesh_geometries.RefinementZone`
	is attached to each of the three ``PILLAR_LID_TOP_*`` boundary markers (see
	``fenicsoft.mesh_geometries.microtissue_pillars``'s module docstring, section
	3): the element size is held at ``user_inputs.mesh_refine_min_size`` within
	``user_inputs.mesh_refine_dist_min`` of a pillar's lid-top face, then grows
	linearly back up to ``user_inputs.mesh_max_size`` by
	``user_inputs.mesh_refine_dist_max`` -- resolving the (thin)
	``user_inputs.lid_thickness`` feature with several element layers *without*
	paying that cost over the whole gel.

	Unlike every other demo in this repository, ``Mesh.OptimizeNetgen`` is
	deliberately left off: a real devcontainer run showed Netgen's optimizer
	segfaulting partway through this specific geometry, after several volumes'
	reported ``badmax`` hit Netgen's own degenerate-element sentinel magnitude
	(~1e24-1e36) -- a known Netgen/OCC robustness limitation, not something
	fixable from this side. Gmsh's own native optimizer (left on) plus a few
	extra ``Mesh.Smoothing`` passes are used instead (see the inline comment
	in this function and ``ISSUE_64_description.md`` for the full trail).

	``Geometry.Tolerance`` is also raised to ``1e-6`` (matching
	:attr:`~fenicsoft.mesh_geometries.microtissue_pillars.MicrotissuePillarsGeometry.epsilon`'s
	own default). This alone did **not** resolve a TetGen ``PLC Error: A
	segment and a facet intersect at point`` seen at this function's finer
	mesh sizing; a follow-up diagnostic run (``diagnose_plc_intersection.py``,
	full Gmsh log captured via ``gmsh.logger``) traced the real cause to
	``Mesh.Algorithm``'s default (Frontal-Delaunay, value 6) mishandling the
	periodic parametrization of the pillars' full-360-degree cylindrical shaft
	surfaces: the log showed repeated point-insertion warnings quoting a first
	coordinate near 2*pi (e.g. ``6.21938``, vs. 2*pi = 6.28319), i.e. points
	right at the cylinder's parametric seam, and Gmsh's own automatic
	MeshAdapt fallback firing (and succeeding) on some but not all of those
	same surfaces. The surfaces where Frontal-Delaunay emitted seam warnings
	*without* triggering that fallback are the ones read as carrying a
	leftover seam defect straight into the surface mesh TetGen receives,
	producing the segment/facet crossing. ``Mesh.Algorithm`` is therefore
	forced to ``1`` (MeshAdapt) for every surface, matching the algorithm Gmsh
	itself already falls back to (successfully) on the worst-affected
	surfaces -- see ``ISSUE_64_description.md`` for the full diagnostic trail.

	Args:
	    user_inputs (UserInputs): Simulation configuration.

	Returns:
	    fenicsoft.io.SimulationPaths: The resolved output/mesh/results paths.
	"""
	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	if not mesh_file_path.exists() or user_inputs.regenerate_mesh:
		geometry = _build_geometry(user_inputs)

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
			# Mesh.OptimizeNetgen deliberately left OFF here, unlike every other
			# demo in this repo: a real devcontainer run showed Netgen's optimizer
			# segfaulting (PETSC SEGV) partway through this specific 15-volume
			# geometry, immediately after several volumes' `badmax` readings hit
			# Netgen's own "degenerate element" sentinel magnitude (~1e24-1e36) --
			# a known Netgen/OCC robustness limitation on complex boolean geometries,
			# not something fixable from the Python side. Gmsh's own native optimizer
			# (Mesh.Optimize, on by default) already completed cleanly for every
			# volume in that same run before the crash, at acceptable quality --
			# Mesh.Smoothing adds a few extra (crash-safe) smoothing passes on top of
			# that native pass to partially compensate for forgoing Netgen's stronger
			# (but crash-prone, here) optimization. See ISSUE_64_description.md for
			# the full diagnostic trail; re-enable OPTIMIZE_NETGEN and re-test if a
			# future Gmsh/Netgen version fixes the underlying crash.
			extra_opts={
				GmshKeys.OPTIMIZE: 1,
				GmshKeys.SMOOTHING: 10,
				# Matches MicrotissuePillarsGeometry.epsilon's own default: a real
				# devcontainer run at the current (finer) mesh resolution hit a TetGen
				# "PLC Error: A segment and a facet intersect at point" during boundary
				# recovery -- the same underlying OCC boolean-cut geometric tolerance
				# (~1e-7 m, confirmed earlier this issue against this exact geometry,
				# see ISSUE_64_description.md) that previously caused a bounding-box
				# tagging failure, now large enough relative to the finer curve/surface
				# discretization to produce near-duplicate points/edges that TetGen sees
				# as crossing facets. Raising Gmsh's own CAD merge tolerance lets it snap
				# these together before meshing, the same order-of-magnitude fix as
				# MicrotissuePillarsGeometry.epsilon's own default. Did NOT, on its
				# own, resolve a later PLC "segment and facet intersect" error --
				# kept anyway since it is still a correct, harmless CAD tolerance.
				GmshKeys.GEOMETRY_TOLERANCE: 1e-6,
				# Root cause of the PLC error (confirmed via diagnose_plc_intersection.py's
				# full Gmsh log): the default 2D algorithm (Frontal-Delaunay, 6) is not
				# robust on the pillar shafts' full-360-degree periodic Cylinder surfaces --
				# the log showed point-insertion warnings at parametric coordinates right at
				# the seam (u ~ 2*pi), and Gmsh's own automatic MeshAdapt fallback firing
				# (and succeeding) on some of those same surfaces but not others, leaving a
				# leftover seam defect in the surface mesh handed to TetGen. Forcing
				# MeshAdapt everywhere matches the algorithm Gmsh itself already falls back
				# to successfully on the worst-affected surfaces.
				GmshKeys.ALGORITHM_2D: 1,
			},
		)

		msh_file = None
		if rank == 0:
			begin_t = time.time()
			with MicrotissuePillarsMeshGenerator(geometry, mesh_options, simulation_paths.mesh_folder) as generator:
				msh_file = generator.generate(user_inputs.stem_mesh_name)
			fenicsoft.io.convert_msh_to_xdmf(msh_file)
			logging.getLogger(__name__).info(f"Mesh creation completed in {time.time() - begin_t:.2f}s.")

		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	return simulation_paths


def build_fiber_field(mesh: dolfin.Mesh, user_inputs: UserInputs) -> Tuple[dolfin.Function, dolfin.Function]:
	r"""Build a fresh, randomised initial fiber orientation field on a DG0 space.

	Serves as a proxy for the paper's biaxially-constrained ("BMT") starting
	configuration -- see
	:func:`fenicsoft.materials.orientation_factory_methods.from_random_planar_field`,
	whose own docstring gives the full mathematical and literature
	grounding. In short: Mostert et al. (2026), *Restoration of structural
	organization in engineered cardiac microtissues is promoted by
	cardiomyocyte beating*, Commun Biol,
	https://doi.org/10.1038/s42003-026-10121-2, frames biaxial constraint
	(this stage) as producing a disorganized, **isotropic** tissue, with
	anisotropy only established later by uniaxial release plus
	cardiomyocyte-contraction-driven collagen prestretch (Stage B, see
	``playground_uniaxial_release.py``) -- so this function must *not* seed a
	preferred mean orientation (ruling out
	:func:`~fenicsoft.materials.orientation_factory_methods.from_dispersed_direction`,
	which requires one), and should confine fibers to the tissue's own plane
	(the gel slab's in-plane footprint is an order of magnitude larger than
	its thickness :attr:`UserInputs.gel_thickness_z`, so cells physically
	spread and orient in-plane, not through the thickness) rather than
	sampling isotropically over the full 3D sphere the way the earlier
	:func:`~fenicsoft.materials.orientation_factory_methods.from_random_field`
	implementation did. Still a placeholder in the sense that the exact
	angular distribution (uniform in-plane) is a physically motivated
	modeling choice, not a literal reproduction of the paper's own
	(paywalled) fiber-seeding procedure -- see
	``from_random_planar_field``'s docstring for that caveat in full.

	The field is returned as a genuine ``dolfin.Function`` (not a bare UFL
	expression) on a DG0 :class:`dolfin.VectorFunctionSpace` so that
	:class:`fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`
	can update it in place during the solve, and so that it can later be
	carried across the Stage A -> Stage B mesh cut by
	:func:`fenicsoft.io.build_dg0_gather_map` / :func:`fenicsoft.io.transfer_dg0_field`.
	The randomness itself is drawn on a continuous ("CG") space before this
	final DG0 projection (``from_random_planar_field``'s own default), which
	gives the projected, per-element field genuine spatial correlation
	instead of the uncorrelated per-element noise the earlier
	``from_random_field``-based version produced -- this was believed to be
	one contributor to the mottled/speckled displacement and fiber-glyph
	pattern seen in early real-run ParaView renders (see the module
	docstring's ``.. note::`` block for the full diagnosis).

	Args:
	    mesh (dolfin.Mesh): The full Stage A mesh.
	    user_inputs (UserInputs): Configuration dataclass with the fiber
	        field's family/degree/name and random seed.

	Returns:
	    Tuple[dolfin.Function, dolfin.Function]: ``(f0, f0_initial)`` -- the
	    (mutable) reference fiber field handed to the active material, and an
	    immutable copy of its starting state, kept only for FOI comparison.
	"""
	f0_expr = fenicsoft.materials.fiber_orientation.from_random_planar_field(mesh, seed=user_inputs.fiber_random_seed)

	fiber_space = dolfin.VectorFunctionSpace(mesh, user_inputs.fiber_family, user_inputs.fiber_degree)
	# STABILITY FIX: a plain ``dolfin.project`` of ``f0_expr`` onto ``fiber_space``
	# would average a *direction-varying* unit vector field
	# (from_random_planar_field's underlying "CG" theta, by design -- see its
	# own docstring) down onto a piecewise-constant (DG0) space. That average
	# does NOT itself preserve unit norm: an element whose corner nodes drew
	# very different theta values ends up with a shorter f0 than an element
	# whose nodes agree, biasing the active stress tensor (f0 (x) f0)
	# non-physically and non-uniformly across elements -- plausibly
	# re-introducing, via norm instead of direction, the same kind of
	# incoherent per-element artifact the CG-before-DG0 change (see the
	# module docstring's note above) was meant to eliminate.
	# ``project_and_normalize`` renormalizes the discrete result after
	# projection, exactly (no further approximation): the intermediate is
	# already piecewise-constant, so dividing each cell's vector by its own
	# norm needs no further projection error.
	f0: dolfin.Function = fenicsoft.materials.fiber_orientation.project_and_normalize(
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


def build_cell_fraction_field(mesh: dolfin.Mesh, user_inputs: UserInputs) -> dolfin.Function:
	r"""Build the spatially varying cellular volume fraction field :math:`\phi_c(\mathbf{x})`.

	Constructed via
	:func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_rectangle_interior`:
	a smoothed step that saturates to :attr:`UserInputs.cell_fraction_max`
	deep within a shrunken interior rectangle (inset by
	:attr:`UserInputs.cell_boundary_margin` from every outer edge of the
	assembled 3-patch footprint) and falls to :math:`\approx 0` near *every*
	outer edge at once. All 12 pillars sit within
	:attr:`UserInputs.pillar_edge_margin` of an outer edge (see
	``fenicsoft.mesh_geometries.microtissue_pillars``'s module docstring,
	section 1), so this suppresses cells along the tissue's *entire* clamped
	perimeter -- not merely in small local disks around each pillar's own
	axis, which a naive per-pillar distance profile would give (an earlier
	version of this function used
	:func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_points`
	for exactly that, and was corrected after inspecting a render showing
	cells populating almost the entire gel except those small disks, not the
	tissue's actual central region). This also replaces the earlier design
	that carved out a hard, separately tagged geometric "quiescent" subdomain
	around each pillar (see ``fenicsoft.mesh_geometries.microtissue_pillars``'s
	module docstring, section 2, for why that was dropped): here, the *entire*
	gel mesh -- one connected domain, no razor-thin buffer shell to mesh --
	gets a single scalar field that is simply small near the perimeter.

	Args:
	    mesh (dolfin.Mesh): The computational domain mesh (the whole
	        assembled gel + pillars mesh, though :math:`\phi_c` is only ever
	        read by the gel's active-material operators).
	    user_inputs (UserInputs): Configuration dataclass with the
	        :math:`\phi_c(\mathbf{x})` profile parameters and the geometry's
	        own dimensions (needed to recompute the interior rectangle's bounds).

	Returns:
	    dolfin.Function: The interpolated, spatially varying cell-fraction
	    field, with values strictly within :math:`[0, \text{cell\_fraction\_max}]`
	    (see :func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_rectangle_interior`
	    for why negative values are impossible by construction).
	"""
	geometry = _build_geometry(user_inputs)
	m = user_inputs.cell_boundary_margin
	lx = geometry.total_length_x
	w = geometry.width_y

	phi_c = fenicsoft.materials.cell_fraction.from_distance_to_rectangle_interior(
		mesh,
		x_bounds=(m, lx - m),
		y_bounds=(m, w - m),
		max_val=user_inputs.cell_fraction_max,
		transition_eps=user_inputs.cell_transition_eps,
		family=user_inputs.cell_fraction_family,
		degree=user_inputs.cell_fraction_degree,
	)
	phi_c.rename(user_inputs.cell_fraction_name, user_inputs.cell_fraction_name)
	return phi_c


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
	fiber_init_fun: Optional[dolfin.Function] = None,
) -> dolfin_mech.problems.Problem:
	"""Initialize the monophasic hyperelastic problem, function spaces and step.

	Args:
	    mesh (dolfin.Mesh): The computational domain mesh.
	    domains_mf (dolfin.MeshFunction): Subdomain (volume) markers, from
	        :class:`fenicsoft.mesh_geometries.MicrotissuePillarsMarker`.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    points_mf (dolfin.MeshFunction): Point markers (unused here).
	    user_inputs (UserInputs): Configuration dataclass.
	    fiber_init_fun (dolfin.Function, optional): A pre-built fiber
	        orientation field to attach directly as the problem's *known*
	        (not solved) ``f0`` field -- mirroring dolfin_mech's own
	        known-field idiom for a-priori-known data (see
	        ``dolfin_mech.problems.PoroHyperelasticity.init_known_porosity``,
	        which stores a provided ``dolfin.Function`` as-is rather than
	        copying it into a subsol): "if a Function is given, use it
	        directly; otherwise build a fresh one". Used by Stage B
	        (``playground_uniaxial_release.initialise_problem``) to seed
	        ``problem.f0`` from Stage A's converged, remodeled fiber field
	        instead of a fresh random orientation. Defaults to None (a fresh
	        randomised field is built via :func:`build_fiber_field`).

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem container, with a
	    single displacement sub-solution, a single loading step, and the
	    *known* (non-subsol) ``f0``/``f0_initial``/``cell_fraction`` fields
	    consumed by the cellular active-stress material (see :func:`build_materials`).
	"""
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)

	# Build every dolfin_mech load step up front (mirrors
	# hill_cylinder_remodelling/playground_hill_type_remodel.py's own
	# initialise_problem): step 0 is the activation ramp, step 1 is the
	# constant-activation hold during which fiber remodeling actually runs
	# (see UserInputs.steps and set_weak_form_and_bcs below).
	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	# "Known" (not solved) cellular fields consumed by the anisotropic active
	# material (see build_materials): mirrors dolfin_mech's own known-field
	# idiom for a-priori-known porosity (``dolfin_mech.problems.
	# PoroHyperelasticity.init_known_porosity``, which stores a provided
	# ``dolfin.Function`` directly rather than copying it into a subsol)
	# instead of a bespoke ad-hoc convention.
	if fiber_init_fun is not None:
		problem.f0 = fiber_init_fun
		problem.f0_initial = dolfin.Function(fiber_init_fun.function_space())
		problem.f0_initial.assign(fiber_init_fun)
		problem.f0_initial.rename(user_inputs.fiber_initial_name, user_inputs.fiber_initial_name)
	else:
		problem.f0, problem.f0_initial = build_fiber_field(mesh, user_inputs)

	problem.cell_fraction = build_cell_fraction_field(mesh, user_inputs)

	return problem


def build_materials(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	activation_configs: Optional[Sequence[Any]] = None,
) -> Tuple[
	fenicsoft.materials.CompositeConstitutiveLaw,
	fenicsoft.materials.CompositeConstitutiveLaw,
	ActiveMaterial,
]:
	r"""Build the gel and pillar hyperelastic constitutive laws.

	The passive Neo-Hookean isochoric law plus a quadratic volumetric penalty
	(parametrized directly from the (kappa, shear modulus) pairs reported in
	Mostert et al. (2026), Supplementary Table 2, via
	:meth:`fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus`) is
	shared by **every** gel sub-volume -- plus an anisotropic Hill-type active
	fiber term (:mod:`fenicsoft.materials.cell.active.aniso`), built from the
	*known* fields attached to ``problem`` by :func:`initialise_problem`
	(``problem.f0``, ``problem.cell_fraction``). ``problem.cell_fraction`` is
	itself a spatially varying field (see :func:`build_cell_fraction_field`),
	small near every pillar and saturating away from them, so there is no
	separate "quiescent" material or subdomain to build: the same composite
	material applies everywhere in the gel, and the active term's own local
	weight already suppresses contraction near the pillars (see the module
	docstring, section 3).

	The pillars remain purely passive: no active term, no fibers, no cells --
	they stay rigid PDMS supports with :math:`\mathbf{u}_s` as their only
	unknown, exactly as scoped in ``ISSUE_64_description.md``.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem providing the
	        shared kinematics, step bookkeeping (``problem.steps``, the two
	        steps built by :func:`initialise_problem` from
	        :attr:`UserInputs.steps`) and known fields (``problem.f0``,
	        ``problem.cell_fraction``) the gel's active material is built from.
	    user_inputs (UserInputs): Configuration dataclass with the gel/pillar
	        (kappa, shear modulus) pairs and the active-material parameters.
	    activation_configs (Optional[Sequence[Any]]): Override for the active
	        material's per-step ``ActivePowerConfig`` schedule. Defaults to
	        None, which builds Stage A's own two-step ramp
	        (:attr:`UserInputs.activation_ini` -> :attr:`UserInputs.activation_fin`
	        over step 0) then hold (constant :attr:`UserInputs.activation_fin`
	        over step 1) schedule. Passed explicitly by
	        ``playground_uniaxial_release.set_weak_form_and_bcs`` to instead
	        get a single ``ActivePowerConfig.constant(k_step=0, ...)`` --
	        Stage B has no ramp phase, since it inherits Stage A's already
	        fully activated state and applies continuous full contractile
	        loading from ``t=0`` (see that function's module docstring).

	Returns:
	    Tuple[fenicsoft.materials.CompositeConstitutiveLaw,
	    fenicsoft.materials.CompositeConstitutiveLaw, ActiveMaterial]: The
	    ``(gel_material, pillar_material, active_material)`` constitutive
	    laws -- ``gel_material`` already includes ``active_material`` as one
	    of its components; ``active_material`` is also returned standalone
	    since :func:`set_weak_form_and_bcs` needs it directly to wire the
	    fiber-remodeling QOI trigger.
	"""
	gel_iso_params = fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus(mu=user_inputs.gel_shear_modulus)
	gel_vol_params = fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=user_inputs.gel_kappa)
	passive_gel_material = fenicsoft.materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=gel_iso_params, name=user_inputs.gel_isochoric_name
	) + fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=gel_vol_params, name=user_inputs.gel_volumetric_name
	)

	if activation_configs is None:
		# Default (Stage A): step 0 is a 0% -> 100% activation ramp
		# (UserInputs.steps[0]); step 1 is a constant 100% hold
		# (UserInputs.steps[1]), during which fiber remodeling (gated on
		# activation > remodel_threshold, see set_weak_form_and_bcs) is
		# expected to actually progress -- see the module docstring, section
		# 3, and the UserInputs.steps docstring.
		activation_configs = [
			ActivePowerConfig.ramp(k_step=0, ini=user_inputs.activation_ini, fin=user_inputs.activation_fin),
			ActivePowerConfig.constant(k_step=1, value=user_inputs.activation_fin),
		]

	active_params = ActiveParams(
		phi_c=problem.cell_fraction,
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

	pillar_iso_params = fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus(
		mu=user_inputs.pillar_shear_modulus
	)
	pillar_vol_params = fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=user_inputs.pillar_kappa)
	pillar_material = fenicsoft.materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=pillar_iso_params, name=user_inputs.pillar_isochoric_name
	) + fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=pillar_vol_params, name=user_inputs.pillar_volumetric_name
	)

	return gel_material, pillar_material, active_material


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Assemble the two-material hyperelastic weak form and the Stage A Dirichlet clamp.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: The problem with all material operators
	    (gel, pillar), the fiber-remodeling QOI trigger, and the
	    all-pillars-clamped Dirichlet constraint registered. There is no
	    external Neumann load: the active material's own contraction is the
	    sole driving mechanism (see the module docstring, section 2).
	"""
	gel_material, pillar_material, active_material = build_materials(problem, user_inputs)

	# One HyperElasticity operator per (physical-group tag, step) pair --
	# rather than a summed measure across tags, and rather than one operator
	# reused across both steps. This mirrors *two* established conventions
	# at once: dolfin_mech's own multi-material pattern (see
	# ``ProblemHyperElasticity.add_elasticity_operators``, which iterates one
	# ``subdomain_id`` at a time) and the multi-step operator-registration
	# pattern in
	# ``demos/smooth_muscle_cells/monophasic_environment/hill_cylinder_remodelling/playground_hill_type_remodel.py``'s
	# own ``set_weak_form_and_bcs`` (a fresh operator instance built inside
	# ``for step_idx in range(len(problem.steps))`` and registered under that
	# step alone). The gel operators all share ``gel_material`` (passive +
	# active fiber, active weighted locally by the spatially varying
	# ``problem.cell_fraction`` -- see :func:`build_cell_fraction_field`); the
	# pillar-group operators all share ``pillar_material`` (purely passive) --
	# only the *wrapper* operator differs per step, not the underlying
	# material.
	#
	# NB: a fresh operator per step index is not redundant bookkeeping, it is
	# required. dolfin_mech's ``Problem.set_variational_formulation(k_step=N)``
	# sums ``problem.operators`` (permanent, whole-simulation list) plus
	# *only* ``problem.steps[N].operators`` into that step's residual; and
	# ``TimeIntegrator.integrate()`` calls ``operator.set_value_at_t_step(t_step)``
	# (-> ``material.set_k_step(operator.k_step)`` ->
	# ``material.update_time(t_step)``, the hook that pushes the current
	# ActivePowerConfig's ramped/constant value into the active law's
	# ``p_act``) only for the operators belonging to whichever step is
	# currently running. An operator registered under only one step index
	# (e.g. only step 0) would vanish from the residual, and stop being
	# updated, the moment step 1 (the hold) starts -- silently freezing
	# ``p_act`` and dropping the gel/pillar stiffness from the Jacobian for
	# the rest of the run. This is the same underlying mechanism that, in an
	# earlier single-step version of this function, once left every operator
	# permanently un-updated (``k_step`` omitted entirely) and ``p_act`` stuck
	# at 0 forever -- see ISSUE_64_description.md.
	for step_idx in range(len(problem.steps)):
		for marker in _GEL_MARKERS:
			problem.add_operator(
				fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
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
				fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
					disp=problem.displacement_subsol.subfunc,
					disp_test=problem.displacement_subsol.dsubtest,
					material=pillar_material,
					measure=problem.dV(int(marker)),
					k_step=step_idx,
				),
				k_step=step_idx,
			)

	# Stage A ("BMT"): clamp every pillar base -- all sides mechanically
	# restrained, registered under every step (the clamp never releases
	# within Stage A; see playground_uniaxial_release.py for the released
	# Stage B) -- again mirroring hill_cylinder_remodelling's own per-step
	# constraint registration rather than relying on the permanent
	# (``k_step=None``) constraint list.
	for step_idx in range(len(problem.steps)):
		for marker in _PILLAR_BASE_MARKERS:
			problem.add_constraint(
				V=problem.displacement_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=int(marker),
				val=[0.0, 0.0, 0.0],
				k_step=step_idx,
			)

	# No external Neumann load: cellular contraction (the active material's
	# own activation ramp) is the sole driving mechanism for pillar
	# deflection -- see the module docstring, section 2.

	# Fiber remodeling: reuses the callable-QOI trick already established in
	# demos/smooth_muscle_cells/monophasic_environment/hill_cylinder_remodelling
	# (a Python callable, invoked once per converged substep by
	# ``dolfin_mech``'s ``QOI.update_direct`` -- identically on every MPI
	# rank, then averaged, which is idempotent since every rank computes the
	# same scalar) to hook the fiber-orientation ODE update into the
	# TimeIntegrator's loop without any bespoke integrator subclassing.
	remodeler = fenicsoft.materials.fiber_orientation.RemodelTriggerStrain(
		f0_target=problem.f0,
		kinematics=problem.kinematics,
		tau=user_inputs.remodel_tau,
		active_material=active_material,
		remodel_threshold=user_inputs.remodel_threshold,
		# Bootstrap fallback only: RemodelTriggerStrain.__call__ prefers
		# active_material.current_dt (kept in sync every substep by
		# TimeIntegrator.integrate()'s operator.set_dt(dt) call, which
		# propagates via CompositeConstitutiveLaw.set_dt), so this value is
		# only ever read before that first set_dt() call happens -- i.e.
		# effectively never, once the integration loop is running. Sourced
		# from step 0's own init_dt rather than a separate, now-redundant
		# UserInputs field.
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

	problem.displacement_subsol.subfunc.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=problem.displacement_subsol.subfunc[2],
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	# Diagnostic-only probes, mirroring the identical addition to the theta
	# variant (see microtissue_pillars_theta/DESIGN.md, section 14): a real
	# Stage B (theta) run showed a sharp, localized stress concentration --
	# both f0.C.f0 and J spiking together at the curved pillar-hole/gel
	# boundary facing the core -- unrelated to fiber remodeling itself (a
	# gel/pillar stiffness-contrast effect at a curved geometric feature).
	# Added here too so the same check can be run against this, the original
	# vector-f0 variant, which shares the identical mesh/passive+active
	# materials.
	def _max_alignment_potential(_: float) -> float:
		"""Direct-QOI probe: max of f0.C.f0 over the whole mesh."""
		q_expr = dolfin.inner(dolfin.dot(problem.kinematics.C, problem.f0), problem.f0)
		q_dg0 = dolfin.project(q_expr, problem.sfoi_fs)
		return float(q_dg0.vector().max())

	def _min_jacobian(_: float) -> float:
		"""Direct-QOI probe: min of J = det(F) over the whole mesh."""
		j_dg0 = dolfin.project(problem.kinematics.J, problem.sfoi_fs)
		return float(j_dg0.vector().min())

	problem.add_qoi(
		name=user_inputs.qoi_max_alignment_potential_name,
		expr=_max_alignment_potential,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)
	problem.add_qoi(
		name=user_inputs.qoi_min_jacobian_name,
		expr=_min_jacobian,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)
	problem.add_foi(
		name=user_inputs.foi_alignment_potential_name,
		expr=dolfin.inner(dolfin.dot(problem.kinematics.C, problem.f0), problem.f0),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.foi_jacobian_name, expr=problem.kinematics.J, fs=problem.sfoi_fs, update_type="project"
	)

	problem.add_foi(name=user_inputs.fiber_name, expr=problem.f0, fs=problem.vfoi_fs, update_type="project")
	problem.add_foi(
		name=user_inputs.fiber_initial_name, expr=problem.f0_initial, fs=problem.vfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.cell_fraction_name, expr=problem.cell_fraction, fs=problem.sfoi_fs, update_type="project"
	)

	return problem


def solve_problem(
	problem: dolfin_mech.problems.Problem, simulation_paths: fenicsoft.io.SimulationPaths, user_inputs: UserInputs
) -> bool:
	"""Run the Newton-Raphson solve with adaptive time stepping.

	Args:
	    problem (dolfin_mech.problems.Problem): The fully configured problem.
	    simulation_paths (fenicsoft.io.SimulationPaths): Output path bundle.
	    user_inputs (UserInputs): Configuration dataclass with solver settings.

	Returns:
	    bool: True if the integrator reached completion successfully.

	.. note::
	    Logs the wall-clock solve duration (rank 0 only), formatted as
	    ``HHhMMmSSs``, once ``integrator.integrate()`` returns -- independent of
	    convergence outcome, so a diverged/partial run still reports how long it
	    ran before failing. Meant for comparing the f0 (this module) and theta
	    (``playground_biaxial_theta.py``/``playground_uniaxial_release_theta.py``,
	    which both call this same function) variants' compute cost side by side.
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
	simulation_paths: fenicsoft.io.SimulationPaths,
	user_inputs: UserInputs,
) -> None:
	r"""Write the converged displacement and fiber fields as exact-restart checkpoints.

	This is the piece of state ``cut_to_core.py`` needs to perform the
	Stage A -> Stage B mesh cut **without ever running ``dolfin.SubMesh``
	under MPI** (see that script's module docstring for the full rationale):
	Stage A's parallel solve writes these files while still fully
	MPI-distributed (``dolfin.XDMFFile.write_checkpoint`` is a collective,
	partition-agnostic operation -- this is dolfin's ordinary parallel
	restart/checkpoint mechanism, unrelated to the MPI-unsafe ``dolfin.SubMesh``
	path), and a later, deliberately **serial** script re-reads them to do the
	actual geometric cut.

	Writes two files into ``simulation_paths.results_folder``:
	``<checkpoint_displacement_name>.xdmf`` (the converged
	:math:`\mathbf{u}_s`, i.e. ``problem.displacement_subsol.subfunc``) and
	``<checkpoint_fiber_name>.xdmf`` (the converged, possibly remodeled
	:math:`\mathbf{f}_0`, i.e. ``problem.f0``).

	Args:
	    problem (dolfin_mech.problems.Problem): The converged Stage A problem.
	    simulation_paths (fenicsoft.io.SimulationPaths): Stage A's own output
	        path bundle (from :func:`build_mesh`).
	    user_inputs (UserInputs): Configuration dataclass with the checkpoint
	        file stems and field names.
	"""
	fenicsoft.io.write_function_checkpoint(
		problem.displacement_subsol.subfunc,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_displacement_name}.xdmf",
		name=user_inputs.displacement_name,
	)
	fenicsoft.io.write_function_checkpoint(
		problem.f0,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_fiber_name}.xdmf",
		name=user_inputs.fiber_name,
	)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Run the Stage A (BMT, all-clamped) monophasic microtissue simulation.

	Args:
	    user_inputs (UserInputs): Simulation configuration. Defaults to a
	        standard :class:`UserInputs` instance.

	Returns:
	    bool: True if the simulation converged successfully.
	"""
	simulation_paths = build_mesh(user_inputs)
	mesh, domains_mf, boundaries_mf, points_mf = fenicsoft.io.load_mesh_data(
		simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	)

	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)
	problem = set_weak_form_and_bcs(problem, boundaries_mf, user_inputs)

	success = solve_problem(problem, simulation_paths, user_inputs)
	assert success, "Stage A (biaxial clamp) integration failed. Aborting."

	checkpoint_solution(problem, simulation_paths, user_inputs)

	if rank == 0:
		logging.getLogger(__name__).info("Stage A (BMT, all pillars clamped) simulation finished successfully.")

	return success


if __name__ == "__main__":
	fenicsoft.io.configure_logging(rank)

	sim_success = main()

	# Force quit since for large sims tends to get stuck
	# deadlock for longer sims. Needs this to come back to terminal
	import os
	import sys

	# Force print everything "on hold" in the buffer
	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		sys.exit(1)

	os._exit(0)
