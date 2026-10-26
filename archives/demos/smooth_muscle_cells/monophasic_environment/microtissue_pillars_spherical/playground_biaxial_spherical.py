r"""Stage A of the Mostert et al. (2026) microtissue reproduction: biaxial clamp (BMT), scalar fiber-angle formulation.

Reproduces the "biaxially constrained microtissue" (BMT) configuration of
Mostert, D. et al. (2026), *Restoration of structural organization in
engineered cardiac microtissues is promoted by cardiomyocyte beating*, Commun
Biol, https://doi.org/10.1038/s42003-026-10121-2 -- the full 3-patch gel slab
(:class:`MicrotissuePillarsGeometry`) with all twelve supporting micropillars
clamped at their base, i.e. every side of the tissue mechanically restrained.

This demo represents the cellular fiber orientation field as **two** scalar
angles, :math:`(\theta, \phi)` (a genuine, monolithically-coupled pair of
DG0 finite-element subsols) rather than as a three-component unit vector --
the full 3D generalization of the single-angle, in-plane-only
``playground_biaxial_theta.py`` demo (which represents :math:`\mathbf{f}_0`
with a single azimuthal angle :math:`\theta` and an implicit, un-solved
:math:`\phi = \pi/2`). Section 3 below gives the full rationale; in short,
this both sidesteps the unit-norm-preservation bookkeeping a vector
representation needs and lets fiber remodeling be expressed as an ordinary
relaxation PDE contributing directly to the coupled residual/Jacobian,
instead of a separately-triggered, staggered update.

1. Scope: monophasic mechanics, with cellular fibers and remodeling
---------------------------------------------------------------------
This is the *monophasic* environment: the only *solved* unknowns are the
solid displacement :math:`\mathbf{u}_s` and the two scalar fiber angles
:math:`(\theta, \phi)` -- there is still no interstitial pressure
:math:`p_l`, and the cellular volume fraction :math:`\phi_c` is a
*prescribed*, spatially varying field (built by
:func:`build_cell_fraction_field`) rather than a solved PDE field (both
remain deferred to a triphasic follow-up).

Within that constraint, this demo *does* include the paper's actual cellular
physics: each gel patch carries an anisotropic Hill-type active fiber term
(:mod:`fenicsoft.materials.cell.active.aniso`) on top of the passive
isotropic matrix, driven by the fiber orientation reconstructed from
:math:`(\theta, \phi)` via
:func:`fenicsoft.materials.orientation.spherical.f0_from_theta_phi`
(:math:`\mathbf{f}_0 = (\cos\theta\sin\phi,\ \sin\theta\sin\phi,\ \cos\phi)`,
a genuine 3D unit vector by construction, with no separate renormalization
step needed anywhere it is consumed). :math:`(\theta, \phi)` themselves
dynamically **remodel** during the solve via a pair of
:class:`~fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`
operators (see section 3).
The pillars remain purely passive PDMS supports -- no fibers, no cells,
:math:`\mathbf{u}_s` only -- exactly as originally scoped.

Every gel sub-volume shares the same passive matrix and the same composite
(passive + active) material; the pillars are a distinct, much stiffer,
purely passive material. Cellular contraction is **not** restricted to a
geometric subset of the gel: instead, the cellular volume fraction
:math:`\phi_c` entering the active term (section 3) is a smooth function of
position that is small near every pillar and saturates to its bulk value
away from them, so the same active material operates over the *whole* gel
volume with a spatially varying "how many cells are actually here" weight,
rather than a hard on/off geometric switch. Everything is split by the
physical-group tags from :class:`MicrotissuePillarsMarker`, each restricted
via a genuine subdomain-tagged UFL measure ``problem.dV(TAG)``:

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
  -- stiff enough to act as an effectively rigid support without requiring a
  genuine kinematic rigid-body constraint. Each pillar is a genuine
  through-hole in the gel: no cells and no gel material occupy its volume.

Each material is assigned via one
:class:`fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity` operator
per physical-group tag (three gel operators, three pillar-group operators)
rather than a single combined operator per material, mirroring
dolfin_mech's own multi-material convention
(``ProblemHyperElasticity.add_elasticity_operators`` iterates one
``subdomain_id`` at a time).

2. Boundary conditions and loading
--------------------------------------
**Dirichlet:** :math:`\mathbf{u}_s = \mathbf{0}` on all twelve pillar bases
(``PILLAR_BASE_SIDE_LEFT``, ``PILLAR_BASE_CORE``, ``PILLAR_BASE_SIDE_RIGHT``,
four pillars per group) -- the "all sides clamped" biaxial configuration.
Neither :math:`\theta` nor :math:`\phi` carries a Dirichlet condition of its
own: both are genuine subsols defined and solved for over the *whole* mesh
(gel and pillars alike, see section 3), so they need a well-posed governing
equation everywhere but no boundary constraint.

**Loading:** there is no external Neumann load. The only driving mechanism
is the active fiber material's own contraction (section 3), scheduled over
**two** ``dolfin_mech`` load steps (:attr:`UserInputs.steps`), in real physical
seconds: step 0 ramps activation from :attr:`UserInputs.activation_ini` to
:attr:`UserInputs.activation_fin` over 600 s (10 minutes); step 1 then holds
activation constant at :attr:`UserInputs.activation_fin` for the remainder,
so steps 0+1 together approximate the manuscript's own reported "remodeling
step of 24h under biaxial constraints" (Supplementary Methods), giving fiber
remodeling (section 3) a comparable physical window to the one the
manuscript itself uses. The resulting internal contractile stress in the
cell zone, reacted against the clamped pillar bases, produces the pillar
deflection -- this is what the paper's cells actually do.

3. Cellular fibers, active stress and remodeling via two scalar angles
------------------------------------------------------------------------
Every gel operator uses a composite material: the passive isotropic law
from section 1, plus an anisotropic Hill-type active stress term
(:class:`fenicsoft.materials.cell.active.aniso.law.Constitutive`) built from

* :func:`build_cell_fraction_field` -- the cellular volume fraction
  :math:`\phi_c(\mathbf{x})`, a spatially varying ``dolfin.Function`` built
  by :func:`fenicsoft.materials.cell_fraction.from_distance_to_rectangle_interior`:
  a smoothed step, saturating to :attr:`UserInputs.cell_fraction_max` deep
  within a shrunken interior rectangle (inset by
  :attr:`UserInputs.cell_boundary_margin` from every outer edge of the
  assembled 3-patch footprint) and falling to :math:`\approx 0` near *every*
  outer edge at once. Since all 12 pillars sit within
  :attr:`UserInputs.pillar_edge_margin` of an outer edge, this suppresses
  cells along the tissue's entire clamped perimeter, not merely in small
  disks around each individual pillar. This single field is shared by all
  three gel operators;
* :math:`(\theta, \phi)`'s own *initial condition*, seeded directly and
  isotropically over the sphere via
  :func:`fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0`
  -- one independent, per-cell isotropic draw for each subsol, with no
  intermediate vector-field construction needed (see that function's own
  docstring, and ``fenicsoft.materials.orientation.spherical``'s module
  docstring section 4, for why the direct route is preferred here, unlike
  the single-angle 2D demo's own "build a vector field, then take its angle"
  seeding);
* a two-step activation schedule (:attr:`UserInputs.steps`), in real
  physical seconds: a ramp (:attr:`UserInputs.activation_ini` /
  :attr:`UserInputs.activation_fin`) over 600 s (10 min, load step 0), then a
  constant hold at :attr:`UserInputs.activation_fin` over the remainder of
  the schedule (load step 1) -- the simulation's sole driving load
  (section 2).

**Why two scalar angles instead of a unit vector.** :math:`\mathbf{f}_0`
only ever needs to encode a 3D *direction*; a full 3-component vector
carries one redundant degree of freedom per element (the unit-norm
constraint) that has to be actively preserved every time the field is
projected, averaged, or updated. Two scalars :math:`(\theta, \phi)` have no
such constraint: reconstructing
:math:`\mathbf{f}_0 = (\cos\theta\sin\phi, \sin\theta\sin\phi, \cos\phi)` via
:func:`fenicsoft.materials.orientation.spherical.f0_from_theta_phi` (a plain UFL
expression, consumed directly wherever :class:`ActiveParams` expects an
:math:`\mathbf{f}_0`, since ``Parameters.f0`` is already typed ``UflExpr``
rather than requiring a ``dolfin.Function``) is unit-norm by construction, at
every point, with no projection or renormalization needed at all.

**Monolithic remodeling.** :math:`\theta` and :math:`\phi` are each
registered as a genuine scalar DG0 subsol (:func:`initialise_problem`'s
``problem.theta_subsol``/``problem.phi_subsol``), and their *coupled*
relaxation-ODE dynamics are contributed to the coupled weak form via a pair of
:class:`~fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`
operators -- two instances (one per angle)
per (physical-group marker, load step) pair, registered over the *whole*
mesh (gel and pillar markers alike, see :func:`set_weak_form_and_bcs`),
exactly like the ``HyperElasticity`` operators driving :math:`\mathbf{u}_s`.
All three unknowns (:math:`\mathbf{u}_s`, :math:`\theta`, :math:`\phi`) are
therefore advanced by the *same* Newton solve, in lockstep, every nonlinear
iteration -- unlike a staggered scheme in which the fiber field is only
updated once a displacement increment has already fully converged, and
which then leaves that converged increment briefly out-of-equilibrium with
respect to the just-updated fiber direction until the next iteration.
:attr:`UserInputs.remodel_tau` controls the same characteristic relaxation
time constant a vector representation would use, shared by both angles (see
``OrientationChange``'s own docstring, in
``fenicsoft.operators.cell.rotation.orientation_change``, for why there is no
physical reason for :math:`\theta` and :math:`\phi` to relax at different rates).

.. warning::
    **Diagnostics.** Because :math:`(\theta, \phi)` is only defined modulo
    the head/tail (nematic) symmetry
    :math:`\mathbf{f}_0(\theta,\phi) = -\mathbf{f}_0(\theta+\pi, \pi-\phi)`
    (``fenicsoft.materials.orientation.spherical``'s module docstring, section
    2), the raw subsol values are not directly interpretable in ParaView:
    two neighbouring elements whose true orientations agree can differ
    substantially in their raw :math:`(\theta, \phi)` values, giving a
    mottled appearance with no visible large-scale pattern even when the
    underlying, properly-wrapped orientation field is smooth.
    :func:`set_weak_form_and_bcs` therefore also exports
    :func:`fenicsoft.materials.orientation.spherical.canonical_theta_phi_degrees`
    (a branch-collapsed, degrees-valued display angle pair, with its own
    remaining single branch cut at the equator -- see that function's own
    docstring) as the ``theta_disp_degrees``/``phi_disp_degrees`` FOIs,
    recommended whenever that cut happens to land inside the region of
    interest. It additionally exports
    :func:`fenicsoft.materials.orientation.spherical.wrapped_theta_degrees`
    (azimuthal-only, ignoring ``phi`` entirely, so it has *no* equator branch
    cut) as the ``theta_wrapped_deg`` FOI -- the safer field to color a
    single ParaView Slice/Plane by, whenever that cut would otherwise land
    inside it.

4. MPI-safe handoff to Stage B
---------------------------------
This script only runs Stage A; it does **not** perform the mesh cut itself.
After the solve converges, :func:`checkpoint_solution` writes
:math:`\mathbf{u}_s`, :math:`\theta`, and :math:`\phi` to XDMF via
:func:`fenicsoft.io.write_function_checkpoint` -- an ordinary, MPI-collective
dolfin checkpoint write, safe to call from a genuinely parallel (``mpirun``)
run. :math:`\theta`/:math:`\phi` are scalar DG0 fields -- genuinely *simpler*
to checkpoint/transfer than an equivalent vector :math:`\mathbf{f}_0` (two
scalars per element, with no unit-norm constraint to preserve across the
transfer). The actual geometric cut (``dolfin.SubMesh`` extraction,
facet-tag projection, and field transfer onto the reduced mesh) happens in a
**separate, deliberately serial** script, ``cut_to_core_theta.py`` -- see its
module docstring for why ``dolfin.SubMesh`` must never run under MPI, and
``playground_uniaxial_release_theta.py``'s module docstring for the full
three-script pipeline (``playground_biaxial_theta.py`` -> ``cut_to_core_theta.py``
-> ``playground_uniaxial_release_theta.py``).

.. note::
    **Confirmed vs. still-placeholder geometric/material assumptions.**
    The micropillar shaft/lid dimensions (:attr:`UserInputs.pillar_radius`,
    :attr:`UserInputs.pillar_lid_radius`, :attr:`UserInputs.pillar_height`),
    the gel/pillar (kappa, shear modulus) pairs, and the 12-pillar (4 corner
    + 8 edge-post) count are confirmed/matched against the manuscript. Still
    **not** confirmed: the gel thickness (:attr:`UserInputs.gel_thickness_z`), the pillar edge margin
    (:attr:`UserInputs.pillar_edge_margin`,
    chosen only to satisfy :class:`MicrotissuePillarsGeometry`'s own
    geometric-consistency validation, not fit to any specific micrograph),
    and the :math:`\phi_c(\mathbf{x})` profile parameters
    (:attr:`UserInputs.cell_boundary_margin`,
    :attr:`UserInputs.cell_transition_eps`,
    :attr:`UserInputs.cell_fraction_max`) -- all modeling choices, not
    measured quantities. :attr:`UserInputs.active_lmbda_opt` and
    :attr:`UserInputs.active_width` (the Force-Length Gaussian's shape
    parameters) remain untuned, since the manuscript's own Force-Length
    relation (Suppl. Eq. for :math:`f_i(\varepsilon)`, Table 2's
    :math:`\varepsilon_0`/:math:`\varepsilon_1`) is not a Gaussian and does
    not map onto this Hill-type model's parameterization directly.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import dolfin
import dolfin_mech
import numpy as np

import fenicsoft
import fenicsoft.materials.orientation.spherical as spherical_mod
import fenicsoft.operators.cell.rotation.orientation_change as orientation_change_op
from fenicsoft import integration
# Archived law: import it from the repository root (archives/ is not installed).
import sys  # noqa: E402
_REPO_ROOT = str(Path(__file__).resolve().parents[5])
if _REPO_ROOT not in sys.path:
	sys.path.insert(0, _REPO_ROOT)
from archives.src.fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig  # noqa: E402
from archives.src.fenicsoft.materials.cell.active.aniso.law import Constitutive as ActiveMaterial  # noqa: E402
from archives.src.fenicsoft.materials.cell.active.aniso.law import Parameters as ActiveParams  # noqa: E402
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
	    core_length_x (float):
	        Extent along x of the core patch, in meters. Sized together with
	        ``side_length_x`` so the assembled tissue matches the paper's
	        875 um BMT footprint by default.
	    width_y (float): Extent along y of every patch, in meters.
	    gel_thickness_z (float):
	        Gel slab thickness, in meters (placeholder, see the module docstring).
	    pillar_radius (float):
	        Micropillar shaft radius, in meters (37.5 um, from the manuscript's 75 um shaft diameter).
	    pillar_lid_radius (float):
	        Micropillar anchoring-lid radius, in meters (62.5 um, from the manuscript's 125 um lid diameter).
	    lid_thickness (float):
	        Micropillar lid thickness along z, in meters (placeholder -- not given in the manuscript,
	        see the module docstring).
	    pillar_height (float):
	        Total micropillar length (shaft + lid), in meters (200 um, from the manuscript),
	        measured from its clamped base up to the gel's top face.
	    pillar_edge_margin (float):
	        Inset distance from every outer edge of the assembled 3-patch rectangle to the
	        nearest pillar center, shared by all 12 pillars (placeholder, chosen to satisfy the
	        geometry's own consistency validation -- see the module docstring).
	    mesh_min_size (float):
	        Global minimum mesh element size, in meters -- a floor fine enough to resolve
	        ``lid_thickness`` with a few element layers, though that resolution is only *forced*
	        locally (see ``mesh_refine_*`` below); the bulk gel relaxes up to ``mesh_max_size``.
	    mesh_max_size (float):
	        Global maximum mesh element size, in meters -- the element size in the bulk gel,
	        away from every pillar; sized as ``gel_thickness_z / 3`` so the (thin) gel slab is
	        resolved by ~3 element layers through its own thickness even far from any local
	        refinement zone.
	    mesh_refine_min_size (float):
	        Element size held within ``mesh_refine_dist_min`` of each pillar's lid-top face
	        (see :func:`build_mesh`), in meters.
	    mesh_refine_dist_min (float):
	        Distance from a pillar's lid-top face within which the element size is held at
	        ``mesh_refine_min_size``, in meters.
	    mesh_refine_dist_max (float):
	        Distance from a pillar's lid-top face at which the element size has grown back to
	        ``mesh_max_size``, in meters.

	    displacement_family (str): Finite element family for the displacement subsol.
	    displacement_name (str): Name given to the displacement subsol.
	    displacement_degree (int): Polynomial degree for the displacement field.
	    foi_degree (int): Polynomial degree for the fields of interest.
	    quadrature_degree (int): Polynomial degree for the quadrature.

	    gel_kappa (float): Gel isotropic matrix bulk modulus, in Pa (Suppl. Table 2).
	    gel_shear_modulus (float): Gel isotropic matrix shear modulus, in Pa (Suppl. Table 2).
	    pillar_kappa (float): Micropillar (PDMS) bulk modulus, in Pa (Suppl. Table 2).
	    pillar_shear_modulus (float): Micropillar (PDMS) shear modulus, in Pa (Suppl. Table 2).

	    fiber_name (str):
	        Name given to the reconstructed :math:`\mathbf{f}_0(\theta, \phi)` FOI and to
	        the (unused-after-seeding) live fiber field.
	    fiber_initial_name (str):
	        Name given to the reconstructed :math:`\mathbf{f}_0(\theta_{initial}, \phi_{initial})`
	        FOI, for a before/after comparison against ``fiber_name`` in ParaView.
	    orientation_random_seed (int):
	        Base seed passed to
	        :func:`fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0`
	        for the shared ``(theta, phi)`` initial-condition draw. Controls
	        reproducibility only -- see that function's own docstring for why its
	        per-cell, global-index-keyed draws make the resulting field independent
	        of the mesh's MPI partitioning for any fixed seed.

	    cell_fraction_max (float):
	        The cellular volume fraction :math:`\phi_c` deep in the tissue's interior (monophasic
	        simplification: a prescribed spatial profile, not a solved PDE unknown, see the
	        module docstring section 3).
	    cell_boundary_margin (float):
	        Inset, in meters, from every outer edge of the assembled 3-patch rectangle within
	        which :math:`\phi_c` is suppressed entirely -- the interior rectangle's own edge for the
	        :math:`\phi_c(\mathbf{x})` profile built by :func:`build_cell_fraction_field`
	        (placeholder, see the module docstring, section 3).
	    cell_transition_eps (float):
	        Transition width :math:`\epsilon` controlling how sharply :math:`\phi_c` falls from
	        :attr:`cell_fraction_max` to 0 across the interior rectangle's own boundary (placeholder).
	    cell_fraction_family (str):
	        Finite element family for the :math:`\phi_c(\mathbf{x})` field. Defaults to "DG"
	        (Discontinuous Galerkin).
	    cell_fraction_degree (int):
	        Polynomial degree for the :math:`\phi_c(\mathbf{x})` field. Defaults to 0 (constant per element).
	    cell_fraction_name (str): Name given to the cellular volume fraction FOI.
	    active_f_max (float):
	        Maximal unit-cell active force :math:`f_{max}` of the Hill-type active stress law, in Pa.
	        See the class-level in-line comment above :attr:`active_f_max`'s own definition for the
	        manuscript's calibrated cFB reference (160 kPa) vs. beating-co-culture (~16 kPa)
	        values and how that choice was made for this demo.
	    active_lmbda_opt (float):
	        Optimal fiber stretch :math:`\lambda_{opt}` of the Force-Length Gaussian relationship
	        (placeholder).
	    active_width (float):
	        Width parameter :math:`W` of the Force-Length Gaussian relationship (placeholder).
	    activation_ini (float):
	        Initial value of the cellular activation ramp (0 to 1), standing in for the deferred
	        cell-contraction PDE term.
	    activation_fin (float): Final value of the cellular activation ramp.

	    activation_configs (Sequence[Any]):
	        Active material's per-step ``ActivePowerConfig`` schedule: Stage A's own two-step
	        ramp (:attr:`activation_ini` -> :attr:`activation_fin` over step 0) then hold
	        (constant :attr:`activation_fin` over step 1) schedule.

	    gel_isochoric_name (str):
	        Name given to the gel's isochoric Neo-Hookean constitutive-law component.
	    gel_volumetric_name (str):
	        Name given to the gel's volumetric-penalty constitutive-law component.
	    active_material_name (str):
	        Name given to the gel's active fiber constitutive-law component.
	    pillar_isochoric_name (str):
	        Name given to the pillar's isochoric Neo-Hookean constitutive-law component.
	    pillar_volumetric_name (str):
	        Name given to the pillar's volumetric-penalty constitutive-law component.

	    remodel_tau (float):
	        Characteristic time constant :math:`\tau` (seconds) of the fiber-remodeling relaxation ODE
	        contributed by a pair of
	        :class:`~fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`
	        operators, shared by both ``theta`` and ``phi`` (see that class's own docstring for why
	        there is no physical reason for them to
	        relax at different rates). Set to 3600 s (1 hour), grounded in the mechanobiology
	        literature on smooth-muscle/stress-fiber realignment under sustained mechanical
	        stimulus: actin stress fibers reorient within ~15 minutes, and the *majority* of cells
	        complete body-axis reorientation within 1-3 hours of stretch (see e.g. Hayakawa, Sato &
	        Obinata (2001), *J Cell Biol*, on A10 smooth-muscle-derived cells). A first-order
	        relaxation with :math:`\tau` = 1 h reaches ~63% alignment after 1 h, ~86% after 2 h, and
	        ~95% after 3 h -- consistent with that reported window.

	    steps (Sequence[fenicsoft.integration.Step]):
	        The two dolfin_mech load steps driving Stage A, in real physical seconds.
	        Step 0 is the activation ramp (:attr:`activation_ini` -> :attr:`activation_fin`) over
	        600 s (10 minutes). Step 1 is the constant-activation hold at :attr:`activation_fin`,
	        giving fiber remodeling a physical window comparable to the one the manuscript itself
	        uses before its own release step.

	    qoi_disp_z_name (str): Name given to the core-top-center vertical displacement QOI.
	    qoi_cellular_activation_name (str): Name given to the cellular-activation QOI.
	    qoi_max_alignment_potential_name (str):
	        Name given to the direct-QOI probe tracking the maximum alignment potential (i.e., maximum
	        fiber stretch squared, :math:`\mathbf{f}_0 \cdot \mathbf{C} \cdot \mathbf{f}_0`) across
	        the entire mesh.
	    qoi_min_jacobian_name (str):
	        Name given to the direct-QOI probe tracking the minimum determinant of the deformation
	        gradient (:math:`J = \det(\mathbf{F})`) across the mesh, used to monitor element
	        volume-inversion status.
	    cell_cauchy_name (str):
	        Name given to the active cellular Cauchy stress tensor FOI.
	    gel_cauchy_name (str):
	        Name given to the gel's total composite (passive matrix + active fiber) Cauchy stress tensor FOI.

	    checkpoint_displacement_name (str):
	        File stem (no ``.xdmf`` suffix) for the converged displacement field's exact-restart
	        checkpoint, written by :func:`checkpoint_solution` into ``simulation_paths.results_folder``
	        (Stage A) or ``simulation_paths.mesh_folder`` (Stage B, post-cut -- see
	        ``cut_to_core_theta.py``). Read back by :func:`fenicsoft.io.read_function_checkpoint`.

	    theta_name (str): Name given to the azimuthal fiber-angle subsol and its FOI.
	    theta_family (str):
	        Finite element family for ``theta`` (must be a cell-wise constant space, matching
	        ``phi_family`` and :math:`\mathbf{f}_0`'s own DG0 space -- see
	        ``fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0``, which seeds
	        both angles on the *same* function space, and :func:`initialise_problem`'s own
	        consistency assertion between the two).
	    theta_degree (int): Polynomial degree for ``theta`` (0 for DG0). Must match ``phi_degree``.
	    checkpoint_theta_name (str):
	        File stem for the (possibly remodeled) azimuthal-angle field's exact-restart
	        checkpoint, written/read the same way as ``checkpoint_displacement_name``.
	    theta_initial_name (str):
	        Name given to the persistent, never-mutated copy of ``theta``'s own seeded initial
	        condition, kept only for FOI comparison against the converged/remodeled ``theta``.
	    theta_degrees_name (str):
	        Name given to the raw (not branch-collapsed) ``theta``, converted to degrees, FOI.
	    theta_initial_degrees_name (str):
	        Same raw-degrees conversion applied to ``problem.theta_initial`` instead of the live
	        subsol, for a fair before/after comparison in ParaView.

	    phi_name (str): Name given to the polar fiber-angle subsol and its FOI.
	    phi_family (str):
	        Finite element family for ``phi``. Must match ``theta_family`` -- see
	        :attr:`theta_family`'s own docstring for why.
	    phi_degree (int): Polynomial degree for ``phi`` (0 for DG0). Must match ``theta_degree``.
	    checkpoint_phi_name (str):
	        File stem for the (possibly remodeled) polar-angle field's exact-restart checkpoint,
	        written/read the same way as ``checkpoint_theta_name`` (into its own, distinct file --
	        see :func:`checkpoint_solution`).
	    phi_initial_name (str):
	        Name given to the persistent, never-mutated copy of ``phi``'s own seeded initial
	        condition, kept only for FOI comparison against the converged/remodeled ``phi``.

	    theta_disp_degrees_name (str):
	        Name given to the branch-collapsed, degrees-valued display azimuthal angle FOI (see
	        the module docstring, section 3, "Diagnostics"), from
	        :func:`fenicsoft.materials.orientation.spherical.canonical_theta_phi_degrees`.
	    phi_disp_degrees_name (str):
	        Name given to the branch-collapsed, degrees-valued display polar angle FOI (companion
	        to ``theta_disp_degrees_name``, same source function).
	    theta_disp_degrees_initial_name (str):
	        Same branch-collapsed, degrees-valued conversion applied to ``problem.theta_initial``
	        instead of the live subsol, for a fair before/after comparison in ParaView.
	    phi_disp_degrees_initial_name (str):
	        Same as ``theta_disp_degrees_initial_name``, applied to ``problem.phi_initial``.
	    theta_wrapped_degrees_name (str):
	        Name given to the azimuthal-only, period-pi display angle FOI (see
	        :func:`fenicsoft.materials.orientation.spherical.wrapped_theta_degrees` and its own
	        module docstring, section 5), from that same function. Unlike
	        ``theta_disp_degrees_name``, ignores ``phi`` entirely, so it has no
	        equator-crossing branch cut -- the field to color by when inspecting a single
	        ParaView Slice/Plane (see that function's own docstring for why).
	    theta_wrapped_degrees_initial_name (str):
	        Same azimuthal-only wrap applied to ``problem.theta_initial`` instead of the live
	        subsol, for a fair before/after comparison in ParaView.

	    foi_jacobian_name (str):
	        Name given to the deformation-gradient-determinant (:math:`J = \det(\mathbf{F})`) FOI.

	    solver_parameters (Dict[str, Any]):
	        ``dolfin_mech`` Newton solver parameters. ``"sol_tol"`` is indexed **once per subsol**, in
	        registration order (``displacement_subsol`` first, ``theta_subsol`` second, ``phi_subsol``
	        third, see :func:`initialise_problem`), so this problem's three-subsol solution space
	        needs a three-entry list -- currently just reusing displacement's own ``1e-6`` value for
	        ``theta``/``phi`` as an untuned placeholder (both are dimensionless angles in radians, not
	        a length in meters, so the "right" tolerance is not necessarily the same order of
	        magnitude; revisit once real Newton convergence behavior for this three-subsol problem is
	        observed).
	    integrator_parameters (Dict[str, Any]): dolfin_mech adaptive time-stepping parameters.
	"""

	project_prefix: Path = Path("./outputs_biaxial_spherical")
	stem_name: str = "microtissue_biaxial_spherical"
	stem_mesh_name: str = "microtissue_pillars_mesh"
	regenerate_mesh: bool = True

	side_length_x: float = 250e-6
	core_length_x: float = 375e-6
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

	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	displacement_degree: int = 2
	foi_degree: int = 0
	quadrature_degree: int = 4

	gel_kappa: float = 1417.0
	gel_shear_modulus: float = 1700.0
	pillar_kappa: float = 833.0e3
	pillar_shear_modulus: float = 385.0e3

	fiber_name: str = "fiber_orientation"
	fiber_initial_name: str = "fiber_orientation_initial"
	orientation_random_seed: int = 0

	cell_fraction_max: float = 0.05
	cell_boundary_margin: float = pillar_edge_margin - 0.8 * pillar_edge_margin
	cell_transition_eps: float = 20e-6
	cell_fraction_family: str = "DG"
	cell_fraction_degree: int = 0
	cell_fraction_name: str = "cell_fraction"
	active_f_max: float = 20e3
	active_lmbda_opt: float = 1.05
	active_width: float = 0.3
	activation_ini: float = 0.0
	activation_fin: float = 1.0

	activation_configs = [
		ActivePowerConfig.ramp(k_step=0, ini=activation_ini, fin=activation_fin),
		ActivePowerConfig.constant(k_step=1, value=activation_fin),
	]

	gel_isochoric_name: str = "gel_isochoric"
	gel_volumetric_name: str = "gel_volumetric"
	active_material_name: str = "gel_fibers"
	pillar_isochoric_name: str = "pillar_isochoric"
	pillar_volumetric_name: str = "pillar_volumetric"

	remodel_tau: float = 3600.0

	steps: Sequence[integration.Step] = field(
		default_factory=lambda: (
			integration.Step(duration=600.0, init_dt=30.0, min_dt=5.0),  # step 0: 0% -> 100% ramp, 10 min
			# integration.Step(duration=30.0, init_dt=30.0, min_dt=5.0),  # debug one step
			integration.Step(duration=42000.0, init_dt=500.0, min_dt=20.0),
			# integration.Step(duration=100.0, init_dt=100.0, min_dt=10.0),  # debug one step
		)
	)

	qoi_disp_z_name: str = "core_top_center_disp_z"
	qoi_cellular_activation_name: str = "cellular_activation"
	qoi_max_alignment_potential_name: str = "max_alignment_potential"
	qoi_min_jacobian_name: str = "min_jacobian"
	cell_cauchy_name: str = "cell_cauchy"
	gel_cauchy_name: str = "gel_cauchy"

	checkpoint_displacement_name: str = "checkpoint_displacement"

	theta_name: str = "fiber_angle_theta"
	theta_family: str = "DG"
	theta_degree: int = 0
	checkpoint_theta_name: str = "checkpoint_theta"
	theta_initial_name: str = "fiber_angle_theta_initial"
	theta_degrees_name: str = "fiber_angle_theta_deg"
	theta_initial_degrees_name: str = "fiber_angle_theta_initial_deg"

	phi_name: str = "fiber_angle_phi"
	phi_family: str = "DG"
	phi_degree: int = 0
	checkpoint_phi_name: str = "checkpoint_phi"
	phi_initial_name: str = "fiber_angle_phi_initial"

	theta_disp_degrees_name: str = "fiber_angle_theta_display_deg"
	phi_disp_degrees_name: str = "fiber_angle_phi_display_deg"
	theta_disp_degrees_initial_name: str = "fiber_angle_theta_display_deg_initial"
	phi_disp_degrees_initial_name: str = "fiber_angle_phi_display_deg_initial"
	theta_wrapped_degrees_name: str = "fiber_angle_theta_wrapped_deg"
	theta_wrapped_degrees_initial_name: str = "fiber_angle_theta_wrapped_deg_initial"

	foi_jacobian_name: str = "jacobian_field"

	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6, 1e-6, 1e-6],  # theta & phi entries untuned.
			"n_iter_max": 10,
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


def mask_field_to_domains(
	field: dolfin.Function,
	domains_mf: dolfin.MeshFunction,
	keep_markers: Sequence[int],
	fill_value: float = 0.0,
) -> dolfin.Function:
	"""Zero (or fill) a DG0 field's dofs on every cell not tagged with a marker in ``keep_markers``.

	Vectorized: builds the boolean mask and the list of cells-to-mask with numpy,
	then resolves all their dofs in a single ``entity_dofs`` call instead of one
	``cell_dofs`` call per cell. MPI-safe for the same reason as the per-cell loop:
	each process only ever touches its own local cells/dofs, and ``apply("insert")``
	is deterministic on any shared/ghost entries since the written value never
	depends on rank.
	"""
	space = field.function_space()
	mesh = space.mesh()
	dofmap = space.dofmap()
	tdim = mesh.topology().dim()

	keep = set(int(m) for m in keep_markers)
	tags = domains_mf.array()  # local cell markers, one entry per local cell
	mask_out = np.array([t not in keep for t in tags])

	cells_to_mask = np.where(mask_out)[0].astype(np.uintp)
	if cells_to_mask.size > 0:
		dofs_to_zero = dofmap.entity_dofs(mesh, tdim, cells_to_mask)
		local_vec = field.vector().get_local()
		local_vec[dofs_to_zero] = fill_value
		field.vector().set_local(local_vec)

	field.vector().apply("insert")
	return field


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
	extra ``Mesh.Smoothing`` passes are used instead.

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
	surfaces.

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
			fenicsoft.io.convert_msh_to_xdmf(msh_file)
			logging.getLogger(__name__).info(f"Mesh creation completed in {time.time() - begin_t:.2f}s.")

		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	return simulation_paths


def build_cell_fraction_field(
	mesh: dolfin.Mesh, user_inputs: UserInputs, domains_mf: dolfin.MeshFunction
) -> dolfin.Function:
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
	axis, which a naive per-pillar distance profile would give.

	Args:
	    mesh (dolfin.Mesh):
	        The computational domain mesh (the whole assembled gel + pillars mesh, though
	        :math:`\phi_c` is only ever read by the gel's active-material operators).
	    user_inputs (UserInputs):
	        Configuration dataclass with the :math:`\phi_c(\mathbf{x})` profile parameters and
	        the geometry's own dimensions (needed to recompute the interior rectangle's bounds).
	    domains_mf (dolfin.MeshFunction):
	        identifiers to zero (or fill) a DG0 field's dofs on every cell not tagged with a marker in ``keep_markers``.

	Returns:
	    dolfin.Function:
	        The interpolated, spatially varying cell-fraction field, with values strictly within
	        :math:`[0, \phi_{c_{max}}]`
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
	gel_marker_values = [int(m) for m in _GEL_MARKERS]
	phi_c = mask_field_to_domains(phi_c, domains_mf, keep_markers=gel_marker_values, fill_value=0.0)
	phi_c.rename(user_inputs.cell_fraction_name, user_inputs.cell_fraction_name)
	return phi_c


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
	    ran before failing.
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


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Initialize the problem, with ``theta`` and ``phi`` registered as genuine scalar subsols.

	Builds three subsols on the mixed function space -- the vector
	``displacement_subsol`` and the two scalar ``theta_subsol``/``phi_subsol``
	-- plus the known (not solved) ``cell_fraction`` field consumed by the
	active material. Both angle subsols' own initial conditions are seeded
	together from a single isotropic-on-the-sphere draw
	(:func:`fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0`)
	-- see the module docstring, section 3, for why this direct route is
	preferred over building a vector field and taking its angle.

	Args:
	    mesh (dolfin.Mesh): The computational domain mesh (from ``build_mesh``).
	    domains_mf (dolfin.MeshFunction): Subdomain (volume) markers.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    points_mf (dolfin.MeshFunction): Point markers (unused here).
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem:
	        An initialized problem with **three** subsols (displacement, theta, phi), the known
	        ``cell_fraction`` field, and persistent, never-mutated ``problem.theta_initial``/
	        ``problem.phi_initial`` snapshots (for FOI comparison against the converged/remodeled
	        angles), ready for :func:`build_materials_spherical`/:func:`set_weak_form_and_bcs`.

	Raises:
	    AssertionError: If ``user_inputs.phi_family``/``phi_degree`` don't match
	        ``theta_family``/``theta_degree``.
	        :func:`fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0` seeds
	        both angles on one shared function space in a single call, so the two subsols'
	        configured spaces must agree, or the seeded ``init_fun`` handed to
	        ``add_scalar_subsol`` would silently mismatch the space that subsol is actually built
	        on.
	"""
	assert (user_inputs.phi_family, user_inputs.phi_degree) == (user_inputs.theta_family, user_inputs.theta_degree), (
		"phi_family/phi_degree must match theta_family/theta_degree: "
		"sample_isotropic_theta_phi_dg0 seeds both angles on the same shared DG0 function space "
		"in a single call, so the two subsols cannot be configured with different spaces."
	)

	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)

	theta_init_fun, phi_init_fun = spherical_mod.sample_isotropic_theta_phi_dg0(
		mesh, seed=user_inputs.orientation_random_seed, family=user_inputs.theta_family, degree=user_inputs.theta_degree
	)

	problem.theta_subsol = problem.add_scalar_subsol(
		name=user_inputs.theta_name,
		family=user_inputs.theta_family,
		degree=user_inputs.theta_degree,
		init_fun=theta_init_fun,
	)
	problem.phi_subsol = problem.add_scalar_subsol(
		name=user_inputs.phi_name,
		family=user_inputs.phi_family,
		degree=user_inputs.phi_degree,
		init_fun=phi_init_fun,
	)

	problem.theta_initial = dolfin.Function(theta_init_fun.function_space())
	problem.theta_initial.assign(theta_init_fun)
	problem.theta_initial.rename(user_inputs.theta_initial_name, user_inputs.theta_initial_name)

	problem.phi_initial = dolfin.Function(phi_init_fun.function_space())
	problem.phi_initial.assign(phi_init_fun)
	problem.phi_initial.rename(user_inputs.phi_initial_name, user_inputs.phi_initial_name)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)

	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	problem.cell_fraction = build_cell_fraction_field(mesh, user_inputs, domains_mf)

	return problem


def build_materials_spherical(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
) -> Tuple[
	fenicsoft.materials.CompositeConstitutiveLaw,
	fenicsoft.materials.CompositeConstitutiveLaw,
	ActiveMaterial,
]:
	r"""Build the gel/pillar hyperelastic constitutive laws, with ``f0`` sourced from ``(theta, phi)``.

	The passive Neo-Hookean isochoric law plus a quadratic volumetric penalty
	(parametrized directly from the (kappa, shear modulus) pairs reported in
	Mostert et al. (2026), Supplementary Table 2) is shared by **every** gel
	sub-volume -- plus an anisotropic Hill-type active fiber term
	(:mod:`fenicsoft.materials.cell.active.aniso`), built with
	``ActiveParams.f0`` set to
	``spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, problem.phi_subsol.subfunc)``
	-- a UFL expression built directly from the solved ``(theta, phi)`` subsols, unit-norm
	by construction (see the module docstring, section 3). No change to
	:mod:`fenicsoft.materials.cell.active.aniso.law` itself is needed for this:
	its ``Parameters.f0`` is already typed ``UflExpr`` rather than requiring a
	standalone ``dolfin.Function``.

	The pillars remain purely passive: no active term, no fibers, no cells --
	they stay rigid PDMS supports with :math:`\mathbf{u}_s` as their only
	unknown.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem built by
	        :func:`initialise_problem`.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    tuple:
	        ``(gel_material, pillar_material, active_material)`` -- ``active_material`` is returned
	        explicitly (not merely embedded inside ``gel_material``) so callers can still read its
	        diagnostic ``current_activation`` state (see ``playground_uniaxial_release_theta.set_weak_form_and_bcs``'s
	        ``_current_cellular_activation`` QOI probe), even though remodeling itself does not run
	        through this object at all -- it is the ``OrientationChange`` operators (theta and phi) built directly in
	        :func:`set_weak_form_and_bcs`.
	"""
	gel_iso_params = fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus(mu=user_inputs.gel_shear_modulus)
	gel_vol_params = fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=user_inputs.gel_kappa)
	passive_gel_material = fenicsoft.materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=gel_iso_params, name=user_inputs.gel_isochoric_name
	) + fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=gel_vol_params, name=user_inputs.gel_volumetric_name
	)

	f0_expr = spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, problem.phi_subsol.subfunc)
	active_params = ActiveParams(
		phi_c=problem.cell_fraction,
		f0=f0_expr,
		f_max=user_inputs.active_f_max,
		activation_configs=user_inputs.activation_configs,
		simulation_steps=problem.steps,
		use_force_length=True,
		lmbda_opt=user_inputs.active_lmbda_opt,
		W=user_inputs.active_width,
	)
	active_material_instance = ActiveMaterial(problem.kinematics, active_params, name=user_inputs.active_material_name)

	gel_material = passive_gel_material + active_material_instance

	pillar_iso_params = fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus(
		mu=user_inputs.pillar_shear_modulus
	)
	pillar_vol_params = fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=user_inputs.pillar_kappa)
	pillar_material = fenicsoft.materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=pillar_iso_params, name=user_inputs.pillar_isochoric_name
	) + fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=pillar_vol_params, name=user_inputs.pillar_volumetric_name
	)

	return gel_material, pillar_material, active_material_instance


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Assemble the weak form: hyperelasticity + the paired ``OrientationChange`` operators.

	Registers one ``HyperElasticity`` operator per (gel/pillar physical-group
	marker, load step) pair -- mirroring dolfin_mech's own multi-material,
	multi-step operator-registration convention (see the module docstring,
	section 1) -- and the all-pillars-clamped Dirichlet BC (section 2). Fiber
	remodeling is contributed by a pair of
	:class:`~fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`
	operators, registered per
	(marker, step) exactly like the ``HyperElasticity`` operators -- ``theta``
	and ``phi`` are genuine subsols defined over the *whole* mesh, so they need
	a well-posed coupled equation everywhere, including inside the (purely
	passive, otherwise fiber-oblivious) pillar elements, not only where the
	active material actually reads the reconstructed
	:math:`\mathbf{f}_0(\theta, \phi)`.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem:
	        The problem with all material operators, the paired (theta, phi) ``OrientationChange`` operators,
	        and the Stage A Dirichlet clamp registered.
	"""
	gel_material, pillar_material, _active_material = build_materials_spherical(problem, user_inputs)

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

		# Coupled remodeling: two OrientationChange operators (theta, phi) per (marker, step),
		# covering the whole mesh (gel + pillar markers) since theta/phi are defined
		# everywhere -- see this function's own docstring.
		for marker in (*_GEL_MARKERS, *_PILLAR_MARKERS):
			problem.add_operator(
				orientation_change_op.OrientationChange(
					angle=problem.theta_subsol.subfunc,
					angle_old=problem.theta_subsol.func_old,
					test=problem.theta_subsol.dsubtest,
					kinematics=problem.kinematics,
					tau=user_inputs.remodel_tau,
					activation=_active_material.p_act,
					dx=problem.dV(int(marker)),
					f0_builder=lambda th: spherical_mod.f0_from_theta_phi(th, problem.phi_subsol.subfunc),
				),
				k_step=step_idx,
			)
			problem.add_operator(
				orientation_change_op.OrientationChange(
					angle=problem.phi_subsol.subfunc,
					angle_old=problem.phi_subsol.func_old,
					test=problem.phi_subsol.dsubtest,
					kinematics=problem.kinematics,
					tau=user_inputs.remodel_tau,
					activation=_active_material.p_act,
					dx=problem.dV(int(marker)),
					f0_builder=lambda ph: spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, ph),
				),
				k_step=step_idx,
			)

	for step_idx in range(len(problem.steps)):
		for marker in _PILLAR_BASE_MARKERS:
			problem.add_constraint(
				V=problem.displacement_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=int(marker),
				val=[0.0, 0.0, 0.0],
				k_step=step_idx,
			)

	problem.add_foi(
		name=user_inputs.foi_jacobian_name,
		expr=problem.kinematics.J,
		fs=problem.sfoi_fs,
		update_type="project",
	)

	problem.add_foi(
		name=user_inputs.theta_name, expr=problem.theta_subsol.subfunc, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.theta_initial_name, expr=problem.theta_initial, fs=problem.sfoi_fs, update_type="project"
	)

	problem.add_foi(
		name=user_inputs.phi_name, expr=problem.phi_subsol.subfunc, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.phi_initial_name, expr=problem.phi_initial, fs=problem.sfoi_fs, update_type="project"
	)

	theta_disp_deg, phi_disp_deg = spherical_mod.canonical_theta_phi_degrees(
		problem.theta_subsol.subfunc, problem.phi_subsol.subfunc
	)
	theta_disp_deg_ini, phi_disp_deg_ini = spherical_mod.canonical_theta_phi_degrees(
		problem.theta_initial, problem.phi_initial
	)
	problem.add_foi(
		name=user_inputs.theta_disp_degrees_name, expr=theta_disp_deg, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.phi_disp_degrees_name, expr=phi_disp_deg, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.theta_disp_degrees_initial_name,
		expr=theta_disp_deg_ini,
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.phi_disp_degrees_initial_name, expr=phi_disp_deg_ini, fs=problem.sfoi_fs, update_type="project"
	)

	problem.add_foi(
		name=user_inputs.theta_wrapped_degrees_name,
		expr=spherical_mod.wrapped_theta_degrees(problem.theta_subsol.subfunc),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.theta_wrapped_degrees_initial_name,
		expr=spherical_mod.wrapped_theta_degrees(problem.theta_initial),
		fs=problem.sfoi_fs,
		update_type="project",
	)

	problem.add_foi(
		name=user_inputs.fiber_name,
		expr=spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, problem.phi_subsol.subfunc),
		fs=problem.vfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.fiber_initial_name,
		expr=spherical_mod.f0_from_theta_phi(problem.theta_initial, problem.phi_initial),
		fs=problem.vfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.cell_fraction_name, expr=problem.cell_fraction, fs=problem.sfoi_fs, update_type="project"
	)

	problem.add_foi(
		name=user_inputs.cell_cauchy_name, expr=_active_material.cauchy, fs=problem.mfoi_fs, update_type="project"
	)

	problem.add_foi(
		name=user_inputs.gel_cauchy_name, expr=gel_material.cauchy, fs=problem.mfoi_fs, update_type="project"
	)

	def _current_cellular_activation(_: float) -> float:
		"""Direct-QOI probe: report ``active_material``'s current activation level."""
		return _active_material.current_activation

	problem.add_qoi(
		name=user_inputs.qoi_cellular_activation_name,
		expr=_current_cellular_activation,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	def _max_alignment_potential(_: float) -> float:
		"""Direct-QOI probe: max of f0.C.f0 over the whole mesh."""
		f0_expr = spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, problem.phi_subsol.subfunc)
		alignment_potential = dolfin.inner(dolfin.dot(problem.kinematics.C, f0_expr), f0_expr)
		q_dg0 = dolfin.project(alignment_potential, problem.sfoi_fs)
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

	problem.displacement_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=problem.displacement_subsol.func[2],
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	return problem


def checkpoint_solution(
	problem: dolfin_mech.problems.Problem,
	simulation_paths: fenicsoft.io.SimulationPaths,
	user_inputs: UserInputs,
) -> None:
	r"""Write the converged displacement, ``theta``, and ``phi`` (not a vector ``f0``) to XDMF.

	``theta``/``phi`` are scalar DG0 fields -- genuinely *simpler* to
	checkpoint/transfer than an equivalent vector ``f0`` (two scalars per
	element instead of three components with a unit-norm constraint to
	preserve across the transfer). Each field is written to its own,
	distinct file (``checkpoint_displacement_name``, ``checkpoint_theta_name``,
	``checkpoint_phi_name``) -- see ``cut_to_core_theta.py`` for the Stage A ->
	Stage B transfer this checkpoint feeds.

	Args:
	    problem (dolfin_mech.problems.Problem): The converged Stage A problem.
	    simulation_paths (fenicsoft.io.SimulationPaths): Output path bundle.
	    user_inputs (UserInputs): Configuration dataclass.

	.. warning::
	    With **three** subsols packed into one mixed
	    ``dolfin_mech`` solution space (``displacement_subsol`` + ``theta_subsol`` +
	    ``phi_subsol``), ``subsol.subfunc`` is a UFL *split view* into the mixed
	    function (a ``ListTensor`` for the vector displacement, an ``Indexed``
	    scalar for ``theta``/``phi``) -- not a standalone, assignable
	    ``dolfin.Function``. A real devcontainer run confirmed this:
	    ``fenicsoft.io.write_function_checkpoint`` calls ``function.rename(...)``,
	    which raised ``AttributeError: 'ListTensor' object has no attribute
	    'rename'``.

	    ``dolfin_mech``'s own ``Problem.py`` (see
	    ``set_solution_functions``) builds a *fourth*, separate attribute per
	    subsol: ``subsol.func`` -- a genuine, standalone ``dolfin.Function``
	    distinct from ``subfunc`` (the live UFL split view).
	"""
	displacement_copy = problem.displacement_subsol.func.copy(deepcopy=True)
	fenicsoft.io.write_function_checkpoint(
		displacement_copy,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_displacement_name}.xdmf",
		name=user_inputs.displacement_name,
	)

	theta_copy = problem.theta_subsol.func.copy(deepcopy=True)
	fenicsoft.io.write_function_checkpoint(
		theta_copy,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_theta_name}.xdmf",
		name=user_inputs.theta_name,
	)

	phi_copy = problem.phi_subsol.func.copy(deepcopy=True)
	fenicsoft.io.write_function_checkpoint(
		phi_copy,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_phi_name}.xdmf",
		name=user_inputs.phi_name,
	)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Run the Stage A (BMT, all-clamped) monophasic microtissue simulation.

	Builds (or reuses) the mesh, initializes the problem (three subsols:
	displacement, theta, phi), assembles the weak form (hyperelasticity +
	monolithic coupled fiber-angle remodeling + the Dirichlet clamp), runs the
	Newton/adaptive-stepping solve, and checkpoints the converged state for a
	later Stage A -> Stage B handoff.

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
	if success:
		checkpoint_solution(problem, simulation_paths, user_inputs)
	return success


if __name__ == "__main__":
	fenicsoft.io.configure_logging(rank)
	sim_success = main()

	import os
	import sys

	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		comm.Abort(errorcode=1)

	os._exit(0)
