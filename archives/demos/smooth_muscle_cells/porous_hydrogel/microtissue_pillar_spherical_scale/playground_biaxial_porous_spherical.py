r"""Stage A, porous microtissue-pillars demo: biaxial clamp (BMT) with genuine :math:`(p_l, \Phi_c)` poromechanics.

This is the porous (triphasic) extension of the monophasic microtissue-pillars
demo (``playground_biaxial_spherical.py``): the interstitial liquid pressure
:math:`p_l` and the cellular reference volume fraction :math:`\Phi_c` become
genuine, monolithically-solved unknowns instead of an absent/prescribed field,
while the two-angle fiber-orientation parametrization :math:`(\theta,\varphi)`
and the anisotropic Hill-type active stress are kept unchanged. Twelve
mushroom-shaped micropillars (theoretically solid PDMS, impermeable) clamp a
3-patch gel slab biaxially -- particular attention is given to how they are
represented without altering the mixed function space (section 5), and to
the native mesh-level facet tagging (section 6,
:mod:`fenicsoft.mesh_geometries.microtissue_pillars`) that makes the
resulting boundary conditions exact rather than geometrically inferred.

1. Domain and phases
---------------------
The domain :math:`\Omega_0` is the reference (undeformed) configuration of the
3-patch gel slab with its twelve supporting micropillars
(:class:`MicrotissuePillarsGeometry`), partitioned as
:math:`\Omega_0 = \Omega_0^{\text{gel}} \cup \Omega_0^{\text{pillar}}`
(``GEL_SIDE_LEFT``/``GEL_CORE``/``GEL_SIDE_RIGHT`` and
``PILLAR_SIDE_LEFT``/``PILLAR_CORE``/``PILLAR_SIDE_RIGHT`` respectively).
Every material point is a fully saturated mixture of three incompressible
phases: the **solid scaffold + cells** (collagen matrix, volume fraction
:math:`\phi_s`, plus embedded contractile cells, volume fraction
:math:`\phi_c`) and the **interstitial fluid** (volume fraction
:math:`\phi_f`), with the pointwise saturation constraint

.. math::
   \phi_s + \phi_f + \phi_c = 1 .

Lagrangian (reference-volume) fractions are denoted :math:`\Phi_{(\cdot)} =
J\,\phi_{(\cdot)}`, with :math:`J = \det\mathbf{F}`. The solid's own
reference content :math:`\Phi_{s,0}` is *data*, not solved for:
:math:`\Phi_s(\mathbf{X},t) = \Phi_{s,0}(\mathbf{X})` for all :math:`t` (the
solid skeleton is materially conserved).

.. note::
   Throughout, :math:`\varphi` denotes the second fiber-orientation *angle*,
   never a volume fraction; volume fractions are always written
   :math:`\phi_s,\phi_f,\phi_c` (Lagrangian counterparts :math:`\Phi_s,\Phi_c`).
   This disambiguates the two unrelated uses of "phi" already present in the
   monophasic demo's own :math:`(\theta,\phi)` naming.

2. Primary unknowns
---------------------
The monolithic system solves for six fields, all sharing the same Newton
iteration:

========================  ========================================  ===========  =======
Symbol                    Meaning                                   FE family    Degree
========================  ========================================  ===========  =======
:math:`\mathbf{u}_s`      solid displacement                        CG (vector)  ``k``
:math:`\theta,\ \varphi`  fiber orientation angles                  DG           0
:math:`p_l`               interstitial liquid pressure              CG           ``k-1``
:math:`\Phi_c`            cellular reference volume fraction        CG           ``k-1``
:math:`\tilde\phi_s`      smoothed substrate proxy (stabilization)  CG           ``k-1``
========================  ========================================  ===========  =======

:math:`\mathbf{u}_s`/:math:`p_l` use the usual Taylor--Hood (:math:`P_k`/
:math:`P_{k-1}`) pairing for LBB stability. :math:`\theta,\varphi` keep the
DG0 (piecewise-constant, cell-wise independent) representation of the
monophasic demo: :math:`\mathbf{f}_0(\theta,\varphi) =
(\cos\theta\sin\varphi,\ \sin\theta\sin\varphi,\ \cos\varphi)`, a genuine unit
vector by construction, with no separate renormalization needed (see
:mod:`fenicsoft.materials.orientation.spherical`).

:math:`\Phi_c` is **CG**, on the same :math:`P_{k-1}` space as :math:`p_l` --
*not* DG0. This is deliberate: DG0 would give :math:`\Phi_c` an identically
zero cell-local gradient, silently switching off the diffusive/haptotactic
flux terms below everywhere, not just in the pillars (:math:`\theta,\varphi`
pay no such price because their own remodeling residual, section 4, has no
spatial gradient term at all). :math:`\tilde\phi_s` is a purely numerical
device (section 4, ``R_s``).

3. Kinematics and fluxes
--------------------------
With :math:`\mathbf{F} = \mathbf{I} + \nabla_X\mathbf{u}_s`,
:math:`\mathbf{C}=\mathbf{F}^T\mathbf{F}`, :math:`J=\det\mathbf{F}`:

.. math::
   \text{Diffusive flux:}\quad & \mathbf{Q}_{\text{diff}} =
     -D_\phi\, J\, \mathbf{C}^{-1}\, \nabla_X\!\left(\frac{\Phi_c}{J}\right) \\
   \text{Haptotactic flux:}\quad & \mathbf{Q}_{\text{hapt}} =
     h_\phi\, \mathrm{sat}(\Phi_c)\, \Phi_c\, \mathbf{C}^{-1}\, \nabla_X\!\left(\tilde\phi_s\, \rho_s\right) \\
   \text{Steric saturation:}\quad & \mathrm{sat}(\Phi_c) =
     \max\!\left(0,\ 1 - \frac{\Phi_c}{\Phi_{c,\max}}\right) \\
   \text{Darcy flux (implicit in } R_p\text{):}\quad & \mathbf{Q}_{l} =
     -\mathbf{K}_L(\mathbf{X})\, \nabla_X p_l

:math:`\mathbf{K}_L(\mathbf{X})` is the *spatially varying* reference
hydraulic conductivity tensor -- see section 5.1 and :mod:`permeability`.

4. Weak formulation
----------------------
Find :math:`(\mathbf{u}_s, \theta,\varphi, p_l, \Phi_c, \tilde\phi_s)` such
that for all admissible test functions
:math:`(\delta\mathbf{u},\delta\theta,\delta\varphi,\delta p,\delta c,\delta\phi_s)`:

:math:`R_u` **(momentum balance)**, assembled by
:class:`fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity` (passive +
active) and
:class:`fenicsoft.operators.fluid_stress.triphasic.pk1.FluidStress`:

.. math::
   R_u = \int_{\Omega_0} \Big(\mathbf{P}_{\text{eff}} + \mathbf{P}_c
     - (J - \Phi_c)\,p_l\,\mathbf{F}^{-T}\Big) : \nabla_X\delta\mathbf{u} \, \mathrm{d} V = 0,

where :math:`\mathbf{P}_{\text{eff}}` is the passive isotropic (isochoric +
volumetric penalty) first Piola--Kirchhoff stress of the gel/pillar
Neo-Hookean matrix (:func:`build_materials`), and :math:`\mathbf{P}_c` is the
anisotropic Hill-type active fiber stress
(:mod:`fenicsoft.materials.cell.active.aniso`), built from
:math:`\mathbf{f}_0(\theta,\varphi)` and the *solved* :math:`\Phi_c` (not a
prescribed field, unlike the monophasic demo). ``FluidStress`` contributes

.. math::
   \mathbf{P}_f = J\,\boldsymbol\sigma_f\,\mathbf{F}^{-T} = -p_l\,(J-\Phi_c)\,\mathbf{F}^{-T},
   \qquad \boldsymbol\sigma_f = -(1-\phi_c)\,p_l\,\mathbf{I},

i.e. the fluid's own share of the total stress is weighted by the *fluid*,
not the total, reference volume -- :math:`J-\Phi_c`, not :math:`J` alone --
since only the fraction of the current volume not occupied by cells carries
liquid pressure.

:math:`R_{\theta,\varphi}` **(fiber remodeling, unchanged from the
monophasic demo)**, assembled by
:class:`fenicsoft.operators.cell.rotation.orientation_change.OrientationChange` (instantiated twice):

.. math::
   R_{\theta,\varphi} = \int_{\Omega_0}
     \left[\left(\frac{\theta-\theta^n}{\Delta t}
         - \frac{p_{\text{act}}}{\tau_{\text{eff}}}\frac{\partial Q}{\partial\theta}\right)\delta\theta
         + \left(\frac{\varphi-\varphi^n}{\Delta t}
         - \frac{p_{\text{act}}}{\tau_{\text{eff}}}\frac{\partial Q}{\partial\varphi}\right)\delta\varphi
     \right] \mathrm{d} V = 0,

with :math:`Q(\theta,\varphi;\mathbf{C}) = \mathbf{f}_0\cdot\mathbf{C}\cdot\mathbf{f}_0`,
registered over the *whole* mesh (gel and pillars alike, section 5) -- note
the absence of any :math:`\nabla_X\theta`/:math:`\nabla_X\varphi` term, the
reason DG0 costs :math:`\theta,\varphi` nothing.

:math:`R_p` **(mixture mass balance)**, assembled by
:class:`fenicsoft.operators.DarcyGradient` +
:class:`fenicsoft.operators.ChangeRate` (whole mesh) plus
:class:`cell_ops.SaturatedHaptotaxisFluxSmooth` +
:class:`cell_ops.IsotropicDiffusion` (gel-only, registered against
``pl_subsol.dsubtest``):

.. math::
   R_p = \int_{\Omega_0} \frac{J-J^n}{\Delta t}\,\delta p\,\mathrm{d} V
     + \int_{\Omega_0} \nabla_X p_l \cdot \mathbf{K}_L \cdot \nabla_X \delta p\, \mathrm{d} V
     - \int_{\Omega_0^{\text{gel}}} \left(\mathbf{Q}_{\text{diff}}
     + \mathbf{Q}_{\text{hapt}}\right)\cdot\nabla_X\delta p\, \mathrm{d} V = 0.

The Darcy and :math:`J`-rate terms are integrated over the *whole* mesh; the
diffusive/haptotactic flux terms only over :math:`\Omega_0^{\text{gel}}`,
matching :math:`R_c`'s own gel-only registration below.

:math:`R_c` **(cell species conservation)**, assembled by
:class:`fenicsoft.operators.ChangeRate` +
:class:`cell_ops.SaturatedHaptotaxisFluxSmooth` +
:class:`cell_ops.IsotropicDiffusion` +
:class:`cell_ops.SaturatedProliferation` (gel-only) plus
:class:`cell_fraction_porous.PillarInteriorIdentity` (pillar-only):

.. math::
   R_c = \int_{\Omega_0^{\text{gel}}} \left[\frac{\Phi_c-\Phi_c^n}{\Delta t}\,\delta c
     - \left(\mathbf{Q}_{\text{diff}} + \mathbf{Q}_{\text{hapt}}\right)\cdot\nabla_X\delta c
     - r\,\mathrm{sat}(\Phi_c)\,\Phi_c\,\delta c \right] \mathrm{d} V
   \;+\; \int_{\Omega_0^{\text{pillar}}} \Phi_c\,\delta c\ \mathrm{d} V = 0.

The first integral (transport + proliferation) is gel-only; the second is the
pillar-interior identity constraint of section 5.2.

:math:`R_s` **(substrate smoothing, numerical stabilization)**, assembled by
:class:`fenicsoft.operators.cell.SubstrateProjection`:

.. math::
   R_s = \int_{\Omega_0} \left(\tilde\phi_s - \frac{\Phi_{s,0}}{J}\right)\delta\phi_s\ \mathrm{d} V = 0.

Differentiating :math:`\Phi_{s,0}/J` directly (needed for
:math:`\mathbf{Q}_{\text{hapt}}`) is numerically unstable on a discontinuous,
element-wise :math:`J`; :math:`\tilde\phi_s` is a continuous (CG) proxy,
solved monolithically alongside everything else. Registered over the whole
mesh: with :math:`\Phi_{s,0}=1` in the pillars (section 7), :math:`\tilde\phi_s`
converges there to :math:`\approx 1/J \approx 1`, with no special treatment
needed.

5. Why the pillars need no special unknown set
--------------------------------------------------
The twelve micropillars are, physically, solid PDMS: no interstitial fluid
transport of consequence, and no cells. The two unknowns most naturally
associated with that statement, :math:`p_l` and :math:`\Phi_c`, are handled
by **two different mechanisms** -- deliberately not the same one, since
both stay CG (section 2) but differ in whether their own transport equation
needs to be assembled inside the pillar at all.

5.1 :math:`p_l`: stays a continuous, whole-mesh field
    :math:`p_l` *cannot* be removed from a sub-region of a CG mixed function
    space without leaving shared gel/pillar interface degrees of freedom
    ill-posed, and it must stay CG for Taylor--Hood (LBB) stability with
    :math:`\mathbf{u}_s`. Instead, the "solid in practice" behavior is
    encoded entirely through the *material data*: the reference hydraulic
    conductivity is a spatially varying field

    .. math::
       \mathbf{K}_L(\mathbf{X}) =
       \begin{cases}
         \dfrac{k_{\text{gel}}}{\eta}\,\mathbb{1} & \mathbf{X} \in \Omega_0^{\text{gel}} \\[1.2ex]
         \dfrac{1}{100}\dfrac{k_{\text{gel}}}{\eta}\,\mathbb{1} & \mathbf{X} \in \Omega_0^{\text{pillar}}
       \end{cases}

    (:attr:`UserInputs.pillar_permeability_ratio`), built as a genuine DG0
    ``dolfin.Function`` by
    :func:`permeability.build_hydraulic_conductivity_scalar_field`, not a
    single ``dolfin.Constant``. :math:`R_p`'s Darcy and :math:`J`-rate terms
    remain integrated over the whole mesh: with :math:`\mathbf{K}_L` two
    orders of magnitude smaller and :math:`J\approx1` in the (500x stiffer)
    pillars, this correctly represents a quasi-rigid, quasi-impermeable
    inclusion rather than an artificially decoupled one.

5.2 :math:`\Phi_c`: forced to zero by two complementary, purely local mechanisms
    With :math:`\Phi_c` correctly on CG (not DG0), it can no longer be pinned
    dof-by-dof the way a DG0 field could. Instead :math:`\Phi_c\equiv0` in
    the pillars is obtained by combining:

    1. a Dirichlet BC, :math:`\Phi_c=0`, on the native gel/pillar *interface*
       facet tag ``SIDE_PILLARS_*`` (section 6) -- exact for every degree of
       freedom sitting on that interface;
    2. the pillar-interior identity term of :math:`R_c`'s second integral
       (:class:`cell_fraction_porous.PillarInteriorIdentity`) -- for a degree
       of freedom whose own basis function support lies *entirely* inside
       the pillar (touching no gel cell), this is
       :math:`\mathbf{M}_{\text{pillar}}\,\Phi_c=0` for the
       pillar-restricted CG mass matrix :math:`\mathbf{M}_{\text{pillar}}`,
       symmetric positive definite on that sub-block, hence uniquely solved
       by :math:`\Phi_c=0`.

    No ``ChangeRate``, diffusion, haptotaxis or proliferation term is
    registered over :math:`\Omega_0^{\text{pillar}}`: with both mechanisms
    above active, none is needed. The two mechanisms are kept together
    deliberately: the Dirichlet BC is exact at the interface regardless of
    any solver tolerance on the identity operator's own mass-matrix
    magnitude, and the identity operator is what actually governs every dof
    strictly interior to the pillar, which the interface BC alone does not
    touch (see :class:`cell_fraction_porous.PillarInteriorIdentity`'s own
    docstring).

    .. note::
       Mechanism 1 (the interface Dirichlet BC) is currently **disabled by default** in
       :func:`initialise_problem` -- kept in the source as a commented-out block, alongside a
       second, commented-out alternative (a soft :class:`fenicsoft.operators.InterfaceResistance`
       coupling of :math:`\Phi_c` towards 0.0 at the same interface, which -- unlike a hard
       Dirichlet BC -- allows a jump across the interface). The motivation: forcing
       :math:`\Phi_c` to exactly zero right at the interface may itself contribute to the
       negative-:math:`\Phi_c`/convergence difficulties this case has shown, by forbidding any
       jump and pushing the solver towards a corner of admissible values exactly at the boundary.
       With the Dirichlet BC off, :math:`\Phi_c` gets FEM's usual natural (zero-flux) condition at
       the interface instead. Mechanism 2 (:class:`cell_fraction_porous.PillarInteriorIdentity`)
       remains active regardless -- it alone still forces :math:`\Phi_c=0` for every dof strictly
       interior to the pillar. Uncomment either alternative in :func:`initialise_problem` if a
       future case needs the interface value actively constrained again.

6. Native mesh-level facet tagging
--------------------------------------
:mod:`fenicsoft.mesh_geometries.microtissue_pillars` tags, in addition to the
volumes and the ``PILLAR_BASE_*``/``PILLAR_LID_TOP_*`` facets already used by
the monophasic demo:

* ``SIDE_PILLARS_LEFT``/``CORE``/``RIGHT``: each pillar group's own lateral
  surface (the curved shaft wall, plus the flat shaft/lid shoulder annulus
  when lids are enabled) -- the genuine gel/pillar interface, target of the
  :math:`\Phi_c=0` Dirichlet BC discussed in section 5.2 (disabled by default; see that
  section's own note).
* ``LEFT_GEL``, ``RIGHT_GEL``, ``FRONT_GEL``, ``BACK_GEL``, ``TOP_GEL``,
  ``BOTTOM_GEL``: the gel's own free exterior boundary, one marker per outer
  plane of the assembled 3-patch box, target of the :math:`p_l=0` Dirichlet
  BC.

Replacing an earlier, purely geometric post-hoc predicate with these native
tags means every porous boundary condition below is exact by construction
rather than inferred from coordinates at run time.

7. Initial conditions
------------------------
.. math::
   \Phi_{s,0}(\mathbf{X}) &=
   \begin{cases}
     1.00 & \mathbf{X} \in \Omega_0^{\text{pillar}} \quad\text{(theoretically fully solid)} \\
     \text{:attr:`UserInputs.phi_s_gel_init`} & \mathbf{X} \in \Omega_0^{\text{gel}}
   \end{cases} \\
   \Phi_c(\mathbf{X}, 0) &=
   \begin{cases}
     0 & \mathbf{X} \in \Omega_0^{\text{pillar}} \\
     \text{:attr:`UserInputs.phi_c_init`} & \mathbf{X} \in \Omega_0^{\text{gel}}
   \end{cases} \\
   \phi_f(\mathbf{X}, 0) &= 1 - \Phi_{s,0}(\mathbf{X}) - \Phi_c(\mathbf{X},0) \qquad \text{(complement)}

By construction :math:`\phi_f(\mathbf{X},0) = 0` in the pillars (fully solid,
no fluid). :math:`\Phi_{s,0}` is built as a DG0 data field
(:func:`cell_fraction_porous.build_initial_phi_s0_field`, one value per
cell -- it is never solved for, so DG0 costs nothing here). :math:`\Phi_c`'s
own initial field, by contrast, must live on the same CG space it is solved
on: it is built by zeroing every *vertex* dof whose incident cells are all
pillar-tagged and leaving every other dof at
:attr:`UserInputs.phi_c_init` (:func:`cell_fraction_porous.build_initial_phi_c_field`)
-- interface vertices default to the gel's own value purely as a Newton
initial guess, immediately overridden to exactly zero by the Dirichlet BC of
section 5.2 once constraints are applied. ``phi_s_gel_init + phi_c_init < 1``
is validated at setup time (:func:`cell_fraction_porous.validate_gel_saturation`).
Because the constructed initial solution vector need not automatically
satisfy every registered Dirichlet BC (in particular :math:`\Phi_c`'s own
interface vertices above), :func:`main` calls :func:`apply_initial_bcs`
immediately after assembling the weak form and constraints and before the
first Newton solve.

8. Boundary conditions and loading
--------------------------------------
* **Mechanical:** :math:`\mathbf{u}_s = \mathbf{0}` on all twelve pillar
  bases (``PILLAR_BASE_*`` -- Stage A, all sides clamped).
* **Hydraulic:** :math:`p_l = 0` on ``LEFT_GEL``, ``RIGHT_GEL``,
  ``FRONT_GEL``, ``BACK_GEL``, ``TOP_GEL``, ``BOTTOM_GEL`` (section 6).
* **Biological:** :math:`\Phi_c = 0` on ``SIDE_PILLARS_*``
  (section 6), plus the pillar-interior identity term of :math:`R_c`
  (section 5.2). Zero flux (natural) on every true gel exterior boundary.
* **Loading:** no external Neumann load. The only driving mechanism is the
  active fiber material's own contraction, scheduled over
  :attr:`UserInputs.steps` (a ramp then a hold of the cellular activation).

9. Pipeline
--------------
Three standalone scripts (each builds its own geometry/mesh/materials/solve
loop directly from :mod:`fenicsoft`; only Stage B and the cut script reuse
Stage A's own :class:`UserInputs`/material builder as shared *data*):

1. ``playground_biaxial_porous_spherical.py`` (this file, Stage A,
   ``mpirun``): full 3-patch mesh, all pillar bases clamped; checkpoints
   :math:`(\mathbf{u}_s,\theta,\varphi,p_l,\Phi_c)` via
   :func:`checkpoint_solution`.
2. ``cut_to_core_porous_spherical.py`` (serial only): extracts the
   ``CORE``-only submesh, transfers all five fields (:math:`\mathbf{u}_s,p_l,\Phi_c`
   by interpolation -- all CG here -- :math:`\theta,\varphi` by exact DG0
   gather).
3. ``playground_uniaxial_release_porous_spherical.py`` (Stage B,
   ``mpirun``): reduced clamp (``PILLAR_BASE_CORE`` only), reduced weak form
   (``GEL_CORE``/``PILLAR_CORE`` only), same :math:`p_l=0`/:math:`\Phi_c=0`
   treatment, seeded from Stage A's transferred state.

10. Nondimensionalization
--------------------------
``UserInputs.nondimensionalize`` (default True) targets the ill-conditioning behind this
demo's own convergence failure: the raw-SI monolithic Jacobian mixes DOF blocks of wildly
different natural magnitude (:math:`\mathbf{u}_s \sim O(10^{-7})` m, :math:`p_l \sim
O(10^2-10^3)` Pa, :math:`\Phi_c,\theta,\varphi,\tilde\phi_s \sim O(1)`) against a single flat
absolute ``solver_parameters["sol_tol"]`` per subsol -- reasonable for one block, meaningless
for another -- and, independently, a monolithic Jacobian whose diagonal blocks themselves span
many more orders of magnitude than double precision can cleanly resolve together. This is the
full nondimensionalization described in this demo's own reference note (its "A possible
nondimensionalization" section): every assembled residual contribution is rescaled to become
the genuinely dimensionless :math:`\hat R = R^{\text{SI}}/\mathcal N` that note derives, not
merely the solution DOF's own units.

:attr:`UserInputs.scales` (a :class:`src.CharacteristicScales`, built via
``from_consolidation_scale``) supplies three base scales: :math:`L_0` =
:attr:`gel_thickness_z`, :math:`\mu_0` = :attr:`gel_shear_modulus`, and :math:`t_0` -- the
gel's own consolidation time, derived from :attr:`permeability`, :attr:`viscosity_pa_s`, and
:attr:`gel_kappa` (the *consolidation modulus*, deliberately distinct from :math:`\mu_0` --
see :meth:`src.CharacteristicScales.from_consolidation_scale`'s own docstring).

**Mechanism.** Every operator's own ``scale_factor`` (see each call site in
:func:`set_weak_form_and_bcs`) is the product of two independent corrections:

1. **Value-preserving mesh/pressure correction** (unchanged from the original, narrower
   design): mesh coordinates are rescaled in :func:`main` only, in place and in memory right
   after :func:`fenicsoft.io.load_mesh_data` -- :math:`\hat X = X/L_0` -- restored to physical
   metres again right before :func:`checkpoint_solution`; never written to the on-disk mesh
   files, so ``cut_to_core_porous_spherical.py`` (an independent process that reloads those
   same files) is unaffected either way. Since :math:`\hat{\mathbf u}_s = \mathbf u_s/L_0` is
   the same displacement subsol (no separate field), the co-rescaling makes :math:`\mathbf F =
   \mathbf I + \nabla_{\hat X}\hat{\mathbf u}_s = \mathbf I + \nabla_X\mathbf u_s` exactly,
   algebraically, so :func:`initialise_problem` builds ``problem.kinematics`` as a plain,
   unmodified ``dolfin_mech.kinematics.Kinematics`` (the demo-local
   :class:`src.ScaledKinematics` remains available and tested but unused -- see its own module
   docstring). The liquid pressure subsol carries :math:`\hat p_l = p_l/\mu_0`. This step alone
   makes each operator's assembled contribution reproduce its raw-SI value bit-for-bit (every
   ``scale_factor`` call site's own inline comment derives this "value-preserving factor" from
   its grad()-count and measure dimension).
2. **Row normalization**: dividing step 1's SI-valued contribution by that residual's own
   normalization constant :math:`\mathcal N` (:math:`R_u`: :math:`\mu_0 L_0^3`;
   :math:`R_{\theta,\varphi}` and :math:`R_c`'s gel part: :math:`L_0^3/t_0`; :math:`R_p`:
   :math:`\mu_0 L_0^3/t_0`; :math:`R_s`: :math:`L_0^3`) turns it into the genuinely
   dimensionless :math:`\hat R = R^{\text{SI}}/\mathcal N`. ``PillarInteriorIdentity``'s own
   :math:`R_c`-pillar term additionally gets the reference note's own practical fix (multiply
   by :math:`R_0=1/t_0` to remove a bare leftover constant that dividing by :math:`R_c`'s
   shared :math:`\mathcal N` alone would otherwise leave) -- its final ``scale_factor``
   collapses to exactly ``1.0`` (see its own inline derivation).

Crucially, this is implemented **without touching any physical input data**: material moduli
(``gel_shear_modulus``, ``gel_kappa``, ``pillar_shear_modulus``, ``pillar_kappa``,
``active_f_max``), ``permeability``/``viscosity_pa_s``, the transport coefficients
(``cellular_diffusion``, ``hapt_coeff``, ``prol_coeff``), ``remodel_tau``, and every
:attr:`UserInputs.steps` duration/``dt`` all stay exactly SI. Dividing an already-exact
:math:`R^{\text{SI}}` by the constant :math:`\mathcal N` is the same real number whether
performed via ``scale_factor`` after assembly or via rescaling the input data before assembly
-- :math:`\Delta t` in particular never needs rescaling: it enters each operator's own raw
assembled form as a plain parameter (not a solved unknown), so the value-preserving identity
of step 1 holds for *any* value of :math:`\Delta t`, and step 2's own :math:`1/t_0` factor
inside :math:`\mathcal N` nondimensionalizes whatever rate that parameter produces regardless
of which time unit it is expressed in. This keeps every adaptive-time-stepping/solver
bookkeeping input (:attr:`UserInputs.steps`, ``xdmf_write_period``,
``stagnation_plateau_relative_error``) untouched and exactly as validated before.

``InterfaceResistance`` (the active soft :math:`\Phi_c` interface coupling, module docstring
section 5.2) is not part of the reference note's own residual system; it is treated as another
:math:`R_c` row contribution by analogy (same :math:`\mathcal N=L_0^3/t_0`), without a
corresponding :math:`R_0` fix (none is specified for it).

Every solved *unknown* is affected exactly as before: :math:`\hat{\mathbf u}_s=\mathbf
u_s/L_0` and :math:`\hat p_l=p_l/\mu_0` directly; :math:`\theta,\varphi,\Phi_c,\tilde\phi_s`
are left exactly as solved (already :math:`O(1)`, and no rescaling of them is needed to reach
the dimensionless :math:`\hat R` system above, since only the *residual's own* normalization
changed, not any additional field substitution). Dirichlet BC values are unaffected in every
case (every one of them is exactly zero).

**Solver tolerance.** ``solver_parameters["sol_tol"]`` is now a uniform ``1e-6`` per subsol
(module docstring, ``UserInputs.solver_parameters``'s own field comment) -- previously
``[1e-8, 1e-6, 1e-6, 1e-8, 1e-8, 1e-8]``, byte-identical to the pre-nondimensionalization
defaults. With :math:`\hat{\mathbf u}_s,\hat p_l` now :math:`O(1)`-comparable like
:math:`\theta,\varphi,\Phi_c,\tilde\phi_s` already were, a single relative-precision target
replaces six independently-guessed absolute numbers -- to be validated against observed
dimensionless residual/increment magnitudes on a first successful run.

**Redimensionalized outputs.** :attr:`UserInputs.pressure_name`'s own FOI, the new
:attr:`UserInputs.displacement_physical_name` FOI, both displacement-/pressure-based QOIs, and
``fluid_cauchy``/``total_cauchy`` are all multiplied back by :math:`\mu_0`/:math:`L_0` before
export, so every exported/inspected quantity is always physical SI regardless of
``nondimensionalize`` -- and, per the mesh-restore above, so is
:func:`checkpoint_solution`'s own Stage A -> Stage B handoff.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple, Union

import cell_fraction_porous
import dolfin
import dolfin_mech
import permeability
from src.characteristic_scales import CharacteristicScales

import fenicsoft
import fenicsoft.materials.orientation.spherical as spherical_mod
import fenicsoft.operators.cell as cell_ops
import fenicsoft.operators.cell.rotation.orientation_change as orientation_change_op
from fenicsoft import integration, io
# Archived law: import it from the repository root (archives/ is not installed).
import sys  # noqa: E402
_REPO_ROOT = str(Path(__file__).resolve().parents[5])
if _REPO_ROOT not in sys.path:
	sys.path.insert(0, _REPO_ROOT)
from archives.src.fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig  # noqa: E402
from archives.src.fenicsoft.materials.cell.active.aniso.law import Constitutive as ActiveMaterial  # noqa: E402
from archives.src.fenicsoft.materials.cell.active.aniso.law import Parameters as ActiveParams  # noqa: E402
from fenicsoft.mesh_geometries.mesh_geometries import GmshKeys, MeshOptions, RefinementZone
from fenicsoft.mesh_geometries.microtissue_pillars import (
	MicrotissuePillarsGeometry,
	MicrotissuePillarsMarker,
	MicrotissuePillarsMeshGenerator,
)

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
_SIDE_PILLARS_MARKERS: Tuple[MicrotissuePillarsMarker, ...] = (
	MicrotissuePillarsMarker.SIDE_PILLARS_LEFT,
	MicrotissuePillarsMarker.SIDE_PILLARS_CORE,
	MicrotissuePillarsMarker.SIDE_PILLARS_RIGHT,
)
_GEL_ENVELOPE_MARKERS: Tuple[MicrotissuePillarsMarker, ...] = (
	MicrotissuePillarsMarker.LEFT_GEL,
	MicrotissuePillarsMarker.RIGHT_GEL,
	MicrotissuePillarsMarker.FRONT_GEL,
	MicrotissuePillarsMarker.BACK_GEL,
	MicrotissuePillarsMarker.TOP_GEL,
	MicrotissuePillarsMarker.BOTTOM_GEL,
)


@dataclass(slots=True, frozen=True)
class UserInputs:
	r"""Configuration for the Stage A porous (BMT, all-clamped, triphasic) simulation.

	Geometric/mesh fields mirror :class:`MicrotissuePillarsGeometry`'s own
	constructor exactly (see that class's own docstring for units/constraints).
	See the module docstring for the physical meaning of every field grouped
	under a numbered section below.

	Attributes:
	    side_length_x (float): Extent along x of each side patch, in meters (module docstring, section 1).
	    core_length_x (float): Extent along x of the core patch, in meters.
	    width_y (float): Extent along y of every patch, in meters.
	    gel_thickness_z (float): Gel slab thickness, in meters.
	    pillar_radius (float): Micropillar shaft radius, in meters.
	    pillar_lid_radius (float): Micropillar anchoring-lid radius, in meters.
	    lid_thickness (float): Micropillar lid thickness along z, in meters.
	    pillar_height (float): Total micropillar length (shaft + lid), in meters.
	    pillar_edge_margin (float):
	        Inset distance from every outer edge of the assembled 3-patch rectangle to the
	        nearest pillar center, shared by all 12 pillars.
	    epsilon (float): Geometric tolerance passed to :class:`MicrotissuePillarsGeometry`.
	    create_lids (bool): Whether the micropillars' anchoring lids are built.

	    mesh_min_size (float):
	        Global minimum mesh element size, in meters -- a floor fine enough to resolve
	        ``lid_thickness`` with a few element layers, though that resolution is only *forced*
	        locally (see ``mesh_refine_*`` below); the bulk gel relaxes up to ``mesh_max_size``.
	    mesh_max_size (float):
	        Global maximum mesh element size, in meters -- the element size in the bulk gel, away
	        from every pillar; sized as ``gel_thickness_z / 3`` so the (thin) gel slab is resolved
	        by ~3 element layers through its own thickness even far from any local refinement zone.
	    mesh_refine_min_size (float):
	        Element size held within ``mesh_refine_dist_min`` of each pillar's lid-top face (see
	        :func:`build_mesh`), in meters.
	    mesh_refine_dist_min (float):
	        Distance from a pillar's lid-top face within which the element size is held at
	        ``mesh_refine_min_size``, in meters.
	    mesh_refine_dist_max (float):
	        Distance from a pillar's lid-top face at which the element size has grown back to
	        ``mesh_max_size``, in meters.
	    quadrature_degree (int): Polynomial degree used for the quadrature rule.
	    foi_degree (int): Polynomial degree for the (DG) fields-of-interest function spaces.
	    regenerate_mesh (bool):
	        If True, forces mesh regeneration (re-runs Gmsh and re-converts to XDMF via
	        :func:`fenicsoft.io.convert_msh_to_xdmf`) even if a ``.msh`` file with the same
	        ``stem_mesh_name`` already exists under ``project_prefix``. See :func:`build_mesh`.
	nondimensionalize (bool):
	    If True, ``main`` rescales the loaded mesh's own coordinates to ``X_hat = X / L0`` (in
	    place, in memory, never written to the on-disk mesh files) and ``set_weak_form_and_bcs``
	    rescales the liquid-pressure subsol's own contribution to ``DarcyGradient``/
	    ``FluidStress`` by :attr:`scales`'s own ``stress``, with a matching ``scale_factor`` on
	    every other operator so each one's assembled contribution stays bit-for-bit identical to
	    the raw-SI formulation -- see the module docstring's own "Nondimensionalization" section
	    for exactly what this does and does not change. If False, every subsol and the mesh keep
	    their raw SI units, exactly reproducing this demo's own pre-nondimensionalization
	    behaviour. Defaults to True.


	    gel_shear_modulus (float): Gel isotropic Neo-Hookean shear modulus, in Pa.
	    gel_kappa (float): Gel isotropic volumetric-penalty bulk modulus, in Pa.
	    pillar_shear_modulus (float): Micropillar (PDMS) shear modulus, in Pa.
	    pillar_kappa (float): Micropillar (PDMS) bulk modulus, in Pa.
	    gel_isochoric_name (str): Name given to the gel's isochoric Neo-Hookean constitutive-law component.
	    gel_volumetric_name (str): Name given to the gel's volumetric-penalty constitutive-law component.
	    pillar_isochoric_name (str): Name given to the pillar's isochoric Neo-Hookean constitutive-law component.
	    pillar_volumetric_name (str): Name given to the pillar's volumetric-penalty constitutive-law component.

	    theta_name (str): Name given to the azimuthal fiber-angle subsol :math:`\theta` and its FOI.
	    theta_family (str): Finite element family for ``theta`` (DG0, module docstring section 2).
	    theta_degree (int): Polynomial degree for ``theta`` (0). Must match ``phi_degree``.
	    theta_initial_name (str): Name given to the persistent copy of ``theta``'s own seeded initial condition.
	    phi_name (str): Name given to the polar fiber-angle subsol :math:`\varphi` and its FOI.
	    phi_family (str): Finite element family for ``phi`` (DG0). Must match ``theta_family``.
	    phi_degree (int): Polynomial degree for ``phi`` (0). Must match ``theta_degree``.
	    phi_initial_name (str): Name given to the persistent copy of ``phi``'s own seeded initial condition.
	    theta_disp_degrees_name (str):
	        Name given to the display-only FOI reporting ``theta`` in degrees, under
	        :func:`fenicsoft.materials.orientation.spherical.canonical_theta_phi_degrees`'s own
	        head/tail-collapsed convention (module docstring, section 2) -- directly readable in
	        ParaView with no post-processing step, matching the monophasic sibling's own
	        ``theta_disp_degrees_name``.
	    phi_disp_degrees_name (str):
	        Same as ``theta_disp_degrees_name``, applied to ``phi`` (same source function).
	    theta_disp_degrees_initial_name (str):
	        Same as ``theta_disp_degrees_name``, applied to ``problem.theta_initial`` instead of the
	        live ``theta`` subsol.
	    phi_disp_degrees_initial_name (str):
	        Same as ``theta_disp_degrees_initial_name``, applied to ``problem.phi_initial``.
	    theta_wrapped_degrees_name (str):
	        Name given to the azimuthal-only, period-pi display angle FOI, from
	        :func:`fenicsoft.materials.orientation.spherical.wrapped_theta_degrees`. Unlike
	        ``theta_disp_degrees_name``, ignores ``phi`` entirely, so it has no
	        equator-crossing branch cut -- the field to color by when inspecting a single
	        ParaView Slice/Plane (see that function's own docstring for why), matching the
	        monophasic sibling's own ``theta_wrapped_degrees_name``.
	    theta_wrapped_degrees_initial_name (str):
	        Same azimuthal-only wrap applied to ``problem.theta_initial`` instead of the live
	        ``theta`` subsol.
	    fiber_name (str): Name given to the reconstructed :math:`\mathbf{f}_0(\theta,\varphi)` FOI.
	    fiber_initial_name (str):
	        Name given to the reconstructed :math:`\mathbf{f}_0(\theta_0,\varphi_0)` FOI, built from
	        ``problem.theta_initial``/``problem.phi_initial`` instead of the live subsols -- the
	        seeded initial fiber direction, unchanged for the whole run, for visual comparison
	        against ``fiber_name``.
	    orientation_random_seed (int):
	        Base seed passed to
	        :func:`fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0` for the shared
	        ``(theta, phi)`` initial-condition draw.
	    remodel_tau (float):
	        Characteristic time constant :math:`\tau` (seconds) of the fiber-remodeling relaxation ODE
	        :math:`R_{\theta,\varphi}` (module docstring, section 4), shared by both ``theta`` and ``phi``.

	    active_material_name (str): Name given to the gel's active fiber constitutive-law component.
	    active_f_max (float): Maximal unit-cell active force :math:`f_{max}` of the Hill-type active stress law, in Pa.
	    active_lmbda_opt (float): Optimal fiber stretch :math:`\lambda_{opt}` of the Force-Length Gaussian relationship.
	    active_width (float): Width parameter of the Force-Length Gaussian relationship.
	    activation_ini (float): Initial value of the cellular activation ramp (0 to 1).
	    activation_fin (float): Final value of the cellular activation ramp.

	    rho_s (float): Solid (collagen) density, in kg/m^3, used to weight the haptotactic flux (section 3).
	    permeability (float):
	        Gel's own intrinsic permeability, in m^2. Combined with ``viscosity_pa_s`` into
	        :attr:`hydraulic_conductivity_scalar`, the gel's own entry of :math:`\mathbf{K}_L(\mathbf{X})`
	        (module docstring, section 5.1).
	    viscosity_pa_s (float): Interstitial liquid dynamic viscosity, in Pa.s.
	    pillar_permeability_ratio (float):
	        Ratio of the pillars' own hydraulic conductivity to the gel's own (1/100, module docstring
	        section 5.1), passed to :func:`permeability.build_hydraulic_conductivity_scalar_field`.

	    phi_s_gel_init (float):
	        Gel's own initial solid reference volume fraction :math:`\Phi_{s,0}` (module docstring,
	        section 7). Pillars are hardcoded to 1.0 in :func:`cell_fraction_porous.build_initial_phi_s0_field`.
	    phi_c_init (float):
	        Gel's own initial cellular reference volume fraction :math:`\Phi_c(\mathbf{X},0)` (module
	        docstring, section 7). Pillars are hardcoded to 0.0 in
	        :func:`cell_fraction_porous.build_initial_phi_c_field`.
	    phi_c_max (float):
	        Steric saturation cap :math:`\Phi_{c,\max}` entering :math:`\mathrm{sat}(\Phi_c)` (module
	        docstring, section 3).

	    cellular_diffusion (float): Cellular diffusion coefficient :math:`D_\phi`, in m^2/s (section 3).
	    hapt_coeff (float): Haptotactic coefficient :math:`h_\phi` (section 3).
	    prol_coeff (float): Cellular proliferation rate :math:`r`, in 1/s (:math:`R_c`, section 4).

	    displacement_name (str): Name given to the solid displacement subsol :math:`\mathbf{u}_s`.
	    displacement_family (str): Finite element family for the displacement subsol (CG).
	    displacement_degree (int): Polynomial degree ``k`` for the displacement field (Taylor--Hood).
	    pressure_family (str): Finite element family for the liquid pressure subsol (CG, degree ``k-1``).
	    pressure_name (str): Name given to the interstitial liquid pressure subsol :math:`p_l`.
	    cell_fraction_family (str): Finite element family for the cellular volume fraction subsol (CG).
	    cell_fraction_name (str): Name given to the cellular reference volume fraction subsol :math:`\Phi_c`.
	    substrate_smoothed_family (str): Finite element family for the substrate-smoothing subsol (CG).
	    substrate_smoothed_name (str): Name given to the smoothed-substrate subsol :math:`\tilde\phi_s`.

	displacement_physical_name (str):
	    Name given to the redimensionalized displacement FOI (``scales.length *
	    displacement_subsol.subfunc``, always in metres regardless of :attr:`nondimensionalize`)
	    -- the field to actually inspect in ParaView, since the raw ``displacement`` subsol
	    output is dimensionless whenever :attr:`nondimensionalize` is True.
	    foi_jacobian_name (str): Name given to the deformation-gradient-determinant :math:`J` FOI.
	    fluid_fraction_name (str): Name given to the current (Eulerian) fluid fraction :math:`\phi_f` FOI.
	    hydraulic_conductivity_name (str): Name given to the scalar hydraulic conductivity :math:`k_L` FOI.
	    phi_s0_name (str): Name given to the initial solid reference volume fraction :math:`\Phi_{s,0}` FOI.
	    cell_cauchy_name (str):
	        Name given to the active cellular Cauchy stress tensor FOI (:math:`\mathbf{P}_c` from
	        module docstring section 4, converted to Cauchy via :attr:`active_material.cauchy`) --
	        same FOI as the monophasic sibling's own ``cell_cauchy_name``.
	    gel_cauchy_name (str):
	        Name given to the gel's total *passive* composite (isochoric + volumetric penalty +
	        active fiber) Cauchy stress tensor FOI, i.e. :math:`\mathbf{P}_{\text{eff}}+\mathbf{P}_c`
	        from :math:`R_u` (module docstring section 4) converted to Cauchy -- this does **not**
	        include the poromechanical :math:`\mathbf{P}_f` (``FluidStress``) contribution, matching
	        the monophasic sibling's own ``gel_cauchy_name`` exactly (that demo has no fluid term
	        at all).
	    total_cauchy_name (str):
	        Name given to the *total* Cauchy stress tensor FOI: ``gel_cauchy`` (already
	        :math:`\mathbf{P}_{\text{eff}}+\mathbf{P}_c`, converted to Cauchy) plus the fluid's own
	        Cauchy contribution :math:`\boldsymbol\sigma_f = -(1-\phi_c)\,p_l\,\mathbf{I}` -- the
	        complete integrand of :math:`R_u` (module docstring section 4), converted to Cauchy,
	        with nothing left out. Has no monophasic-sibling counterpart (that demo has no fluid
	        term, so its own ``gel_cauchy`` already *is* the total stress).
	    qoi_cellular_activation_name (str): Name given to the cellular-activation direct QOI probe.
	    qoi_disp_z_name (str): Name given to the core-top-center vertical displacement direct QOI probe.

	    checkpoint_displacement_name (str):
	        File stem (no ``.xdmf`` suffix) for the converged displacement checkpoint written by
	        :func:`checkpoint_solution` for the Stage A -> Stage B handoff (module docstring, section 9).
	    checkpoint_theta_name (str): File stem for the converged ``theta`` checkpoint.
	    checkpoint_phi_name (str): File stem for the converged ``phi`` checkpoint.
	    checkpoint_pressure_name (str): File stem for the converged liquid pressure checkpoint.
	    checkpoint_cell_fraction_name (str): File stem for the converged cellular volume fraction checkpoint.

	    project_prefix (Path): Root directory for simulation outputs.
	    stem_name (str): Base filename for output/results files.
	    stem_mesh_name (str): Base name for the generated mesh files (see :func:`build_mesh`).

	    steps (Sequence[fenicsoft.integration.Step]):
	        The two ``dolfin_mech`` load steps driving Stage A, in real physical seconds: a ramp
	        (``activation_ini`` -> ``activation_fin``) then a constant-activation hold (module
	        docstring, section 8, "Loading"). Same ``duration``s as the monophasic sibling, but
	        the hold step's own ``init_dt`` is kept equal to the ramp step's converged cadence
	        (30.0 s) rather than copying the sibling's ``init_dt=500.0``: this demo's added
	        poroelastic coupling makes that large a jump in ``dt`` right at the step boundary
	        fail to converge (see the inline comment on the ``steps`` field itself). Its own
	        ``max_dt=500.0`` is what still lets ``dt`` reach that same value -- gradually, via
	        ``dolfin_mech.core.TimeIntegrator``'s own acceleration -- instead of stopping cold at
	        ``init_dt`` for the whole 42000 s hold (``fenicsoft.integration.Step.max_dt``'s own docstring
	        explains why that would otherwise happen silently).
	    activation_configs (Sequence[Any]):
	        Active material's per-step ``ActivePowerConfig`` schedule, matching ``steps``.
	    solver_parameters (Dict[str, Any]):
	        ``dolfin_mech.core.NonlinearSolver`` parameters. ``"sol_tol"`` is indexed once per
	        subsol, in registration order (displacement, theta, phi, p_l, phi_c, phi_s_smooth --
	        see :func:`initialise_problem`).
	    integrator_parameters (Dict[str, Any]):
	        ``dolfin_mech.core.TimeIntegrator`` adaptive time-stepping parameters (accelerate/
	        decelerate ``dt`` based on how many Newton iterations the previous step took). See
	        :func:`solve_problem`.
	    xdmf_write_period (Union[int, fenicsoft.integration.TimeInterval,
	        Sequence[Union[int, fenicsoft.integration.TimeInterval]]]):
	        Keep one XDMF field-solution frame out of every ``xdmf_write_period`` converged
	        substeps (an ``int``), or one frame at least every ``xdmf_write_period.seconds`` of
	        simulated time (a :class:`fenicsoft.integration.TimeInterval`) -- plus the very first, and
	        every step's own last converged substep, always kept regardless (see
	        :class:`fenicsoft.integration.DecimatedTimeIntegrator`). Given as a single value this applies
	        uniformly to every step; given as a per-step sequence (one entry per :attr:`steps`,
	        same order -- this demo's own default, ``(1, fenicsoft.integration.TimeInterval(840.0))``)
	        each step gets its own kind of period. Step 0's short ramp (constant ``dt=30.0``, 20
	        substeps) keeps ``1``: a substep count is meaningful there since ``dt`` never
	        changes, and ``1`` costs nothing extra over decimating it too (it matches
	        ``dolfin_mech.core.TimeIntegrator``'s own undecimated behavior exactly). Step 1's
	        long hold accelerates/decelerates ``dt`` between 1.0 s and 60.0 s, so a substep-count
	        period would correspond to a different, and potentially very different, amount of
	        simulated time depending on where in that cycle a given substep falls -- a
	        :class:`fenicsoft.integration.TimeInterval` avoids that by working in simulated seconds
	        directly; ``840.0`` (``= 42000.0 / 50``) gives roughly 50 saved frames across the
	        whole hold regardless of how ``dt`` itself varies. The exact final converged state is
	        unaffected by this setting either way -- it is always written separately by
	        :func:`checkpoint_solution`.
	    stagnation_plateau_relative_error (float | List[float]): The relative-error threshold
	        below which a subsol's own substep-to-substep change is considered negligible, for
	        the plateau-exit feature (see :func:`is_subsol_stagnant`). Unlike the write-period
	        settings above, this is *not* normalized by ``dt`` -- see that function's own
	        docstring for the dt-dependence trade-off this implies, which matters here in
	        particular since Step 1's own ``dt`` is not held constant (it accelerates/
	        decelerates between 1.0 s and 60.0 s, see ``xdmf_write_period`` above). Only
	        consulted for a step whose own ``min_simu_seconds`` is not ``None``.
	"""

	# --- Geometry (see MicrotissuePillarsGeometry for units/constraints) ---
	# Identical to the monophasic sibling's own UserInputs (playground_biaxial_spherical.py):
	# same 3-patch footprint, same pillar dimensions -- both demos model the same experiment.
	side_length_x: float = 250e-6
	core_length_x: float = 375e-6
	width_y: float = 875e-6
	gel_thickness_z: float = 50e-6
	pillar_radius: float = 37.5e-6
	pillar_lid_radius: float = 62.5e-6
	lid_thickness: float = 10e-6
	pillar_height: float = 200e-6
	pillar_edge_margin: float = 110e-6
	epsilon: float = 1e-6
	create_lids: bool = True

	# --- Mesh ---
	mesh_min_size: float = lid_thickness / 2
	mesh_max_size: float = gel_thickness_z / 3
	mesh_refine_min_size: float = mesh_min_size
	mesh_refine_dist_min: float = 0.0
	mesh_refine_dist_max: float = pillar_lid_radius
	quadrature_degree: int = 4
	foi_degree: int = 0
	regenerate_mesh: bool = True

	# --- Nondimensionalization (see module docstring, "Nondimensionalization" section) ---
	nondimensionalize: bool = True

	# --- Passive material moduli (Suppl. Table 2 -- same calibrated values as the monophasic
	# sibling; the passive HyperElasticity/volumetric-penalty operators are NOT weighted by
	# phi_s0 anywhere, so copying these unscaled reproduces the same apparent tissue modulus
	# despite phi_s_gel_init now explicitly tracking only a 25% solid scaffold fraction). ---
	gel_shear_modulus: float = 1700.0
	gel_kappa: float = 1417.0
	pillar_shear_modulus: float = 385.0e3
	pillar_kappa: float = 833.0e3
	gel_isochoric_name: str = "gel_isochoric"
	gel_volumetric_name: str = "gel_volumetric"
	pillar_isochoric_name: str = "pillar_isochoric"
	pillar_volumetric_name: str = "pillar_volumetric"

	# --- Fiber orientation (theta, varphi) ---
	theta_name: str = "theta"
	theta_family: str = "DG"
	theta_degree: int = 0
	theta_initial_name: str = "theta_initial"
	phi_name: str = "phi"
	phi_family: str = "DG"
	phi_degree: int = 0
	phi_initial_name: str = "phi_initial"
	theta_disp_degrees_name: str = "theta_display_deg"
	phi_disp_degrees_name: str = "phi_display_deg"
	theta_disp_degrees_initial_name: str = "theta_display_deg_initial"
	phi_disp_degrees_initial_name: str = "phi_display_deg_initial"
	theta_wrapped_degrees_name: str = "theta_wrapped_deg"
	theta_wrapped_degrees_initial_name: str = "theta_wrapped_deg_initial"
	fiber_name: str = "fiber_orientation"
	fiber_initial_name: str = "fiber_orientation_initial"
	orientation_random_seed: int = 0
	remodel_tau: float = 3600.0

	# --- Active fiber material (same untuned placeholders as the monophasic sibling) ---
	active_material_name: str = "active_fiber"
	active_f_max: float = 20e3
	active_lmbda_opt: float = 1.05
	active_width: float = 0.3
	activation_ini: float = 0.0
	activation_fin: float = 1.0

	# --- Poromechanical transport ---
	rho_s: float = 1060.0
	permeability: float = 1.8e-15
	viscosity_pa_s: float = 1.0e-3
	pillar_permeability_ratio: float = 1.0 / 100.0

	# --- Initial saturation split (gel values; pillars are hardcoded 1.0/0.0) ---
	phi_s_gel_init: float = 0.25
	# v_ci: float = 3.5e-15
	# seeding_density_m3: float = 1e5 * 1e6
	# phi_c_init: float = seeding_density_m3 * v_ci
	phi_c_init: float = 0.05
	phi_c_max: float = 0.1

	# --- Cell species transport ---
	cellular_diffusion: float = 4e-3 * 1e-6 / 86400.0  # 4e-3 mm^2/day -> m^2/s
	hapt_coeff: float = 10 * cellular_diffusion / rho_s
	prol_coeff: float = 0.1 / 86400.0  # 1/day -> 1/s

	# --- Subsol identities ---
	displacement_name: str = "displacement"
	displacement_family: str = "CG"
	displacement_degree: int = 2
	pressure_family: str = "CG"
	pressure_name: str = "liquid_pressure"
	cell_fraction_family: str = "CG"
	cell_fraction_name: str = "cell_fraction"
	substrate_smoothed_family: str = "CG"
	substrate_smoothed_name: str = "substrate_smoothed"

	# --- FOI/QOI names ---
	foi_jacobian_name: str = "jacobian"
	displacement_physical_name: str = "displacement_physical"
	fluid_fraction_name: str = "current_fluid_fraction"
	hydraulic_conductivity_name: str = "hydraulic_conductivity"
	phi_s0_name: str = "phi_s0"
	cell_cauchy_name: str = "cell_cauchy"
	gel_cauchy_name: str = "gel_cauchy"
	total_cauchy_name: str = "total_cauchy"
	qoi_cellular_activation_name: str = "cellular_activation"
	qoi_disp_z_name: str = "core_top_center_disp_z"

	# --- Checkpoint names (Stage A -> cut_to_core -> Stage B handoff) ---
	checkpoint_displacement_name: str = "checkpoint_displacement"
	checkpoint_theta_name: str = "checkpoint_theta"
	checkpoint_phi_name: str = "checkpoint_phi"
	checkpoint_pressure_name: str = "checkpoint_pressure"
	checkpoint_cell_fraction_name: str = "checkpoint_cell_fraction"

	# --- Output ---
	project_prefix: Path = Path("./outputs_biaxial_porous_spherical")
	stem_name: str = "microtissue_biaxial_porous_spherical"
	stem_mesh_name: str = "microtissue_biaxial_porous_spherical_mesh"

	steps: Sequence[integration.Step] = field(
		default_factory=lambda: (
			# debug
			integration.Step(duration=90.0, init_dt=30.0, min_dt=5.0),
			integration.Step(duration=90.0, init_dt=30.0, min_dt=5.0),
			#
			# integration.Step(duration=600.0, init_dt=30.0, min_dt=5.0),  # step 0: 0% -> 100% ramp, 10 min
			# integration.Step(duration=42000.0, init_dt=30.0, min_dt=1.0, max_dt=100.0, min_simu_seconds=3 * 3600),
		)
	)
	activation_configs: Sequence[Any] = field(
		default_factory=lambda: [
			ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=1.0),
			ActivePowerConfig.constant(k_step=1, value=1.0),
		]
	)
	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			# One entry per subsol, in registration order: displacement, theta, phi, p_l, phi_c, phi_s_smooth.
			# Uniform target following the module docstring's "Nondimensionalization" section: with
			# every subsol now O(1)-comparable (u_hat, p_hat directly; theta/phi/Phi_c/phi_s_tilde were
			# already O(1)), a single relative-precision target replaces six independently-guessed
			# absolute numbers. To be validated against observed dimensionless residual magnitudes on
			# a first successful run.
			"sol_tol": [1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6],
			"n_iter_max": 12,
		}
	)
	integrator_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 10,
			"accel_coeff": 1.25,
			"decel_coeff": 1.25,
		}
	)
	xdmf_write_period: Union[int, integration.TimeInterval, Sequence[Union[int, integration.TimeInterval]]] = (
		1,
		integration.TimeInterval(840.0),
	)
	stagnation_plateau_relative_error: Union[float, Sequence[float]] = field(
		default_factory=lambda: [5e-3, 5e-3, 5e-3, 5e-3, 5e-3, 5e-3]
	)

	@property
	def hydraulic_conductivity_scalar(self) -> float:
		"""Gel's own hydraulic conductivity (m/(Pa.s))."""
		return self.permeability / self.viscosity_pa_s

	@property
	def core_top_center_point(self) -> Tuple[float, float, float]:
		"""The GEL_CORE patch's own top-center point, a fixed QOI probe location."""
		x0 = self.side_length_x
		x1 = x0 + self.core_length_x
		return ((x0 + x1) / 2.0, self.width_y / 2.0, self.gel_thickness_z)

	@property
	def scales(self) -> CharacteristicScales:
		r"""CharacteristicScales: (L0, mu0, t0, rho0) derived from this demo's own physical inputs.

		``length`` = :attr:`gel_thickness_z` (the shortest drainage path to ``TOP_GEL``/
		``BOTTOM_GEL``), ``stress`` = :attr:`gel_shear_modulus`, ``density`` = :attr:`rho_s`;
		``time`` is the gel's own consolidation time, derived (not free) via
		:meth:`src.CharacteristicScales.from_consolidation_scale` from :attr:`permeability`,
		:attr:`viscosity_pa_s`, and :attr:`gel_kappa` (the *consolidation modulus*, deliberately
		not :attr:`gel_shear_modulus` -- see that method's own docstring) so the gel's own Darcy
		block is O(1) after rescaling. See the module docstring's "Nondimensionalization"
		section.
		"""
		return CharacteristicScales.from_consolidation_scale(
			length=self.gel_thickness_z,
			stress=self.gel_shear_modulus,
			density=self.rho_s,
			permeability=self.permeability,
			viscosity=self.viscosity_pa_s,
			consolidation_modulus=self.gel_kappa,
		)


def build_geometry(user_inputs: UserInputs) -> MicrotissuePillarsGeometry:
	r"""Build the 3-patch pillar geometry from ``user_inputs``.

	Args:
	    user_inputs (UserInputs): Simulation configuration; only the geometric
	        fields (module docstring, section 1) are consumed here.

	Returns:
	    MicrotissuePillarsGeometry: The reference (undeformed) 3-patch
	        gel/pillar geometry, :math:`\Omega_0`.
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
		epsilon=user_inputs.epsilon,
		create_lids=user_inputs.create_lids,
	)


def build_mesh(user_inputs: UserInputs) -> io.SimulationPaths:
	"""Generate the GMSH/OCC mesh (or reuse an existing one) and convert it to XDMF.

	Mirrors the mesh-generation pattern used by every other demo in this
	repository (see e.g. ``playground_biaxial_spherical.py``'s own
	``build_mesh``): if a ``.msh`` file with ``user_inputs.stem_mesh_name``
	already exists under ``user_inputs.project_prefix`` and
	``user_inputs.regenerate_mesh`` is False, meshing is skipped entirely and
	:func:`main` loads the already-converted XDMF triplet straight from disk
	(see :func:`fenicsoft.io.load_mesh_data`). Otherwise the mesh is (re)built
	on MPI rank 0 only -- :class:`MicrotissuePillarsMeshGenerator` drives the
	Gmsh/OCC API, which is not itself MPI-collective -- and then converted
	from ``.msh`` to the ``_domain.xdmf``/``_boundaries.xdmf``/``_points.xdmf``
	triplet :func:`fenicsoft.io.load_mesh_data` expects via
	:func:`fenicsoft.io.convert_msh_to_xdmf`. Every rank then synchronizes on
	an MPI barrier before returning, so no rank proceeds to
	:func:`initialise_problem` before the XDMF files are fully written to
	disk.

	The global element size ranges from ``user_inputs.mesh_min_size`` (floor) to
	``user_inputs.mesh_max_size`` (the bulk gel, away from every pillar). On top of
	that, one :class:`~fenicsoft.mesh_geometries.mesh_geometries.RefinementZone` is
	attached to each of the three ``PILLAR_LID_TOP_*`` boundary markers (see
	``fenicsoft.mesh_geometries.microtissue_pillars``'s module docstring, section
	3) -- same local-refinement scheme as the monophasic sibling's own
	``build_mesh``: the element size is held at ``user_inputs.mesh_refine_min_size``
	within ``user_inputs.mesh_refine_dist_min`` of a pillar's lid-top face, then
	grows linearly back up to ``user_inputs.mesh_max_size`` by
	``user_inputs.mesh_refine_dist_max`` -- resolving the (thin)
	``user_inputs.lid_thickness`` feature with several element layers *without*
	paying that cost over the whole gel.

	Also mirrors the monophasic sibling's own robustness workaround for this same
	:class:`MicrotissuePillarsGeometry` (a real devcontainer run showed Netgen's
	optimizer segfaulting on this geometry, and Gmsh's default 2D algorithm
	(Frontal-Delaunay) mishandling the periodic parametrization of the pillars'
	cylindrical shaft surfaces, producing a TetGen ``PLC Error``): ``Mesh.OptimizeNetgen``
	is left off, ``Geometry.Tolerance`` is raised to ``1e-6`` (matching
	:attr:`UserInputs.epsilon`), and ``Mesh.Algorithm`` is forced to ``1`` (MeshAdapt)
	for every surface.

	Args:
	    user_inputs (UserInputs): Simulation configuration (geometry, mesh sizing,
	        ``stem_mesh_name``/``project_prefix``, and ``regenerate_mesh``).

	Returns:
	    io.SimulationPaths: Output-folder layout for this run.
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

	return simulation_paths


def build_materials(problem: dolfin_mech.problems.Problem, user_inputs: UserInputs) -> Tuple[Any, Any, ActiveMaterial]:
	r"""Build the passive gel/pillar Neo-Hookean laws and the anisotropic active fiber law.

	``ActiveParams.phi_c`` reads the *solved* ``problem.phic_subsol.subfunc``, and
	``f0`` is built from the *solved* :math:`\theta,\varphi` subsols
	(:func:`spherical_mod.f0_from_theta_phi`) -- both genuine transport unknowns here.

	Returns:
	    Tuple[Any, Any, ActiveMaterial]: ``(gel_material, pillar_material, active_material)``.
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
		phi_c=problem.phic_subsol.subfunc,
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


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Register the six monolithic subsols and build every field they depend on.

	Registers, in order, ``displacement_subsol`` (:math:`\mathbf{u}_s`),
	``theta_subsol``/``phi_subsol`` (:math:`\theta,\varphi`, seeded isotropically
	via :func:`fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0`),
	``pl_subsol`` (:math:`p_l`), ``phic_subsol`` (:math:`\Phi_c`, seeded from
	:func:`cell_fraction_porous.build_initial_phi_c_field`), and ``phis_subsol``
	(:math:`\tilde\phi_s`) -- see the module docstring, section 2, for their FE
	families/degrees. Also builds the data (not solved) fields
	:attr:`problem.phi_s0` (:math:`\Phi_{s,0}`, section 7) and
	:attr:`problem.k_l_tensor` (:math:`\mathbf{K}_L(\mathbf{X})`, section 5.1),
	and validates ``phi_s_gel_init + phi_c_init < 1`` via
	:func:`cell_fraction_porous.validate_gel_saturation`.

	Args:
	    mesh (dolfin.Mesh): The domain mesh, as returned by :func:`fenicsoft.io.load_mesh_data`.
	    domains_mf (dolfin.MeshFunction): Cell (volume) physical-group tags.
	    boundaries_mf (dolfin.MeshFunction): Facet (boundary) physical-group tags.
	    points_mf (dolfin.MeshFunction): Point-tagged mesh function (QOI probes).
	    user_inputs (UserInputs): Simulation configuration.

	Returns:
	    dolfin_mech.problems.Problem: The problem with every subsol registered and
	        its solution function space built, ready for :func:`set_weak_form_and_bcs`.
	"""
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

	problem.pressure_degree = user_inputs.displacement_degree - 1
	problem.pl_subsol = problem.add_scalar_subsol(
		name=user_inputs.pressure_name,
		family=user_inputs.pressure_family,
		degree=problem.pressure_degree,
		init_val=0.0,
	)

	pillar_marker_ints = [int(m) for m in _PILLAR_MARKERS]

	cell_fraction_porous.validate_gel_saturation(user_inputs.phi_s_gel_init, user_inputs.phi_c_init)
	phi_s0_field = cell_fraction_porous.build_initial_phi_s0_field(
		mesh, domains_mf, pillar_marker_ints, user_inputs.phi_s_gel_init, name=user_inputs.phi_s0_name
	)
	phi_c_init_field = cell_fraction_porous.build_initial_phi_c_field(
		mesh,
		domains_mf,
		pillar_marker_ints,
		user_inputs.phi_c_init,
		family=user_inputs.cell_fraction_family,
		degree=problem.pressure_degree,
		name=f"{user_inputs.cell_fraction_name}_init",
	)
	problem.phi_s0 = phi_s0_field  # Lagrangian solid content: data, not a solved unknown.

	problem.phic_subsol = problem.add_scalar_subsol(
		name=user_inputs.cell_fraction_name,
		family=user_inputs.cell_fraction_family,
		degree=problem.pressure_degree,
		init_fun=phi_c_init_field,
	)

	problem.phis_subsol = problem.add_scalar_subsol(
		name=user_inputs.substrate_smoothed_name,
		family=user_inputs.substrate_smoothed_family,
		degree=problem.pressure_degree,
		init_val=user_inputs.phi_s_gel_init,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	# NOTE: With mesh coordinates rescaled to X_hat = X / L0 (see `main`, right after
	# `io.load_mesh_data`) and U interpreted as the dimensionless u_hat = u_s / L0 (the same
	# subsol, no separate field), grad_{X_hat}(u_hat) = grad_X(u_s) automatically -- so plain
	# Kinematics already reproduces the exact physical F, J, C, ... with no wrapper needed. See
	# the module docstring's "Nondimensionalization" section, and `src.ScaledKinematics`'s own
	# module docstring for the field-level-only alternative this demo does *not* currently use.
	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)

	for step_idx, step in enumerate(user_inputs.steps):
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt, dt_max=step.max_dt)
		if step.min_simu_seconds is not None:
			problem.steps[step_idx].min_simu_seconds = step.min_simu_seconds

	problem.k_l_scalar = permeability.build_hydraulic_conductivity_scalar_field(
		mesh,
		domains_mf,
		pillar_marker_ints,
		user_inputs.hydraulic_conductivity_scalar,
		pillar_permeability_ratio=user_inputs.pillar_permeability_ratio,
		name=user_inputs.hydraulic_conductivity_name,
	)
	problem.k_l_tensor = permeability.as_isotropic_conductivity_tensor(problem.k_l_scalar)

	return problem


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Assemble every weak-form operator (:math:`R_u,R_{\theta,\varphi},R_p,R_c,R_s`) and all BCs.

	Registers, per load step: ``HyperElasticity`` (gel + pillar,
	:math:`R_u`'s passive part) and ``FluidStress`` (:math:`R_u`'s poromechanical
	coupling term), ``OrientationChange`` (theta and phi instances) over gel and pillar markers alike
	(:math:`R_{\theta,\varphi}`), ``DarcyGradient``/``ChangeRate`` on
	:math:`J` (whole-mesh :math:`R_p` terms) plus ``SaturatedHaptotaxisFluxSmooth``/
	``IsotropicDiffusion`` (gel-only :math:`R_p` flux terms),
	``ChangeRate``/``SaturatedProliferation``/``SaturatedHaptotaxisFluxSmooth``/
	``IsotropicDiffusion`` (gel-only :math:`R_c`) plus ``PillarInteriorIdentity``
	(pillar-only :math:`R_c`), and ``SubstrateProjection`` (:math:`R_s`). See the
	module docstring, section 4, for every residual's exact math, and section 5
	for exactly how :math:`p_l`/:math:`\Phi_c` are (and are not) restricted to
	the gel.

	Then registers the three Dirichlet BC sets (module docstring, section 8):
	:math:`\mathbf{u}_s=\mathbf{0}` on ``PILLAR_BASE_*``, :math:`p_l=0` on the
	six ``*_GEL`` envelope tags, and :math:`\Phi_c=0` on ``SIDE_PILLARS_*`` --
	and finally every FOI/QOI exported for post-processing.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem returned by :func:`initialise_problem`.
	    boundaries_mf (dolfin.MeshFunction): Facet (boundary) physical-group tags, used both
	        for the Dirichlet constraints above and (via ``problem.dV``) already consumed
	        by the domain-restricted operators.
	    user_inputs (UserInputs): Simulation configuration.

	Returns:
	    dolfin_mech.problems.Problem: The fully assembled problem, ready for
	        :func:`apply_initial_bcs` and :func:`solve_problem`.
	"""
	# Full nondimensionalization (module docstring, "Nondimensionalization" section). Two
	# independent steps combine into each operator's own `scale_factor` below:
	#  (1) Value-preserving mesh/pressure correction: mesh coordinates are rescaled to
	#      X_hat = X / L0 (see `main`), and the pressure subsol carries p_hat = p_l / mu0. Every
	#      residual contribution picks up an L0-power from its own measure (dx -> 1/L0**3,
	#      dS -> 1/L0**2) and grad() count (each grad_Xhat = L0 * grad_X), plus 1/mu0 if it reads
	#      p_hat directly. Undoing exactly that factor reproduces the raw-SI residual bit-for-bit
	#      (see each operator's own "value-preserving" factor in the inline comments).
	#  (2) Row normalization: dividing (1)'s value-preserving contribution by that *residual's*
	#      own normalization constant N (R_u: mu0*L0**3; R_theta,R_phi and R_c's gel part:
	#      L0**3/t0; R_p: mu0*L0**3/t0; R_s: L0**3 -- see the module docstring) turns the raw-SI
	#      residual into the genuinely dimensionless R_hat = R_SI / N. Combined with (1), each
	#      `scale_factor` below is thus `value_preserving_factor / N_row`, so what gets assembled
	#      and solved is bit-for-bit the dimensionless system, without touching any physical input
	#      data (material moduli, permeability/viscosity, transport coefficients, remodel_tau, or
	#      Step durations all stay SI: dividing an already-exact R_SI by the constant N is the same
	#      real number whether performed via `scale_factor` or via rescaling data before assembly).
	#  PillarInteriorIdentity's R_c-pillar term additionally gets the practical fix noted after its
	#  own row in the module docstring (multiply by R0 = 1/t0 to remove a bare leftover constant
	#  that dividing by R_c's own N alone would otherwise leave) -- its final scale_factor collapses
	#  to exactly 1 (see its own inline derivation below).
	length_scale = user_inputs.scales.length if user_inputs.nondimensionalize else 1.0
	stress_scale = user_inputs.scales.stress if user_inputs.nondimensionalize else 1.0
	time_scale = user_inputs.scales.time if user_inputs.nondimensionalize else 1.0

	gel_material, pillar_material, active_material = build_materials(problem, user_inputs)

	# --- Whole-mesh operators: gel and pillar alike. ---
	operator_darcy_gradient = fenicsoft.operators.DarcyGradient(
		function=problem.pl_subsol.subfunc,
		test=problem.pl_subsol.dsubtest,
		conductivity=problem.k_l_tensor,
		dx=problem.dV,
		# Value-preserving: 2 grad()s (function, test) -> L0**2; dx -> 1/L0**3; function=p_hat
		# -> 1/mu0. Net 1/(mu0*L0); value-preserving factor = mu0*L0. Row R_p, N_p =
		# mu0*L0**3/t0; final scale_factor = (mu0*L0)/N_p = t0/L0**2.
		scale_factor=time_scale / length_scale**2,
	)

	# --- Darcy consolidation
	operator_change_rate_p = fenicsoft.operators.ChangeRate(
		function=problem.kinematics.J,
		function_old=problem.kinematics.J_old,
		test=problem.pl_subsol.dsubtest,
		dx=problem.dV,
		# Value-preserving: no grad(); dx -> 1/L0**3 (J is already dimensionless/physical-exact);
		# value-preserving factor = L0**3. Row R_p, N_p = mu0*L0**3/t0; final scale_factor =
		# L0**3/N_p = t0/mu0.
		scale_factor=time_scale / stress_scale,
	)

	operator_liquid_stress = fenicsoft.operators.fluid_stress.triphasic.pk1.FluidStress(
		kinematics=problem.kinematics,
		function=problem.pl_subsol.subfunc,
		phi_c=problem.phic_subsol.subfunc,
		test=problem.displacement_subsol.dsubtest,
		measure=problem.dV,
		# Value-preserving: 1 grad() (test) -> L0; measure=dV -> 1/L0**3; function=p_hat ->
		# 1/mu0. Net 1/(mu0*L0**2); value-preserving factor = mu0*L0**2. Row R_u, N_u =
		# mu0*L0**3; final scale_factor = (mu0*L0**2)/N_u = 1/L0.
		scale_factor=1.0 / length_scale,
	)
	operator_phis_projection = cell_ops.SubstrateProjection(
		phi_s_func=problem.phis_subsol.subfunc,
		test_phi_s=problem.phis_subsol.dsubtest,
		kin_j=problem.kinematics.J,
		phi_s0=problem.phi_s0,
		measure=problem.dV,
		# Value-preserving: no grad(); measure -> 1/L0**3 (phi_s_func/phi_s0/J all
		# unrescaled/physical-exact); value-preserving factor = L0**3. Row R_s, N_s = L0**3;
		# final scale_factor = L0**3/N_s = 1 -- the row normalization exactly cancels the
		# value-preserving factor for this operator.
		scale_factor=1.0,
	)

	for step_idx in range(len(problem.steps)):
		for marker in _GEL_MARKERS:
			gel_dx = problem.dV(int(marker))
			problem.add_operator(
				fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
					disp=problem.displacement_subsol.subfunc,
					disp_test=problem.displacement_subsol.dsubtest,
					material=gel_material,
					measure=gel_dx,
					k_step=step_idx,
					# Value-preserving: 1 grad() (via derivative(F, disp, disp_test)); measure ->
					# 1/L0**3. Net 1/L0**2; value-preserving factor = L0**2 (pk1 is already
					# physical-exact, built from F/J/C). Row R_u, N_u = mu0*L0**3; final
					# scale_factor = L0**2/N_u = 1/(mu0*L0).
					scale_factor=1.0 / (stress_scale * length_scale),
				),
				k_step=step_idx,
			)
			# R_c (cell species conservation) and its own R_p flux contributions: gel-only.
			problem.add_operator(
				cell_ops.SaturatedHaptotaxisFluxSmooth(
					problem.phic_subsol.subfunc,
					problem.phis_subsol.subfunc,
					user_inputs.rho_s,
					problem,
					user_inputs.hapt_coeff,
					user_inputs.phi_c_max,
					problem.pl_subsol.dsubtest,
					gel_dx,
					# Value-preserving: 2 grad()s (inside Q, and test) -> L0**2; measure -> 1/L0**3.
					# Net 1/L0; value-preserving factor = L0. Row R_p, N_p = mu0*L0**3/t0; final
					# scale_factor = L0/N_p = t0/(mu0*L0**2).
					scale_factor=time_scale / (stress_scale * length_scale**2),
				),
				k_step=step_idx,
			)
			problem.add_operator(
				cell_ops.IsotropicDiffusion(
					problem.phic_subsol.subfunc,
					problem,
					user_inputs.cellular_diffusion,
					problem.pl_subsol.dsubtest,
					gel_dx,
					# Value-preserving: 2 grad()s (inside Q, and test) -> L0**2; measure -> 1/L0**3.
					# Net 1/L0; value-preserving factor = L0. Row R_p, N_p = mu0*L0**3/t0; final
					# scale_factor = L0/N_p = t0/(mu0*L0**2).
					scale_factor=time_scale / (stress_scale * length_scale**2),
				),
				k_step=step_idx,
			)
			problem.add_operator(
				fenicsoft.operators.ChangeRate(
					function=problem.phic_subsol.subfunc,
					function_old=problem.phic_subsol.func_old,
					test=problem.phic_subsol.dsubtest,
					dx=gel_dx,
					# Value-preserving: no grad(); dx -> 1/L0**3 (Phi_c is unrescaled/dimensionless);
					# value-preserving factor = L0**3. Row R_c (gel), N_c = L0**3/t0; final
					# scale_factor = L0**3/N_c = t0.
					scale_factor=time_scale,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				cell_ops.SaturatedProliferation(
					problem.phic_subsol.subfunc,
					user_inputs.prol_coeff,
					user_inputs.phi_c_max,
					problem.phic_subsol.dsubtest,
					gel_dx,
					# Value-preserving: no grad(); dx -> 1/L0**3; value-preserving factor = L0**3.
					# Row R_c (gel), N_c = L0**3/t0; final scale_factor = L0**3/N_c = t0.
					scale_factor=time_scale,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				cell_ops.SaturatedHaptotaxisFluxSmooth(
					problem.phic_subsol.subfunc,
					problem.phis_subsol.subfunc,
					user_inputs.rho_s,
					problem,
					user_inputs.hapt_coeff,
					user_inputs.phi_c_max,
					problem.phic_subsol.dsubtest,
					gel_dx,
					# Value-preserving: 2 grad()s (inside Q, and test) -> L0**2; measure -> 1/L0**3.
					# Net 1/L0; value-preserving factor = L0. Row R_c (gel), N_c = L0**3/t0; final
					# scale_factor = L0/N_c = t0/L0**2.
					scale_factor=time_scale / length_scale**2,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				cell_ops.IsotropicDiffusion(
					problem.phic_subsol.subfunc,
					problem,
					user_inputs.cellular_diffusion,
					problem.phic_subsol.dsubtest,
					gel_dx,
					# Value-preserving: 2 grad()s (inside Q, and test) -> L0**2; measure -> 1/L0**3.
					# Net 1/L0; value-preserving factor = L0. Row R_c (gel), N_c = L0**3/t0; final
					# scale_factor = L0/N_c = t0/L0**2.
					scale_factor=time_scale / length_scale**2,
				),
				k_step=step_idx,
			)

		for marker in _PILLAR_MARKERS:
			pillar_dx = problem.dV(int(marker))
			problem.add_operator(
				fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
					disp=problem.displacement_subsol.subfunc,
					disp_test=problem.displacement_subsol.dsubtest,
					material=pillar_material,
					measure=pillar_dx,
					k_step=step_idx,
					# Same derivation as the gel HyperElasticity instance above: final scale_factor =
					# 1/(mu0*L0).
					scale_factor=1.0 / (stress_scale * length_scale),
				),
				k_step=step_idx,
			)
			# Phi_c forced to 0 over the whole pillar interior (CG1-safe, see cell_fraction_porous).
			problem.add_operator(
				cell_fraction_porous.PillarInteriorIdentity(
					function=problem.phic_subsol.subfunc,
					test=problem.phic_subsol.dsubtest,
					measure=pillar_dx,
					# Value-preserving: no grad(); measure -> 1/L0**3; value-preserving factor =
					# L0**3 -- this is the "orphan constant" case with no natural coefficient of its
					# own to fold the correction into (see the provisional test module's own
					# docstring). Row R_c (pillar), N_c = L0**3/t0 (same row as the gel transport
					# terms); dividing gives t0, which per the module docstring's own practical fix
					# (multiply by R0 = 1/t0 to remove the bare leftover constant this term would
					# otherwise carry, see section 7.4) becomes final scale_factor = t0 * (1/t0) = 1.
					scale_factor=1.0,
				),
				k_step=step_idx,
			)

		for marker in (*_GEL_MARKERS, *_PILLAR_MARKERS):
			problem.add_operator(
				orientation_change_op.OrientationChange(
					angle=problem.theta_subsol.subfunc,
					angle_old=problem.theta_subsol.func_old,
					test=problem.theta_subsol.dsubtest,
					kinematics=problem.kinematics,
					tau=user_inputs.remodel_tau,
					activation=active_material.p_act,
					dx=problem.dV(int(marker)),
					f0_builder=lambda th: spherical_mod.f0_from_theta_phi(th, problem.phi_subsol.subfunc),
					# Value-preserving: no grad() (theta is DG0, no spatial coupling term); dx ->
					# 1/L0**3; value-preserving factor = L0**3 (kinematics.C is already
					# physical-exact). Row R_theta,phi, N = L0**3/t0; final scale_factor =
					# L0**3/N = t0.
					scale_factor=time_scale,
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
					activation=active_material.p_act,
					dx=problem.dV(int(marker)),
					f0_builder=lambda ph: spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, ph),
					# Same derivation as the theta OrientationChange instance above: final
					# scale_factor = t0.
					scale_factor=time_scale,
				),
				k_step=step_idx,
			)

		problem.add_operator(operator=operator_darcy_gradient, k_step=step_idx)
		problem.add_operator(operator=operator_change_rate_p, k_step=step_idx)
		problem.add_operator(operator=operator_liquid_stress, k_step=step_idx)
		problem.add_operator(operator=operator_phis_projection, k_step=step_idx)

	# --- Displacement BC: all twelve pillar bases clamped. ---
	for step_idx in range(len(problem.steps)):
		for marker in _PILLAR_BASE_MARKERS:
			problem.add_constraint(
				V=problem.displacement_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=int(marker),
				val=[0.0, 0.0, 0.0],
				k_step=step_idx,
			)

	# --- p_l = 0 on the six native gel-envelope facet tags. ---
	for step_idx in range(len(problem.steps)):
		for marker in _GEL_ENVELOPE_MARKERS:
			problem.add_constraint(
				V=problem.pl_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=int(marker),
				val=0.0,
				k_step=step_idx,
			)

	# --- Phi_c Dirichlet BC at the native gel/pillar interface, commented out: forcing phi_c to
	# exactly 0.0 at the interface can itself be a source of the negative-phi_c/convergence
	# difficulties seen on this case, since it forbids any jump and can force the solver towards
	# a corner of admissible values right at the boundary. Left off for now -- with no Dirichlet
	# BC here, phi_c gets FEM's usual natural (zero-flux) boundary condition. Uncomment either
	# this block (hard 0.0) or the InterfaceResistance-based Robin/penalty alternative just below
	# (soft, spring-like coupling towards 0.0, which does allow a jump) if a future case needs the
	# interface value actively constrained.
	# for step_idx in range(len(problem.steps)):
	# 	for marker in _SIDE_PILLARS_MARKERS:
	# 		problem.add_constraint(
	# 			V=problem.phic_subsol.fs,
	# 			sub_domains=boundaries_mf,
	# 			sub_domain_id=int(marker),
	# 			val=0.0,
	# 			k_step=step_idx,
	# 		)

	# --- Alternative: soft InterfaceResistance coupling of phi_c towards 0.0 at the same
	# interface, instead of a hard Dirichlet BC -- allows a jump across the interface rather than
	# forbidding one, potentially easing the negative-phi_c risk discussed above.
	# `resistance` is a tunable penalty: smaller values couple phi_c more strongly towards
	# `p_lumen` (approaching the hard-Dirichlet limit), larger values couple it more weakly.
	for step_idx in range(len(problem.steps)):
		for marker in _SIDE_PILLARS_MARKERS:
			problem.add_operator(
				operator=fenicsoft.operators.InterfaceResistance(
					p_pore=problem.phic_subsol.subfunc,
					p_test=problem.phic_subsol.dsubtest,
					p_lumen=0.0,
					resistance=1.0,
					measure=problem.dS(int(marker)),
					# Value-preserving: no grad(); measure=dS is a *facet* (2D) measure -> 1/L0**2,
					# not 1/L0**3; value-preserving factor = L0**2 (p_pore=phi_c is unrescaled).
					# Not part of the LaTeX note's own Eq. system (an additional interface
					# mechanism, see the module docstring section 5.2); treated as another R_c row
					# contribution by analogy, N_c = L0**3/t0; final scale_factor = L0**2/N_c =
					# t0/L0.
					scale_factor=time_scale / length_scale,
				),
				k_step=step_idx,
			)

	# --- FOIs. ---
	problem.add_foi(
		name=user_inputs.foi_jacobian_name, expr=problem.kinematics.J, fs=problem.sfoi_fs, update_type="project"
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

	phi_c = problem.phic_subsol.subfunc
	jac = problem.kinematics.J
	phi_f_euler = 1.0 - (phi_c + problem.phi_s0) / jac
	problem.add_foi(name=user_inputs.fluid_fraction_name, expr=phi_f_euler, fs=problem.sfoi_fs, update_type="project")
	problem.add_foi(name=user_inputs.phi_s0_name, expr=problem.phi_s0, fs=problem.sfoi_fs, update_type="project")
	problem.add_foi(
		name=user_inputs.hydraulic_conductivity_name, expr=problem.k_l_scalar, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(name=user_inputs.cell_fraction_name, expr=phi_c, fs=problem.sfoi_fs, update_type="project")
	# Redimensionalized to physical Pa (raw pl_subsol.subfunc is p_hat = p_l / mu0 whenever
	# nondimensionalize is True; stress_scale is 1.0 otherwise, so this is a no-op then).
	problem.add_foi(
		name=user_inputs.pressure_name,
		expr=stress_scale * problem.pl_subsol.subfunc,
		fs=problem.sfoi_fs,
		update_type="project",
	)
	# Redimensionalized to physical metres (raw displacement_subsol.subfunc is u_hat = u_s / L0
	# whenever nondimensionalize is True) -- the field to actually inspect in ParaView, since the
	# raw "displacement" subsol output is dimensionless in that case.
	problem.add_foi(
		name=user_inputs.displacement_physical_name,
		expr=length_scale * problem.displacement_subsol.subfunc,
		fs=problem.vfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.cell_cauchy_name, expr=active_material.cauchy, fs=problem.mfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.gel_cauchy_name, expr=gel_material.cauchy, fs=problem.mfoi_fs, update_type="project"
	)
	# sigma_f = -(1 - phi_c/J) * p_l * I -- see operators.fluid_stress.triphasic.pk1.FluidStress's own
	# docstring (Cauchy form of P_f = -(J - Phi_c) * p_l * F^-T). gel_cauchy already sums P_eff + P_c
	# (gel_material = passive_gel_material + active_material_instance in build_materials), so adding
	# this fluid term gives the genuine total Cauchy stress -- the complete R_u integrand, nothing left out.
	fluid_cauchy = -(1.0 - phi_c / jac) * (stress_scale * problem.pl_subsol.subfunc) * problem.kinematics.I
	problem.add_foi(
		name=user_inputs.total_cauchy_name,
		expr=gel_material.cauchy + fluid_cauchy,
		fs=problem.mfoi_fs,
		update_type="project",
	)

	# --- QOIs. ---
	# The mesh's own coordinates are rescaled to X_hat = X / L0 whenever nondimensionalize is
	# True (see `main`), so every point-based probe below must be given in the same hat
	# coordinates -- dividing by length_scale (1.0 when not nondimensionalizing) does that.
	qoi_probe_point = [c / length_scale for c in user_inputs.core_top_center_point]

	def _current_cellular_activation(_: float) -> float:
		return active_material.current_activation

	problem.add_qoi(
		name=user_inputs.qoi_cellular_activation_name,
		expr=_current_cellular_activation,
		point=qoi_probe_point,
		update_type="direct",
	)
	problem.displacement_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=length_scale * problem.displacement_subsol.func[2],
		point=qoi_probe_point,
		update_type="direct",
	)
	problem.pl_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name="core_top_center_pressure",
		expr=stress_scale * problem.pl_subsol.func,
		point=qoi_probe_point,
		update_type="direct",
	)

	return problem


def solve_problem(
	problem: dolfin_mech.problems.Problem, simulation_paths: io.SimulationPaths, user_inputs: UserInputs
) -> bool:
	r"""Run the Newton/load-stepping solve to completion, writing XDMF/QOI output as it goes.

	Builds a :class:`dolfin_mech.core.NonlinearSolver` (``user_inputs.solver_parameters``) and
	drives it with a :class:`fenicsoft.integration.DecimatedTimeIntegrator`
	(``user_inputs.integrator_parameters``, adaptive :math:`\Delta t` acceleration/deceleration,
	plus ``user_inputs.xdmf_write_period``-throttled field-solution output -- a drop-in subclass
	of :class:`dolfin_mech.core.TimeIntegrator` that changes nothing else) across every
	registered :attr:`UserInputs.steps` load step -- the same overall pattern used by every
	other demo in this repository (e.g. ``playground_biaxial_spherical.py``'s own
	``solve_problem``, which still uses the plain base class since it has no XDMF-size problem
	of its own), rather than a single all-in-one ``Problem.solve(...)`` call.

	Args:
	    problem (dolfin_mech.problems.Problem): The fully assembled problem, after
	        :func:`set_weak_form_and_bcs` and :func:`apply_initial_bcs`.
	    simulation_paths (io.SimulationPaths): Output-folder layout, as returned by :func:`build_mesh`.
	    user_inputs (UserInputs): Simulation configuration (``solver_parameters``,
	        ``integrator_parameters``, ``xdmf_write_period``).

	Returns:
	    bool: True if the Newton/load-stepping solve reached completion successfully; False otherwise.
	"""
	integrator = integration.DecimatedTimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(problem=problem, parameters=user_inputs.solver_parameters),
		parameters=user_inputs.integrator_parameters,
		print_out=str(simulation_paths.outputs_base_name),  # type: ignore
		print_sta=str(simulation_paths.outputs_base_name),  # type: ignore
		write_qois=str(simulation_paths.results_base_name),  # type: ignore
		write_sol=str(simulation_paths.results_base_name),  # type: ignore
		write_period=user_inputs.xdmf_write_period,
		stagnation_plateau_relative_error=user_inputs.stagnation_plateau_relative_error,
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
	problem: dolfin_mech.problems.Problem, simulation_paths: io.SimulationPaths, user_inputs: UserInputs
) -> None:
	"""Checkpoint displacement, theta, phi, p_l, and phi_c for the Stage A -> Stage B handoff.

	Writes each field, via :func:`fenicsoft.io.write_function_checkpoint`, into its own
	``{name}.xdmf`` file under ``simulation_paths.results_folder`` -- read back by
	``cut_to_core_porous_spherical.py`` (module docstring, section 9). Matches the
	monophasic sibling's own convention exactly (``playground_biaxial_spherical.py``'s
	``checkpoint_solution``: ``results_folder`` for Stage A's own handoff checkpoints,
	``mesh_folder`` reserved for the mesh files themselves and, once cut, for the
	CORE-only submesh's own transferred checkpoints).

	Args:
	    problem (dolfin_mech.problems.Problem): The converged problem, after :func:`solve_problem`
	        has returned True.
	    simulation_paths (io.SimulationPaths): Output-folder layout, as returned by :func:`build_mesh`.
	    user_inputs (UserInputs): Simulation configuration (the ``checkpoint_*_name`` file stems).

	Note:
	    Whenever ``user_inputs.nondimensionalize`` is True, ``displacement_subsol``/``pl_subsol``
	    hold the dimensionless ``u_hat``/``p_hat`` (see the module docstring's
	    "Nondimensionalization" section) -- each ``field_copy`` is redimensionalized to physical
	    metres/pascals before being written, so every checkpoint file always holds physical SI
	    values regardless of ``nondimensionalize``, matching the mesh, which `main` has already
	    restored to physical coordinates by the time this runs -- exactly what
	    ``cut_to_core_porous_spherical.py`` (loading its own, never-rescaled copy of the mesh)
	    expects.
	"""
	length_scale = user_inputs.scales.length if user_inputs.nondimensionalize else 1.0
	stress_scale = user_inputs.scales.stress if user_inputs.nondimensionalize else 1.0
	redim_factor = {
		id(problem.displacement_subsol): length_scale,
		id(problem.pl_subsol): stress_scale,
	}
	for subsol, name in (
		(problem.displacement_subsol, user_inputs.checkpoint_displacement_name),
		(problem.theta_subsol, user_inputs.checkpoint_theta_name),
		(problem.phi_subsol, user_inputs.checkpoint_phi_name),
		(problem.pl_subsol, user_inputs.checkpoint_pressure_name),
		(problem.phic_subsol, user_inputs.checkpoint_cell_fraction_name),
	):
		field_copy = subsol.func.copy(deepcopy=True)
		factor = redim_factor.get(id(subsol), 1.0)
		if factor != 1.0:
			field_copy.vector()[:] *= factor
		io.write_function_checkpoint(
			field_copy, simulation_paths.results_folder / f"{name}.xdmf", name=subsol.func.name()
		)


def apply_initial_bcs(problem: dolfin_mech.problems.Problem) -> None:
	"""Force the initial solution vector to satisfy every registered Dirichlet BC.

	``add_constraint`` registers each Dirichlet BC for use during the Newton
	solve, but does not by itself touch the *initial* monolithic solution
	vector (``problem.sol_func``) -- built from each subsol's own
	``init_val``/``init_fun``, which need not already satisfy those
	constraints (e.g. ``Phi_c``'s own initial field defaults gel/pillar
	interface vertices to the gel's own value as a Newton guess, only
	overridden to exactly zero once the interface Dirichlet BC is actually
	applied -- see ``cell_fraction_porous.build_initial_phi_c_field``'s own
	docstring). Skipping this leaves the very first residual/Jacobian
	evaluation inconsistent with the BCs it is about to be solved under.
	Applies every global constraint, then every constraint local to the
	first load step (``k_step=0``), directly onto ``problem.sol_func``'s
	vector, so the very first Newton iterate already satisfies both.

	Args:
	    problem (dolfin_mech.problems.Problem): The fully assembled problem, after
	        :func:`set_weak_form_and_bcs` and before :func:`solve_problem`.
	"""
	for constraint in problem.constraints:
		constraint.bc.apply(problem.sol_func.vector())
	if len(problem.steps) > 0:
		for constraint in problem.steps[0].constraints:
			constraint.bc.apply(problem.sol_func.vector())


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	r"""Run the Stage A porous (BMT, all-clamped, triphasic) microtissue simulation.

	Drives the full pipeline in order: :func:`build_mesh` (Gmsh generation +
	XDMF conversion, skipped if a matching mesh already exists),
	:func:`fenicsoft.io.load_mesh_data`, then -- whenever ``user_inputs.nondimensionalize`` is
	True (module docstring, "Nondimensionalization" section) -- an in-place, in-memory-only
	rescale of the loaded mesh's own coordinates to :math:`\hat X = X / L_0`, never written back
	to the on-disk mesh files (so ``cut_to_core_porous_spherical.py``, which reloads those files
	independently, always sees the physical mesh). Then :func:`initialise_problem`,
	:func:`set_weak_form_and_bcs`, :func:`apply_initial_bcs`, :func:`solve_problem`, and, on
	success, the mesh coordinates are rescaled back to physical metres before
	:func:`checkpoint_solution` writes the Stage A -> Stage B handoff (module docstring,
	section 9) -- so the checkpoint files' own embedded geometry always matches what
	``cut_to_core_porous_spherical.py`` independently loads, regardless of
	``nondimensionalize``.

	Args:
	    user_inputs (UserInputs): Simulation configuration. Defaults to :class:`UserInputs`'s
	        own field defaults.

	Returns:
	    bool: True if the simulation and temporal integration reached completion
	        successfully; False otherwise.
	"""
	simulation_paths = build_mesh(user_inputs)
	mesh, domains_mf, boundaries_mf, points_mf = io.load_mesh_data(
		simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	)

	if user_inputs.nondimensionalize:
		# In-place, in-memory only: the on-disk mesh files (read again, unmodified, by both a
		# regenerate_mesh=False rerun of this same script and by cut_to_core_porous_spherical.py)
		# are never touched. Every grad() taken from here on is w.r.t. these hat coordinates.
		mesh.coordinates()[:] /= user_inputs.scales.length
		mesh.bounding_box_tree().build(mesh)

	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)
	problem = set_weak_form_and_bcs(problem, boundaries_mf, user_inputs)
	apply_initial_bcs(problem)

	success = solve_problem(problem, simulation_paths, user_inputs)
	if success:
		if user_inputs.nondimensionalize:
			# Restore physical coordinates before checkpointing -- see checkpoint_solution's own
			# Note. Nothing downstream in this function still needs the hat mesh.
			mesh.coordinates()[:] *= user_inputs.scales.length
		checkpoint_solution(problem, simulation_paths, user_inputs)
	return success


if __name__ == "__main__":
	io.configure_logging(rank)
	sim_success = main()

	import os
	import sys

	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		comm.Abort(errorcode=1)

	os._exit(0)
