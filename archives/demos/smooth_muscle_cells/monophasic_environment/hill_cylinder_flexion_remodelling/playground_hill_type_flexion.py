# ----------------------------------- #
# Author:         Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Fund:         ANR ROSALY         #
# Date:         27-07-2026         #
# ----------------------------------- #

r"""Exhaustive FEniCS Playground for Hill-type Active Stress under Four-Point Bending.

This module extends ``hill_cylinder_remodelling`` with an **external**
mechanical loading path: symmetric four-point bending of the same solid
cylinder, imposed through a prescribed (Dirichlet) displacement field over
the two flat end faces rather than through contact with a loading rig.
Combined with the pre-existing
Hill-type active stress and fiber remodeling machinery, this lets the
cellular fiber field (:math:`\mathbf{f}_0`) reorient under a *heterogeneous*
stress state (traction on one side, compression on the other, shear near
the ends) rather than only under its own contraction.

Recall: analytical four-point bending of a circular beam
----------------------------------------------------------
The full derivation lives in :mod:`analytics.beam_bending`; it is
recalled here because it is the theoretical basis for the imposed boundary
conditions below. For a beam of length :math:`L` (mapped to the cylinder's
height, along the global :math:`z` axis) simply supported at :math:`z=0`
and :math:`z=L`, with two equal point loads :math:`P` applied symmetrically
at :math:`z=a` and :math:`z=L-a`:

.. math::

    M(z) =
    \begin{cases}
        P\,z, & 0 \le z \le a \\
        P\,a, & a \le z \le L-a \\
        P\,(L-z), & L-a \le z \le L
    \end{cases}
    \qquad
    V(z) =
    \begin{cases}
        P, & 0 \le z < a \\
        0, & a < z < L-a \\
        -P, & L-a < z \le L
    \end{cases}

The central span (between the two load points) is in **pure bending**
(zero shear), while the two outer spans combine bending *and* shear -- this
is why four-point bending is used to probe both loading modes in a single
specimen. The bending (axial) stress varies linearly across the section,
:math:`\sigma_{zz}(z, y) = -M(z)\,y / I` with :math:`I=\pi R^4/4` for the
solid circular cross-section of radius :math:`R`, giving traction on one
side of the neutral axis (:math:`y=0`) and compression on the other; the
shear stress :math:`\tau(z,y) = V(z)(R^2-y^2)/(3I)` peaks at the neutral
axis and vanishes at the outer fibers.

The imposed displacement field is the *exact* rigid finite-rotation
reconstruction, :math:`u_z(y) = -y\,\sin\theta(z_0)`, :math:`u_y(y) =
w(z_0) + y\,(\cos\theta(z_0)-1)`, :math:`u_x = 0`, evaluated at each flat
end face (:math:`z_0=0` and :math:`z_0=L`). Both :math:`u_y` and
:math:`u_z` vary with :math:`y`; only the small-angle limit of this field
reduces to the more familiar linearized form :math:`u_z \approx
-y\,\theta(z_0)`, :math:`u_y \approx w(z_0)`. See
:func:`~analytics.beam_bending.rigid_cross_section_point_displacement`.

Note:
    This prescribes the analytically-predicted *rotation* at the two flat
    end faces as an essential (Dirichlet) condition, even though a real
    simple support leaves the cross-section free to rotate
    (:math:`M(0)=M(L)=0` is naturally satisfied there instead). This
    "kinematically-consistent" simplification avoids modeling roller
    contact and keeps this first version of the demo simple; it still
    reproduces the correct traction/compression/shear pattern inside the
    domain. The lateral ``WALL`` is left traction-free, exactly as in
    ``hill_cylinder_remodelling``.

Note:
    ``dolfin_mech``'s ``Constraint``/``TimeVaryingConstant`` only support a
    single spatially-*uniform* value per constraint, but both :math:`u_y(y)`
    and :math:`u_z(y)` genuinely vary across the face -- so neither can be
    imposed with an ordinary whole-marker ``Constraint`` (only :math:`u_x=0`
    qualifies for that). Instead,
    :class:`~fenicsoft.constraints.ExpressionFaceConstraint` builds a
    ``dolfin.DirichletBC`` directly from a ``dolfin.Expression``, so the
    field is imposed *exactly*, continuously, at every point of the
    ``BOTTOM``/``TOP`` markers -- not just at a discrete set of pinned
    vertices. Earlier versions of this demo, before that class existed,
    approximated the rigid end face by individually pinning a handful of
    representative points (extrados/intrados only), then a bounded
    subsampled set of the face's actual mesh vertices with
    ``method="pointwise"``, sometimes combined with a small-angle-
    linearized (rather than exact) target formula for :math:`u_y`. Both
    approximations left the imposed field either under-constrained (visible
    in ParaView as needle-like spikes where the cells' active contraction
    dragged unconstrained face regions inward) or, once densified without
    also correcting the linearization, internally geometrically
    inconsistent enough to make the assembled system ill-conditioned
    ("linear solver failed"). See :func:`set_weak_form_and_bcs` and
    :mod:`fenicsoft.constraints.expression_face_constraint`.

Mathematical Formulation
------------------------
Identical to ``hill_cylinder_remodelling``: the weak form of static
equilibrium in the reference configuration :math:`\Omega_0` is

.. math::

    \int_{\Omega_0} \mathbf{P}(\mathbf{u}) : \delta \mathbf{F} \, dV_0 = 0 \quad \forall \delta \mathbf{u} \in \mathcal{V}_0

with :math:`\mathbf{P} = \mathbf{P}_{passive} + \mathbf{P}_{active} + \mathbf{P}_{volumetric}`,
the passive matrix a Neo-Hookean law, and the active stress generated along
the (possibly remodeling) fiber field :math:`\mathbf{f}_0`.

Cellular Distribution
--------------------------------
Unchanged from ``hill_cylinder_remodelling``: the active cell volume
fraction is distributed with a flat-top smoothed step function so that the
cylinder's core is homogeneous while dropping to zero near the two
(now bent) end faces,

.. math::

    \phi_c(z) = \frac{\phi_{max}}{4} \left[1 + \tanh\left(\frac{z - L_{layer}}{\epsilon}\right)\right] \left[1 + \tanh\left(\frac{H - z - L_{layer}}{\epsilon}\right)\right]

Boundary Conditions
-------------------
* **Bottom face** (:math:`z=0`, whole ``BOTTOM`` marker): :math:`u_x=0` imposed uniformly over the
  whole face; :math:`(u_y, u_z)(y) = (w(0) + y(\cos\theta(0)-1),\, -y\,\sin\theta(0))` imposed
  continuously over the whole face (every point, not a discrete sample), held throughout
  contraction and sustainment.
* **Top face** (:math:`z=H`, whole ``TOP`` marker): idem at the other end, with :math:`w(H)`,
  :math:`\theta(H)`.
* **Wall**: traction-free (natural boundary condition), as in ``hill_cylinder_remodelling``.

Loading / Activation Protocol
------------------------------
Three steps, mirroring the ramp/hold structure of ``hill_cylinder_remodelling``
but adding the imposed bending field as its own driven quantity. The two
phases requested for the flexion test -- **contraction** then
**sustainment** -- are steps 1 and 2; step 0 is a short numerical ramp-in
of the imposed boundary condition (avoiding an instantaneous jump for the
nonlinear solver), with active power held at zero:

.. list-table::
   :widths: 10 25 15 50
   :header-rows: 1

   * - Step
     - Name
     - Active power :math:`p_{act}`
     - Imposed bending displacement
   * - 0
     - Flexion onset
     - held at 0
     - ramped 0 -> target (rigid end-face rotation/translation from the analytical solution)
   * - 1
     - Contraction
     - ramped 0 -> 1
     - held at target
   * - 2
     - Sustainment
     - held at 1
     - held at target

Step 2 is deliberately long: it gives the remodeling ODE
(``remodel_fibers_strain`` / ``remodel_fibers_stress``) time to integrate
while the cylinder sits in the fully bent, fully contracted state, so that
:math:`\mathbf{f}_0` can visibly reorient differently on the traction side,
the compression side, and in the shear-dominated end spans.

Note:
    Per ``dolfin_mech.core.constraint.Constraint``/``TimeVaryingConstant``,
    a plain ``val`` is held constant for the whole step it is set on, while
    a ``(val_ini, val_fin)`` pair is linearly interpolated over that step's
    normalized time. :class:`~fenicsoft.constraints.ExpressionFaceConstraint`
    mirrors this with its own ``(tau_ini, tau_fin)`` ramp on a scalar
    amplitude multiplying the (time-invariant) spatial shape. Step 0
    therefore passes ``tau_ini=0``/``tau_fin=1`` for :math:`u_y`/:math:`u_z`
    (and ``val_ini=0``/``val_fin=0`` for :math:`u_x`), ramping the bending
    field in from the undeformed state; steps 1 and 2 pass
    ``tau_ini=tau_fin=1`` (and ``val=0`` for :math:`u_x`), holding the field
    fixed at its already-reached target -- see :func:`set_weak_form_and_bcs`.

Command-Line Parameters
-----------------------
.. list-table::
   :widths: 25 10 15 50
   :header-rows: 1

   * - Argument
     - Type
     - Default
     - Description
   * - ``--orientation``
     - ``str``
     - ``spherical``
     - Method to generate initial fibers. Choices: ``spherical``, ``direction``, ``random``, ``random_dispersed``, ``dispersed``, ``vector``.
   * - ``--enable-remodeling``
     - flag
     - ``False``
     - Triggers dynamic remodeling of the reference fiber field :math:`\mathbf{f}_0` during integration.
   * - ``--driven-by``
     - ``str``
     - ``strain``
     - Determines the driving tensor for remodeling (``strain`` aligns with :math:`\mathbf{C}`, ``stress`` aligns with PK2 stress).
   * - ``--radius``
     - ``float``
     - ``0.5``
     - Radius of the generated cylinder mesh (also the beam's cross-section radius).
   * - ``--height``
     - ``float``
     - ``5.0``
     - Height of the generated cylinder mesh (also the beam's length :math:`L`).
   * - ``--bending-target-rotation-deg``
     - ``float``
     - ``5.0``
     - Desired end-face rotation magnitude :math:`|\theta(0)|`, in degrees. The equivalent point
       load :math:`P` is solved for via :meth:`~analytics.beam_bending.FourPointBendingConfig.from_target_end_rotation`,
       so the bending amplitude stays physically sensible regardless of ``--radius``/``--height``/``--young``.
   * - ``--bending-load-span-ratio``
     - ``float``
     - ``0.3``
     - Ratio :math:`a/L` locating the load points (and the QOI probe in the shear-dominated span). Must be in :math:`(0, 0.5)`.
   * - ``--regenerate-mesh``
     - flag
     - ``True``
     - Forces Gmsh to regenerate the mesh, ignoring any existing cached XDMF files.

Analytics & Outputs
-------------------
**Quantities of Interest (QoIs):**

* ``active_power``: Current cellular activation (:math:`p_{act}`) at the cylinder's centroid.
* ``reorientation_extrados``, ``reorientation_intrados``, ``reorientation_neutral_axis``: Unsigned fiber
  reorientation angle (degrees) at the mid-span traction side (:math:`y=+R`), compression side
  (:math:`y=-R`), and neutral axis (:math:`y=0`).
* ``reorientation_shear_zone``: Idem, probed inside an outer (shear-dominated) span at :math:`z=a/2`.
* ``remodel_trigger``: Effective remodeling time-step execution tracker (only if remodeling enabled).

**Functions of Interest (FOIs, projected to DG0/CG1):**

* ``cauchy_stress_total``, ``green_lagrange_strain``: As in ``hill_cylinder_remodelling``.
* ``initial_fibers`` / ``reference_fibers`` / ``current_fibers``: Static start, evolving reference,
  and spatial push-forward fiber vectors.
* ``cell_fraction``: The spatially varying active cell density field.
* ``fiber_reorientation_angle``: New scalar map (degrees), the unsigned angle between the current
  (pushed-forward) fiber and its initial direction -- see
  :func:`fenicsoft.materials.orientation_factory_methods.fiber_reorientation_angle`. Sampling this
  field over circumferential rings at fixed axial stations gives the requested
  :math:`\theta(x)`-style map comparing the traction, compression, neutral and shear-dominated
  regions of the bent cylinder.

Examples:
    Standard run, spherical fibers, no remodeling (bending only):

    .. code-block:: bash

        python3 playground_hill_type_flexion.py

    Strain-driven remodeling with dispersed starting fibers, on a slender rod:

    .. code-block:: bash

        python3 playground_hill_type_flexion.py --orientation random_dispersed \
            --enable-remodeling --driven-by strain --radius 0.3 --height 6.0

    Larger end rotation, load points closer to the supports:

    .. code-block:: bash

        python3 playground_hill_type_flexion.py --bending-target-rotation-deg 10.0 --bending-load-span-ratio 0.2
"""  # noqa: E501

import argparse
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import dolfin
import dolfin_mech
from analytics.beam_bending import FourPointBendingConfig, deflection, rotation
from dolfin_mech.kinematics import Kinematics

from fenicsoft import integration, io
from fenicsoft.constraints import ExpressionFaceConstraint
from fenicsoft.io.mesh import convert_msh_to_xdmf, load_mesh_data
from fenicsoft.materials import fiber_orientation, parameters_conversions
# Archived law: import it from the repository root (archives/ is not installed).
import sys  # noqa: E402
_REPO_ROOT = str(Path(__file__).resolve().parents[5])
if _REPO_ROOT not in sys.path:
	sys.path.insert(0, _REPO_ROOT)
from fenicsoft.materials.cell.active.iso.law import ActivePowerConfig  # noqa: E402
from archives.src.fenicsoft.materials.cell.active.aniso.law import Constitutive as ActiveMaterial  # noqa: E402
from archives.src.fenicsoft.materials.cell.active.aniso.law import Parameters as ActiveParams  # noqa: E402
from fenicsoft.materials.iso.neo_hooke import Constitutive as NeoHookeMaterial
from fenicsoft.materials.iso.neo_hooke import Parameters as NeoHookeParams
from fenicsoft.materials.volumetric import QuadraticVolumetricPenalty, VolumetricPenaltyParameters
from fenicsoft.mesh_geometries import (
	CylinderGeometry,
	CylinderMarker,
	CylinderMeshGenerator,
	MeshOptions,
)
from fenicsoft.operators.hyper_elasticity.pk1 import HyperElasticity

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

# --------------------------------------------------------- #
# Core Orchestration                                        #
# --------------------------------------------------------- #


@dataclass(frozen=True)
class UserInputs:
	"""Configuration parameters for the Hill-type active stress under four-point bending.

	This class centralizes all geometric, material, bending, and numerical
	settings. It uses a frozen dataclass to ensure parameters remain constant
	throughout the simulation execution.
	"""

	orientation: str = "spherical"
	enable_remodeling: bool = False
	driven_by: str = "strain"
	# --- Remodeling ODE parameters (see fenicsoft.materials.orientation_factory_methods.
	# RemodelTriggerStrain / RemodelTriggerStress) ---
	remodel_tau: float = 1.0  # Characteristic remodeling time constant.
	remodel_threshold: float = 0.3  # Activation level above which the cell is able to remodel.

	# --- Orientation scenario parameters ---
	orientation_spherical_polar_angle: float = 45.0
	orientation_spherical_azimuth_angle: float = 90.0

	orientation_direction_alpha: float = 45.0
	orientation_direction_beta: float = 45.0
	orientation_direction_gamma: float = 90.0

	orientation_random_seed: int = 42

	orientation_random_dispersed_base_vector: tuple[float, float, float] = (0.0, 0.0, 1.0)
	orientation_random_dispersed_max_angle: float = 85.0
	orientation_random_dispersed_seed: int = 42

	orientation_dispersed_base_polar_angle: float = 90.0
	orientation_dispersed_base_azimuth_angle: float = 45.0
	orientation_dispersed_max_angle: float = 30.0
	orientation_dispersed_seed: int = 42

	orientation_vector: tuple[float, float, float] = (1.0, 1.0, 0.0)

	project_prefix: Path = Path("./active_cylinder_flexion_results")
	stem_name: str = "active_cylinder_flexion"
	stem_mesh_name: str = "cylinder_mesh"

	cylinder_radius: float = 0.5
	cylinder_height: float = 5.0
	mesh_min_size: float = 0.05
	mesh_max_size: float = 0.05
	regenerate_mesh: bool = True

	young: float = 10.0
	poisson: float = 0.3

	cell_max_fraction: float = 0.2
	cell_boundary_layer_ratio: float = 0.1
	cell_transition_eps: float = 0.05
	# Interpolation degree for the DG-projected cell-fraction Expression
	# (setup_materials's phi_c_expr) -- a compiled-Expression parameter, not
	# the form compiler's quadrature_degree below, though both happen to
	# default to 2.
	cell_fraction_expr_degree: int = 2

	active_f_max: float = 40.0
	active_lmbda_opt: float = 1.05
	active_width: float = 0.3

	# --- Four-point bending scenario parameters ---
	# The point load P is *not* set directly: theta(0) = -Pa(L-a)/(2EI) scales
	# with 1/R^4 (via I), so a fixed raw P can silently correspond to anything
	# from a negligible to a many-radians (unphysical) end rotation depending
	# on the geometry. Instead a target end rotation is specified, and the
	# equivalent P is solved for -- see FourPointBendingConfig.from_target_end_rotation.
	bending_target_end_rotation_deg: float = 5.0
	bending_load_span_ratio: float = 0.3  # a / L, must lie in (0, 0.5)
	# Per-step ramp schedule for the imposed end-face bending field (its
	# normalized amplitude tau, see set_weak_form_and_bcs /
	# fenicsoft.constraints.ExpressionFaceConstraint), reusing ActivePowerConfig
	# as a generic (k_step, val | val_ini/val_fin) ramp spec -- exactly the
	# same pattern as activation_configs below, just for a different quantity.
	bending_configs: Sequence[Any] = field(
		default_factory=lambda: [
			ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=1.0),  # flexion onset: ramp in
			ActivePowerConfig.constant(k_step=1, value=1.0),  # contraction: held at target
			ActivePowerConfig.constant(k_step=2, value=1.0),  # sustainment: held at target
		]
	)

	# --- Quantities-of-interest probe parameters ---
	# QOI point evaluation requires the point to fall strictly inside a mesh
	# cell; the Gmsh-generated cylinder wall is a polygonal (faceted)
	# approximation of the true circle, so a probe placed exactly at the
	# nominal radius can end up just outside the discretized surface.
	# Probing at this ratio of the radius keeps a comfortable margin while
	# remaining close to the traction/compression extremes.
	qoi_probe_radius_ratio: float = 0.9

	quadrature_degree: int = 2
	displacement_degree: int = 1
	foi_degree: int = 0

	sol_tol: list[float] = field(default_factory=lambda: [1e-6, 1e-6])
	n_iter_max: int = 15

	steps: Sequence[integration.Step] = field(
		default_factory=lambda: [
			integration.Step(duration=1.0, init_dt=0.1, min_dt=0.01),  # step 0: flexion onset
			integration.Step(duration=2.0, init_dt=0.2, min_dt=0.01),  # step 1: contraction
			integration.Step(duration=5.0, init_dt=0.2, min_dt=0.01),  # step 2: sustainment (remodeling)
		]
	)

	activation_configs: Sequence[Any] = field(
		default_factory=lambda: [
			ActivePowerConfig.constant(k_step=0, value=0.0),
			ActivePowerConfig.ramp(k_step=1, ini=0.0, fin=1.0),
			ActivePowerConfig.constant(k_step=2, value=1.0),
		]
	)

	time_integrator_param: dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2,
			"decel_coeff": 2,
		}
	)

	element_type: str = "CG"
	disp_name: str = "displacement"

	fiber_family: str = "DG"
	fiber_degree: int = 0
	fiber_name: str = "reference_fiber"
	fiber_initial_name: str = "initial_fiber"

	cell_fraction_family: str = "DG"
	cell_fraction_degree: int = 0
	cell_fraction_name: str = "cell_fraction"

	reorientation_family: str = "DG"
	reorientation_degree: int = 0
	reorientation_name: str = "fiber_reorientation_angle"


def build_bending_config(user_inputs: UserInputs) -> FourPointBendingConfig:
	"""Builds the analytical four-point bending configuration from the user inputs.

	Maps the beam's length and cross-section radius onto the cylinder's
	height and radius, and reuses the passive matrix's Young modulus as the
	stiffness entering the analytical (small-strain) beam estimate. The
	equivalent point load is solved for from the desired end rotation via
	:meth:`~analytics.beam_bending.FourPointBendingConfig.from_target_end_rotation`,
	so the imposed bending amplitude stays in the small-rotation regime
	regardless of the chosen radius/height/stiffness.

	Args:
		user_inputs: Configuration holding the cylinder geometry, passive
			stiffness, and bending scenario parameters.

	Returns:
		FourPointBendingConfig: The resulting bending problem configuration.
	"""
	return FourPointBendingConfig.from_target_end_rotation(
		length=user_inputs.cylinder_height,
		load_span=user_inputs.bending_load_span_ratio * user_inputs.cylinder_height,
		young_modulus=user_inputs.young,
		radius=user_inputs.cylinder_radius,
		target_end_rotation=math.radians(user_inputs.bending_target_end_rotation_deg),
	)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Orchestrates the four-point bending + active tissue simulation and post-processing."""
	suffix = f"_remodel_{user_inputs.driven_by}" if user_inputs.enable_remodeling else ""
	output_dir = Path(f"{user_inputs.project_prefix}_{user_inputs.orientation}{suffix}")

	simulation_paths = io.configure_environment(output_dir, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	bending_config = build_bending_config(user_inputs)

	if rank == 0:
		output_dir.mkdir(parents=True, exist_ok=True)
		remodel_status = "enabled" if user_inputs.enable_remodeling else "disabled"
		drive_info = f" (driven by: {user_inputs.driven_by})" if user_inputs.enable_remodeling else ""
		print("Initializing simulation...")
		print(f"  -> orientation   : {user_inputs.orientation}")
		print(f"  -> remodeling    : {remodel_status}{drive_info}")
		print(f"  -> aspect ratio  : r={user_inputs.cylinder_radius}, h={user_inputs.cylinder_height}")
		print(
			f"  -> bending       : target_theta0={user_inputs.bending_target_end_rotation_deg:.2f} deg "
			f"(P={bending_config.point_load:.4g}, a={bending_config.load_span:.3f})"
		)
		print(f"  -> output dir    : {output_dir}")

	begin_t = time.perf_counter()

	geometry = CylinderGeometry(radius=user_inputs.cylinder_radius, height=user_inputs.cylinder_height)
	options = MeshOptions(min_size=user_inputs.mesh_min_size, max_size=user_inputs.mesh_max_size)

	if not mesh_file_path.exists() or user_inputs.regenerate_mesh:
		msh_file = None
		if rank == 0:
			if simulation_paths.mesh_folder.exists():
				shutil.rmtree(simulation_paths.mesh_folder)
			simulation_paths.mesh_folder.mkdir(parents=True, exist_ok=True)

			with CylinderMeshGenerator(geometry, options, simulation_paths.mesh_folder) as gen:
				msh_file = gen.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			convert_msh_to_xdmf(msh_file)

	comm.barrier()

	xdmf_base_path = Path(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	mesh, _domains_mf, boundaries_mf, _ = load_mesh_data(xdmf_base_path)

	problem = initialise_problem(mesh, boundaries_mf, user_inputs)

	f0_target, f0_initial = setup_fiber_field(mesh, user_inputs)

	material, active_mat = setup_materials(problem, mesh, f0_target, user_inputs)

	problem = set_weak_form_and_bcs(problem, material, boundaries_mf, bending_config, user_inputs)

	problem = set_qois_fois(problem, active_mat, material, f0_target, f0_initial, bending_config, user_inputs)

	success = solve_problem(
		problem, simulation_paths.results_base_name, simulation_paths.outputs_base_name, user_inputs
	)

	end_t = time.perf_counter()
	if rank == 0:
		print(f"\n--> Total integration time: {end_t - begin_t:.3f} seconds")
		if success:
			print("Simulation finished successfully!")
			print(f"--> Open {simulation_paths.results_base_name}.xdmf in paraview.")
			step_durations = " ".join(str(step.duration) for step in user_inputs.steps)
			print("--> To plot the QOIs, run:")
			print(
				f"    python3 post_processing.py {output_dir} "
				f"--stem-name {user_inputs.stem_name} --step-durations {step_durations}"
			)
		else:
			print("Simulation FAILED: the time integrator did not converge for at least one step.")
			print("--> Check the printed dt/n_iter table above for the step and dt where it stalled.")
			print(f"--> Whatever was written so far is in {simulation_paths.results_base_name}.xdmf (likely partial).")
	comm.barrier()
	return success


# --------------------------------------------------------- #
# Mesh & Problem Setup                                      #
# --------------------------------------------------------- #


def initialise_problem(
	mesh: dolfin.Mesh,
	boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initializes the mechanical problem, function spaces, and time steps."""
	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(boundaries=boundaries_mf)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.disp_name, family=user_inputs.element_type, degree=user_inputs.displacement_degree
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = Kinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)
	problem.set_quadrature_degree(quadrature_degree=user_inputs.quadrature_degree)

	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	return problem


def setup_fiber_field(mesh: dolfin.Mesh, user_inputs: UserInputs) -> tuple[Any, Any]:
	r"""Builds the reference (:math:`\mathbf{f}_0`) and initial fiber orientation fields.

	Identical to the same-named function in ``hill_cylinder_remodelling``:
	see that module for the full description of the supported orientation
	scenarios.

	Args:
		mesh: The computational mesh on which spatially-varying scenarios
			(``random``, ``random_dispersed``, ``dispersed``) are evaluated.
		user_inputs: Configuration holding the ``orientation`` scenario name and
			its associated parameters.

	Returns:
		A tuple ``(f0_target, f0_initial)`` where ``f0_target`` is the
		(possibly remodeling) reference fiber field and ``f0_initial`` is its
		immutable starting state.

	Raises:
		ValueError: If ``user_inputs.orientation`` is not a recognized scenario.
	"""
	if user_inputs.orientation == "spherical":
		f0_expr = fiber_orientation.from_spherical_angles(
			polar_angle=user_inputs.orientation_spherical_polar_angle,
			azimuth_angle=user_inputs.orientation_spherical_azimuth_angle,
		)
	elif user_inputs.orientation == "direction":
		f0_expr = fiber_orientation.from_direction_angles(
			alpha=user_inputs.orientation_direction_alpha,
			beta=user_inputs.orientation_direction_beta,
			gamma=user_inputs.orientation_direction_gamma,
		)
	elif user_inputs.orientation == "random":
		f0_expr = fiber_orientation.from_random_field(mesh, seed=user_inputs.orientation_random_seed)
	elif user_inputs.orientation == "random_dispersed":
		base_f0 = fiber_orientation.from_vector(user_inputs.orientation_random_dispersed_base_vector)
		f0_expr = fiber_orientation.from_dispersed_direction(
			mean_direction=base_f0,
			mesh=mesh,
			max_angle=user_inputs.orientation_random_dispersed_max_angle,
			seed=user_inputs.orientation_random_dispersed_seed,
		)
	elif user_inputs.orientation == "dispersed":
		base_f0 = fiber_orientation.from_spherical_angles(
			polar_angle=user_inputs.orientation_dispersed_base_polar_angle,
			azimuth_angle=user_inputs.orientation_dispersed_base_azimuth_angle,
		)
		f0_expr = fiber_orientation.from_dispersed_direction(
			mean_direction=base_f0,
			mesh=mesh,
			max_angle=user_inputs.orientation_dispersed_max_angle,
			seed=user_inputs.orientation_dispersed_seed,
		)
	elif user_inputs.orientation == "vector":
		f0_expr = fiber_orientation.from_vector(user_inputs.orientation_vector)
	else:
		raise ValueError(f"Unknown orientation method: {user_inputs.orientation}")

	if user_inputs.enable_remodeling:
		# Project into DG0 state variable so it can be updated. ``project_and_normalize`` (as in
		# ``hill_cylinder_remodelling``): a plain ``dolfin.project`` loses |f0| = 1 where f0 varies within a cell
		# (e.g. a CG1-built field projected on DG0).
		v_fibers = dolfin.VectorFunctionSpace(mesh, user_inputs.fiber_family, user_inputs.fiber_degree)
		f0_target = fiber_orientation.project_and_normalize(
			f0_expr, v_fibers, solver_type="cg", preconditioner_type="jacobi"
		)
		f0_target.rename(user_inputs.fiber_name, user_inputs.fiber_name)

		f0_initial = dolfin.Function(v_fibers)
		f0_initial.assign(f0_target)
		f0_initial.rename(user_inputs.fiber_initial_name, user_inputs.fiber_initial_name)
	else:
		f0_target = f0_expr
		f0_initial = f0_expr

	return f0_target, f0_initial


def setup_materials(
	problem: dolfin_mech.problems.Problem, mesh: dolfin.Mesh, f0_target: Any, user_inputs: UserInputs
) -> tuple[Any, Any]:
	"""Configures the passive hydrogel and active fiber composite material.

	Identical to the same-named function in ``hill_cylinder_remodelling``.

	Args:
		problem: The mechanical problem, used for its kinematics and time steps.
		mesh: The computational mesh, used to define the DG0 cell-fraction field.
		f0_target: The reference fiber orientation field, as returned by
			:func:`setup_fiber_field`.
		user_inputs: Configuration holding material and cell-distribution parameters.

	Returns:
		A tuple ``(material, active_mat)`` where ``material`` is the composite
		(active + passive) constitutive law and ``active_mat`` is the active
		fiber component alone (needed downstream for QOI/FOI bookkeeping).
	"""
	mu = parameters_conversions.lame_mu_from_young_poisson(user_inputs.young, user_inputs.poisson)

	passive_params = NeoHookeParams.from_shear_modulus(mu=mu)
	vol_params = VolumetricPenaltyParameters.from_young_poisson(young=user_inputs.young, poisson=user_inputs.poisson)

	passive_mat = NeoHookeMaterial(problem.kinematics, passive_params, name="matrix") + QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=vol_params, name="hydrogel_volumetric"
	)

	phi_c_expr = dolfin.Expression(
		"max_val * 0.25 * (1.0 + tanh((x[2] - layer) / eps)) * (1.0 + tanh((height - x[2] - layer) / eps))",
		max_val=user_inputs.cell_max_fraction,
		height=user_inputs.cylinder_height,
		layer=user_inputs.cell_boundary_layer_ratio * user_inputs.cylinder_height,
		eps=user_inputs.cell_transition_eps,
		degree=user_inputs.cell_fraction_expr_degree,
	)
	v_phi = dolfin.FunctionSpace(mesh, user_inputs.cell_fraction_family, user_inputs.cell_fraction_degree)
	phi_c = dolfin.project(phi_c_expr, v_phi)
	phi_c.rename(user_inputs.cell_fraction_name, user_inputs.cell_fraction_name)

	active_params = ActiveParams(
		phi_c=phi_c,
		f0=f0_target,
		f_max=user_inputs.active_f_max,
		activation_configs=user_inputs.activation_configs,
		simulation_steps=problem.steps,
		use_force_length=True,
		lmbda_opt=user_inputs.active_lmbda_opt,
		W=user_inputs.active_width,
	)
	active_mat = ActiveMaterial(problem.kinematics, active_params, name="fibers")
	material = active_mat + passive_mat

	return material, active_mat


def _tau_ramp_for_step(user_inputs: UserInputs, step_idx: int) -> tuple[float, float]:
	"""Looks up the ``(tau_ini, tau_fin)`` bending-field ramp for a given step.

	``user_inputs.bending_configs`` reuses
	:class:`~fenicsoft.materials.cell.active.aniso.law.ActivePowerConfig` as a
	generic per-``k_step`` ``(val | val_ini/val_fin)`` ramp spec -- the same
	pattern already used for ``user_inputs.activation_configs`` (the active
	power schedule), just applied to a different quantity. A ``.val`` entry
	(built via :meth:`ActivePowerConfig.constant`) means "held fixed for this
	step", returned as ``tau_ini == tau_fin == val``; a ``.val_ini``/
	``.val_fin`` entry (built via :meth:`ActivePowerConfig.ramp`) is returned
	as-is.

	Args:
		user_inputs: Configuration holding ``bending_configs``.
		step_idx: The step index (``k_step``) to look up.

	Returns:
		tuple[float, float]: The ``(tau_ini, tau_fin)`` pair for that step.

	Raises:
		ValueError: If no entry in ``user_inputs.bending_configs`` matches
			``step_idx``.
	"""
	for config in user_inputs.bending_configs:
		if config.k_step != step_idx:
			continue
		if config.val is not None:
			return float(config.val), float(config.val)
		return float(config.val_ini), float(config.val_fin)
	raise ValueError(f"No bending_configs entry for k_step={step_idx}. Aborting.")


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	material: Any,
	boundaries_mf: dolfin.MeshFunction,
	bending_config: FourPointBendingConfig,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Applies hyperelasticity operators and the imposed four-point-bending BCs for all steps.

	The rigid finite-rotation end-face kinematics
	:math:`\mathbf{u}(y) = (0,\ w(z_0) + y(\cos\theta(z_0)-1),\ -y\sin\theta(z_0))`
	(see :func:`~analytics.beam_bending.rigid_cross_section_point_displacement`)
	are split by component. :math:`u_x=0` does not depend on the in-face
	coordinates -- a rotation about the out-of-plane axis never moves a
	point out of plane -- so it is imposed as an ordinary whole-face
	topological ``dolfin_mech.core.constraint.Constraint`` on the entire
	``BOTTOM``/``TOP`` markers. :math:`u_y` and :math:`u_z` both genuinely
	vary with :math:`y`, which a plain ``Constraint`` cannot represent (see
	the module docstring); they are instead each imposed with one
	:class:`~fenicsoft.constraints.ExpressionFaceConstraint` per face, built
	from a ``dolfin.Expression`` evaluated continuously over the *entire*
	marker -- no vertex enumeration, sampling, or per-point search is
	needed at all, since the field is genuinely continuous rather than a
	discretized stand-in for one.

	Note:
	    An earlier version of this function could not impose a
	    position-dependent value at all through ``dolfin_mech``'s public
	    ``Constraint``/``TimeVaryingConstant`` (uniform-value-only) API, and
	    instead approximated the rigid end face by individually pinning a
	    bounded, subsampled set of the face's actual mesh vertices with
	    ``method="pointwise"`` (one ``add_constraint`` call per vertex per
	    component). That worked, but at real cost: MPI-rank-local vertex
	    lists had to be ``allgather``-merged to keep every rank issuing an
	    identical, collective-safe sequence of ``add_constraint`` calls;
	    the vertex count had to be capped and subsampled to keep BC setup
	    from taking hours on a fine mesh; and, before the exact
	    finite-rotation formula replaced an earlier small-angle
	    linearization, densifying that per-vertex pinning made the
	    assembled system ill-conditioned ("linear solver failed") once
	    accumulated rotation grew large. :class:`ExpressionFaceConstraint`
	    (see :mod:`fenicsoft.constraints.expression_face_constraint` for the
	    full mechanism) sidesteps all of this: it builds a single
	    ``dolfin.DirichletBC`` from a compiled ``dolfin.Expression``,
	    exactly like ``dolfin_mech``'s own topological ``Constraint`` does
	    for a uniform value, so the field is exact and gap-free at *every*
	    face degree of freedom, at the same per-step assembly cost as any
	    other whole-marker Dirichlet condition -- not per-vertex.

	Per ``dolfin_mech.core.constraint.Constraint``, a plain ``val`` is held
	fixed for the whole step, while a ``(val_ini, val_fin)`` pair is
	linearly interpolated over that step's normalized time; the
	:class:`~fenicsoft.constraints.ExpressionFaceConstraint` instances used
	for :math:`u_y`/:math:`u_z` mirror this with their own
	``(tau_ini, tau_fin)``, looked up per step from
	``user_inputs.bending_configs`` via :func:`_tau_ramp_for_step` --
	reusing :class:`~fenicsoft.materials.cell.active.aniso.law.ActivePowerConfig`
	as a generic per-step ramp spec, exactly the pattern already used for
	``user_inputs.activation_configs`` (the active power schedule), so the
	bending ramp schedule is a configuration value rather than logic
	hardcoded into this function. By default this reproduces the same
	three-step protocol as the active power schedule (see the module
	docstring's Loading / Activation Protocol table): step 0 ("flexion
	onset") ramps the bending field in from the undeformed state
	(``tau_ini=0``/``tau_fin=1``); steps 1 ("contraction") and 2
	("sustainment") hold it at its already-reached target
	(``tau_ini=tau_fin=1``). :math:`u_x` is always held at zero
	(``val_ini=0``/``val_fin=0``, every step), independently of
	``bending_configs``, since a rotation about the out-of-plane axis never
	moves a point out of plane in the first place -- there is nothing to
	ramp. The whole ``WALL`` is left unconstrained (traction-free).

	Args:
		problem: The mechanical problem to which operators/constraints are added.
		material: The composite constitutive law.
		boundaries_mf: Facet markers identifying ``BOTTOM``/``TOP``/``WALL``.
		bending_config: The analytical four-point bending configuration.
		user_inputs: Configuration holding the displacement subsol handle.

	Returns:
		dolfin_mech.problems.Problem: The problem with operators and constraints registered.
	"""
	end_faces = (
		("bottom", 0.0, CylinderMarker.BOTTOM.value),
		("top", bending_config.length, CylinderMarker.TOP.value),
	)

	# The analytical target only depends on the axial station z0 (fixed per
	# face), not on any individual point -- computed once per face, reused
	# across all three steps.
	face_targets: dict[str, dict[str, float]] = {}
	for label, axial_position, _marker_id in end_faces:
		face_targets[label] = {
			"w0": float(deflection(axial_position, bending_config)),
			"theta0": float(rotation(axial_position, bending_config)),
		}

	degree = user_inputs.displacement_degree

	for step_idx in range(len(problem.steps)):
		op_hyper_el = HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=material,
			measure=problem.dV,
			k_step=step_idx,
		)

		problem.add_operator(op_hyper_el, k_step=step_idx)

		# tau ramps per user_inputs.bending_configs (step 0: in from zero;
		# steps 1-2: held at the already-reached target, by default -- see
		# _tau_ramp_for_step). u_x is always held at zero: a rotation about
		# the out-of-plane axis never moves a point out of plane, in any step.
		tau_ini, tau_fin = _tau_ramp_for_step(user_inputs, step_idx)

		for label, _axial_position, marker_id in end_faces:
			w0 = face_targets[label]["w0"]
			theta0 = face_targets[label]["theta0"]

			# u_x=0 is spatially uniform across the whole face and constant
			# across every step: an ordinary whole-face topological Constraint.
			problem.add_constraint(
				V=problem.displacement_subsol.fs.sub(0),
				sub_domains=boundaries_mf,
				sub_domain_id=marker_id,
				val=0.0,
				k_step=step_idx,
			)

			# u_y = w0 + y*(cos(theta0) - 1) and u_z = -y*sin(theta0) both
			# genuinely vary with the in-face coordinate y=x[1]; each is
			# imposed continuously over the whole face via a compiled
			# Expression instead of a uniform Constant. Appended directly to
			# problem.steps[step_idx].constraints, mirroring exactly what
			# Problem.add_constraint does internally for an ordinary
			# Constraint (see dolfin_mech.problems.problem.Problem.add_constraint).
			u_y_constraint = ExpressionFaceConstraint(
				function_space=problem.displacement_subsol.fs.sub(1),
				cppcode="dtau*(w0 + x[1]*(cos(theta0) - 1.0))",
				spatial_kwargs={"w0": w0, "theta0": theta0},
				sub_domains=boundaries_mf,
				sub_domain_id=marker_id,
				tau_ini=tau_ini,
				tau_fin=tau_fin,
				degree=degree,
			)
			u_z_constraint = ExpressionFaceConstraint(
				function_space=problem.displacement_subsol.fs.sub(2),
				cppcode="-dtau*x[1]*sin(theta0)",
				spatial_kwargs={"theta0": theta0},
				sub_domains=boundaries_mf,
				sub_domain_id=marker_id,
				tau_ini=tau_ini,
				tau_fin=tau_fin,
				degree=degree,
			)
			problem.steps[step_idx].constraints += [u_y_constraint, u_z_constraint]

	return problem


def set_qois_fois(
	problem: dolfin_mech.problems.Problem,
	active_mat: Any,
	material: Any,
	f0_target: Any,
	f0_initial: Any,
	bending_config: FourPointBendingConfig,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Defines Fields of Interest (FOIs) and Quantities of Interest (QOIs).

	In addition to the stress/strain/fiber/cell-fraction FOIs already used
	in ``hill_cylinder_remodelling``, this adds the scalar
	``fiber_reorientation_angle`` map (see
	:func:`fenicsoft.materials.orientation_factory_methods.fiber_reorientation_angle`)
	and probes it at the mid-span traction side, compression side, neutral
	axis, and inside a shear-dominated end span, to directly compare
	reorientation across the different loading modes of the bent cylinder.
	"""
	height = user_inputs.cylinder_height
	radius = user_inputs.cylinder_radius
	shear_zone_z = bending_config.load_span / 2.0
	# See UserInputs.qoi_probe_radius_ratio for why the probe sits inside,
	# not on, the nominal radius.
	probe_radius = user_inputs.qoi_probe_radius_ratio * radius

	def get_p_active(_: Any) -> float:
		return active_mat.current_activation

	problem.add_qoi(
		name="active_power",
		expr=get_p_active,
		point=[0.0, 0.0, height / 2.0],
		update_type="direct",
	)

	if user_inputs.enable_remodeling:
		initial_dt = problem.steps[0].dt_ini

		if user_inputs.driven_by == "strain":
			remodeler = fiber_orientation.RemodelTriggerStrain(
				f0_target=f0_target,
				kinematics=problem.kinematics,
				tau=user_inputs.remodel_tau,
				active_material=active_mat,
				remodel_threshold=user_inputs.remodel_threshold,
				initial_dt=initial_dt,
			)
		elif user_inputs.driven_by == "stress":
			passive_mat = next((m for m in material.components if "matrix" in m.name), None)
			f_tensor = problem.kinematics.F
			j_det = problem.kinematics.J
			sigma = passive_mat.cauchy  # type: ignore
			pk2_stress = j_det * dolfin.inv(f_tensor) * sigma * dolfin.inv(f_tensor).T

			remodeler = fiber_orientation.RemodelTriggerStress(
				f0_target=f0_target,
				driving_tensor=pk2_stress,
				tau=user_inputs.remodel_tau,
				active_material=active_mat,
				remodel_threshold=user_inputs.remodel_threshold,
				initial_dt=initial_dt,
			)
		else:
			raise ValueError(f"Unknown driven_by method: {user_inputs.driven_by!r}. Expected 'strain' or 'stress'.")

		problem.add_qoi(
			name="remodel_trigger",
			expr=remodeler,  # type: ignore
			point=[0.0, 0.0, 0.0],
			update_type="direct",
		)

	# --- FOI Configuration ---
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.add_foi(name="cauchy_stress_total", expr=material.cauchy, fs=problem.mfoi_fs, update_type="project")
	problem.add_foi(name="green_lagrange_strain", expr=problem.kinematics.E, fs=problem.mfoi_fs, update_type="project")

	problem.add_foi(name="initial_fibers", expr=f0_initial, fs=problem.vfoi_fs, update_type="project")
	problem.add_foi(name="reference_fibers", expr=f0_target, fs=problem.vfoi_fs, update_type="project")

	if active_mat:
		f_current = problem.kinematics.F * active_mat._parameters.f0
		f_current_norm = f_current / dolfin.sqrt(dolfin.inner(f_current, f_current))

		problem.add_foi(name="current_fibers", expr=f_current_norm, fs=problem.vfoi_fs, update_type="project")
		problem.add_foi(
			name="cell_fraction", expr=active_mat._parameters.phi_c, fs=problem.sfoi_fs, update_type="project"
		)

		reorientation_angle = fiber_orientation.fiber_reorientation_angle(
			f_current=f_current_norm,
			f_reference=f0_initial,
			in_degrees=True,
		)
		problem.add_foi(
			name=user_inputs.reorientation_name, expr=reorientation_angle, fs=problem.sfoi_fs, update_type="project"
		)

		def _make_reorientation_probe(probe_point: list[float]) -> Any:
			"""Builds a direct-QOI callable probing the reorientation angle at a fixed point.

			``reorientation_angle`` is a compound UFL expression (built from
			``problem.kinematics.F``), not a plain ``dolfin.Function``, so it
			is re-projected onto the scalar FOI space on every call before
			being point-evaluated -- the same pattern already used for
			``remodel_trigger`` above. ``probe_point`` is captured as a
			default-less closure argument to avoid the late-binding pitfall
			of looping over mutable point lists.
			"""

			def _probe(_: Any) -> float:
				projected = dolfin.project(reorientation_angle, problem.sfoi_fs)
				return float(projected(probe_point))  # type: ignore[operator]

			return _probe

		# Mid-span probes: traction side (+R), compression side (-R), neutral axis (0),
		# plus one probe inside the shear-dominated outer span for comparison.
		reorientation_probe_points = {
			"reorientation_extrados": [0.0, probe_radius, height / 2.0],
			"reorientation_intrados": [0.0, -probe_radius, height / 2.0],
			"reorientation_neutral_axis": [0.0, 0.0, height / 2.0],
			"reorientation_shear_zone": [0.0, probe_radius, shear_zone_z],
		}
		for probe_name, probe_point in reorientation_probe_points.items():
			problem.add_qoi(
				name=probe_name,
				expr=_make_reorientation_probe(probe_point),
				point=probe_point,
				update_type="direct",
			)

	return problem


def solve_problem(
	problem: dolfin_mech.problems.Problem, results_base_name: Path, outputs_base_name: Path, user_inputs: UserInputs
) -> bool:
	"""Executes the temporal integration of the mechanical system."""
	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={"sol_tol": user_inputs.sol_tol, "n_iter_max": user_inputs.n_iter_max},
		write_iter=False,
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=user_inputs.time_integrator_param,
		print_out=str(outputs_base_name),  # type: ignore
		print_sta=str(outputs_base_name),  # type: ignore
		write_qois=str(results_base_name) + "-qois",  # type: ignore
		write_sol=str(results_base_name),  # type: ignore
	)

	success = integrator.integrate()
	integrator.close()

	return success


# ----------------------------------- #
# Main Script                         #
# ----------------------------------- #
if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Test Anisotropic Active Stress under Four-Point Bending.")
	parser.add_argument("--regenerate-mesh", action="store_true", help="Force mesh regeneration.")
	parser.add_argument(
		"--orientation",
		type=str,
		choices=["spherical", "direction", "random", "random_dispersed", "dispersed", "vector"],
		default="random_dispersed",
		help="Choose the fiber orientation generation method to test.",
	)
	parser.add_argument(
		"--enable-remodeling",
		action="store_true",
		help="Enable dynamic remodeling of fibers toward principal stretch or stress.",
	)
	parser.add_argument(
		"--driven-by",
		type=str,
		choices=["strain", "stress"],
		default="strain",
		help="Select whether remodeling is driven by 'strain' (kinematics) or 'stress' (PK2 tensor).",
	)

	parser.add_argument("--radius", type=float, default=0.5, help="Radius of the cylinder / beam cross-section.")
	parser.add_argument("--height", type=float, default=5.0, help="Height of the cylinder / beam length.")

	parser.add_argument(
		"--bending-target-rotation-deg",
		type=float,
		default=10.0,
		help="Target end-face rotation magnitude |theta(0)|, in degrees. The equivalent "
		"point load P is solved for so the amplitude stays physically sensible.",
	)
	parser.add_argument(
		"--bending-load-span-ratio",
		type=float,
		default=0.3,
		help="Ratio a/L locating the four-point-bending load points, in (0, 0.5).",
	)

	args = parser.parse_args()

	# Create frozen UserInputs dynamically overriding with CLI args
	cli_inputs = UserInputs(
		orientation=args.orientation,
		enable_remodeling=args.enable_remodeling,
		driven_by=args.driven_by,
		cylinder_radius=args.radius,
		cylinder_height=args.height,
		bending_target_end_rotation_deg=args.bending_target_rotation_deg,
		bending_load_span_ratio=args.bending_load_span_ratio,
		regenerate_mesh=args.regenerate_mesh,
	)

	# FE Solving
	sim_success = main(user_inputs=cli_inputs)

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
