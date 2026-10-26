# ----------------------------------- #
# Author:         Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Fund:         ANR ROSALY         #
# Date:         12-06-2026         #
# ----------------------------------- #

r"""Exhaustive FEniCS Playground for Hill-type Anisotropic Active Stress and Remodeling.

This module provides a comprehensive numerical laboratory to test and simulate
Hill-type anisotropic active stress models combined with dynamic fiber remodeling.
The simulation is executed on a cylinder mesh, allowing researchers
to observe complex anisotropic deformations (such as shearing and twisting) as
cellular active tension ramps up and down across multiple contraction and relaxation cycles.

If dynamic remodeling is enabled, the embedded reference fiber orientations
(:math:`\mathbf{f}_0`) will dynamically reorient to align with either the principal
stretch direction (kinematics) or the principal stress direction, simulating
biological tissue adaptation.

Mathematical Formulation
------------------------
The problem is formulated in the finite strain regime. The weak form of the
static equilibrium equation (neglecting body forces and inertia) is defined
in the reference configuration :math:`\Omega_0`:

.. math::

    \int_{\Omega_0} \mathbf{P}(\mathbf{u}) : \delta \mathbf{F} \, dV_0 = 0 \quad \forall \delta \mathbf{u} \in \mathcal{V}_0

Where:

* :math:`\mathbf{P}` is the first Piola-Kirchhoff stress tensor.
* :math:`\delta \mathbf{F} = \nabla_0 \delta \mathbf{u}` is the variation of the deformation gradient.
* :math:`\mathcal{V}_0` is the appropriate test function space satisfying homogeneous Dirichlet boundary conditions.

The stress tensor is derived from a composite material model:

.. math::

    \mathbf{P} = \mathbf{P}_{passive} + \mathbf{P}_{active} + \mathbf{P}_{volumetric}

Where the passive matrix is governed by a Neo-Hookean law, and the active stress
is generated along the varying structural fiber field :math:`\mathbf{f}_0`.

Cellular Distribution
--------------------------------
To prevent localized numerical artifacts at the clamped boundaries (top and bottom faces),
the active cell volume fraction (:math:`\phi_c`) is distributed using a flat-top
smoothed step function. This ensures the cylinder's core is perfectly homogeneous
while providing a smooth mathematical drop-off to zero at the edges.

.. math::

    \phi_c(z) = \frac{\phi_{max}}{4} \left[1 + \tanh\left(\frac{z - L_{layer}}{\epsilon}\right)\right] \left[1 + \tanh\left(\frac{H - z - L_{layer}}{\epsilon}\right)\right]

Where:

* :math:`\phi_{max}` is the peak cell fraction in the core.
* :math:`H` is the total cylinder height.
* :math:`L_{layer}` is the thickness of the passive boundary layer (where cells are absent).
* :math:`\epsilon` controls the sharpness of the transition zone.

Boundary Conditions
-------------------
The model simulates a cylinder that is bi-axially clamped on opposing faces along the Z-axis:

* **Top Face**: :math:`\mathbf{u} = \mathbf{0}`
* **Bottom Face**: :math:`\mathbf{u} = \mathbf{0}`

Command-Line Parameters
-----------------------
The script accepts several command-line arguments to dictate the initial fiber field,
geometry dimensions, and remodeling laws.

.. list-table::
   :widths: 20 10 10 60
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
     - Determines the driving tensor for remodeling (``strain`` aligns with right Cauchy-Green tensor :math:`\mathbf{C}`, ``stress`` aligns with PK2 stress).
   * - ``--radius``
     - ``float``
     - ``0.5``
     - Radius of the generated cylinder mesh.
   * - ``--height``
     - ``float``
     - ``1.0``
     - Height of the generated cylinder mesh.
   * - ``--regenerate-mesh``
     - flag
     - ``True``
     - Forces Gmsh to regenerate the mesh, ignoring any existing cached XDMF files in the outputs directory.

Analytics & Outputs
-------------------
The simulation records both global pointwise Quantities of Interest (QoIs) and spatially distributed Functions of Interest (FOIs):

**Quantities of Interest (QoIs):**

* ``active_power``: Evaluates the current cellular activation (:math:`p_{act}`) at the cylinder's centroid ``[0.0, 0.0, height/2]``.
* ``disp_r_mid_wall``: Evaluates radial displacement (:math:`u_r`) on the lateral wall at mid-height.
* ``remodel_trigger``: Tracks the effective time-step execution at ``[0.0, 0.0, 0.0]``.

**Functions of Interest (FOIs projected to DG0/CG1 spaces):**

* ``cauchy_stress_total``: Total Cauchy stress tensor (:math:`\boldsymbol{\sigma}`).
* ``green_lagrange_strain``: Green-Lagrange strain tensor (:math:`\mathbf{E}`).
* ``initial_fibers`` / ``reference_fibers`` / ``current_fibers``: Tracking of the static start, evolving reference (:math:`\mathbf{f}_0`), and spatial push-forward (:math:`\mathbf{f}`) vectors.
* ``cell_fraction``: The spatially varying active cell density field (:math:`\phi_c`).

Note on Internal Time-Step (:math:`dt`) Management
--------------------------------------------------
When remodeling is enabled, the ODE governing fiber evolution requires explicit
Euler integration. To maintain numerical stability and synchronization with the
adaptive nonlinear mechanical solver, the internal time step (:math:`dt`) is not hardcoded.
Instead, it is dynamically retrieved directly from the material model state during
the evaluation of the QOI triggers:

.. code-block:: python

    nominal_dt = getattr(self.active_mat, "current_dt", self.initial_dt)
    effective_dt = nominal_dt * p_act

This approach ensures that the remodeling functions (such as ``remodel_fibers_strain``)
integrate over the precise time increment dictated by the overarching ``TimeIntegrator``.
Because this nominal time step is locally scaled by the instantaneous cellular activation
(:math:`p_{act}`), it guarantees numerically stable, explicit ODE updates that remain
perfectly synchronized with the global FEniCS nonlinear solver.

Examples:
    Standard run with spherical fibers:

    .. code-block:: bash

        python3 playground_hill_type_remodel.py

    MPI parallel run with random orientations on a thin, tall cylinder:

    .. code-block:: bash

        mpirun -n 6 python3 playground_hill_type_remodel.py --orientation random --radius 0.5 --height 3.0

    Enable strain-driven adaptation with dispersed starting fibers:

    .. code-block:: bash

        python3 playground_hill_type_remodel.py --orientation random_dispersed --enable-remodeling --driven-by strain

    Enable stress-driven adaptation with forced mesh regeneration:

    .. code-block:: bash

        python3 playground_hill_type_remodel.py --orientation spherical --enable-remodeling --driven-by stress --regenerate-mesh
"""  # noqa: E501

import argparse
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

from fenicsoft import integration, io
from fenicsoft.io.mesh import convert_msh_to_xdmf, load_mesh_data
from fenicsoft.materials import fiber_orientation, parameters_conversions
# Archived law: import it from the repository root (archives/ is not installed).
import sys  # noqa: E402
_REPO_ROOT = str(Path(__file__).resolve().parents[5])
if _REPO_ROOT not in sys.path:
	sys.path.insert(0, _REPO_ROOT)
from archives.src.fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig  # noqa: E402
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
	"""Configuration parameters for the Hill-type active stress simulation.

	This class centralizes all geometric, material, and numerical settings.
	It uses a frozen dataclass to ensure parameters remain constant throughout
	the simulation execution.
	"""

	orientation: str = "spherical"
	enable_remodeling: bool = False
	driven_by: str = "strain"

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

	project_prefix: Path = Path("./active_cylinder_results")
	stem_name: str = "active_cylinder"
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

	active_f_max: float = 40.0
	active_lmbda_opt: float = 1.05
	active_width: float = 0.3

	quadrature_degree: int = 2
	displacement_degree: int = 1
	foi_degree: int = 0

	sol_tol: list[float] = field(default_factory=lambda: [1e-6, 1e-6])
	n_iter_max: int = 15

	steps: Sequence[integration.Step] = field(
		default_factory=lambda: [
			integration.Step(duration=2.0, init_dt=0.2, min_dt=0.01),  # step 0: contraction
			integration.Step(duration=5.0, init_dt=0.2, min_dt=0.01),  # step 1: hold (remodeling)
			integration.Step(duration=2.0, init_dt=0.2, min_dt=0.01),  # step 2: relaxation
			integration.Step(duration=2.0, init_dt=0.2, min_dt=0.01),  # step 3: contraction
			integration.Step(duration=5.0, init_dt=0.2, min_dt=0.01),  # step 4: hold (remodeling)
			integration.Step(duration=2.0, init_dt=0.2, min_dt=0.01),  # step 5: relaxation
		]
	)

	activation_configs: Sequence[Any] = field(
		default_factory=lambda: [
			ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=1.0),
			ActivePowerConfig.constant(k_step=1, value=1.0),
			ActivePowerConfig.ramp(k_step=2, ini=1.0, fin=0.0),
			ActivePowerConfig.ramp(k_step=3, ini=0.0, fin=1.0),
			ActivePowerConfig.constant(k_step=4, value=1.0),
			ActivePowerConfig.ramp(k_step=5, ini=1.0, fin=0.0),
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


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Orchestrates the active tissue simulation and post-processing."""
	suffix = f"_remodel_{user_inputs.driven_by}" if user_inputs.enable_remodeling else ""
	output_dir = Path(f"{user_inputs.project_prefix}_{user_inputs.orientation}{suffix}")

	simulation_paths = io.configure_environment(output_dir, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	if rank == 0:
		output_dir.mkdir(parents=True, exist_ok=True)
		remodel_status = "enabled" if user_inputs.enable_remodeling else "disabled"
		drive_info = f" (driven by: {user_inputs.driven_by})" if user_inputs.enable_remodeling else ""
		print("Initializing simulation...")
		print(f"  -> orientation : {user_inputs.orientation}")
		print(f"  -> remodeling  : {remodel_status}{drive_info}")
		print(f"  -> aspect ratio: r={user_inputs.cylinder_radius}, h={user_inputs.cylinder_height}")
		print(f"  -> output dir  : {output_dir}")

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

	problem = set_weak_form_and_bcs(problem, material, boundaries_mf)

	problem = set_qois_fois(problem, active_mat, material, f0_target, f0_initial, user_inputs)

	success = solve_problem(
		problem, simulation_paths.results_base_name, simulation_paths.outputs_base_name, user_inputs
	)

	end_t = time.perf_counter()
	if rank == 0:
		print("\nSimulation finished!")
		print(f"--> Total integration time: {end_t - begin_t:.3f} seconds")
		print(f"--> Open {simulation_paths.results_base_name}.xdmf in paraview.")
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

	The base UFL expression is selected according to ``user_inputs.orientation``
	(``spherical``, ``direction``, ``random``, ``random_dispersed``, ``dispersed``
	or ``vector``), using the corresponding ``orientation_*`` scenario parameters
	from :class:`UserInputs`.

	If ``user_inputs.enable_remodeling`` is ``True``, the expression is projected
	onto a DG0 vector space so that ``f0_target`` can later be updated in place by
	the remodeling law, while ``f0_initial`` is kept as a frozen copy of the
	starting state. Otherwise both returned objects alias the same UFL expression.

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
		# Project into DG0 state variable so it can be updated. Routed through
		# ``project_and_normalize`` rather than a plain ``dolfin.project``: with
		# today's scenario configs (constant angles, or DG0-native random
		# noise via `_scalar_random_field`'s own default) this is a no-op
		# renormalization, but it guards against silent norm loss if a future
		# scenario feeds a spatially-varying angle/mean-direction expression
		# into "spherical"/"direction"/"dispersed" (all explicitly supported
		# by their own docstrings) -- see the discussion on
		# `from_random_planar_field`'s DG0 projection for why that combination
		# is otherwise unsafe.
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
		degree=2,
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


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem, material: Any, boundaries_mf: dolfin.MeshFunction
) -> dolfin_mech.problems.Problem:
	"""Applies hyperelasticity operators and Dirichlet boundary conditions for all steps."""
	for step_idx in range(len(problem.steps)):
		op_hyper_el = HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=material,
			measure=problem.dV,
			k_step=step_idx,
		)

		problem.add_operator(op_hyper_el, k_step=step_idx)

		# Left Boundary (Clamped)
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=CylinderMarker.BOTTOM.value,
			val=[0.0, 0.0, 0.0],
			k_step=step_idx,
		)

		# Right Boundary (Clamped)
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=CylinderMarker.TOP.value,
			val=[0.0, 0.0, 0.0],
			k_step=step_idx,
		)

	return problem


def set_qois_fois(
	problem: dolfin_mech.problems.Problem,
	active_mat: Any,
	material: Any,
	f0_target: Any,
	f0_initial: Any,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Defines Fields of Interest (FOIs) and Quantities of Interest (QOIs)."""

	def get_p_active(_: Any) -> float:
		return active_mat.current_activation

	problem.add_qoi(
		name="active_power",
		expr=get_p_active,
		point=[0.0, 0.0, user_inputs.cylinder_height / 2.0],
		update_type="direct",
	)

	if user_inputs.enable_remodeling:
		initial_dt = problem.steps[0].dt_ini

		if user_inputs.driven_by == "strain":
			remodeler = fiber_orientation.RemodelTriggerStrain(
				f0_target=f0_target,
				kinematics=problem.kinematics,
				tau=1.0,
				active_material=active_mat,
				remodel_threshold=0.3,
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
				tau=1.0,
				active_material=active_mat,
				remodel_threshold=0.3,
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
	parser = argparse.ArgumentParser(description="Test Anisotropic Active Stress with various fiber orientations.")
	parser.add_argument("--regenerate-mesh", action="store_true", help="Force mesh regeneration.")
	parser.add_argument(
		"--orientation",
		type=str,
		choices=["spherical", "direction", "random", "random_dispersed", "dispersed", "vector"],
		default="spherical",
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

	parser.add_argument("--radius", type=float, default=0.5, help="Radius of the cylinder.")
	parser.add_argument("--height", type=float, default=1.0, help="Height of the cylinder.")

	args = parser.parse_args()

	# Create frozen UserInputs dynamically overriding with CLI args
	cli_inputs = UserInputs(
		orientation=args.orientation,
		enable_remodeling=args.enable_remodeling,
		driven_by=args.driven_by,
		cylinder_radius=args.radius,
		cylinder_height=args.height,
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
		comm.Abort(errorcode=1)

	os._exit(0)
