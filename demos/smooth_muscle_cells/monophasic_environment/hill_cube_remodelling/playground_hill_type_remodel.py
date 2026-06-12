# ----------------------------------- #
# Author:         Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Fund:         ANR ROSALY         #
# Date:         12-06-2026         #
# ----------------------------------- #

r"""Exhaustive FEniCS Playground for Hill-type Anisotropic Active Stress and Remodeling.

This module provides a comprehensive numerical laboratory to test and simulate
Hill-type anisotropic active stress models combined with dynamic fiber remodeling.
The simulation is executed on a standard FEniCS unit cube mesh, allowing researchers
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

Boundary Conditions
-------------------
The model simulates a 1x1x1 cube that is bi-axially clamped on opposing faces along the X-axis:

* **Left Face** (:math:`X = 0.0`): :math:`\mathbf{u} = \mathbf{0}`
* **Right Face** (:math:`X = 1.0`): :math:`\mathbf{u} = \mathbf{0}`

Command-Line Parameters
-----------------------
The script accepts several command-line arguments to dictate the initial fiber field and remodeling laws.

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
     - Determines the driving tensor for remodeling (``strain`` aligns with right Cauchy-Green tensor :math:`\mathbf{C}`, ``stress`` aligns with PK2 stress).

Analytics & Outputs
-------------------
The simulation records both global pointwise Quantities of Interest (QoIs) and spatially distributed Functions of Interest (FOIs):

**Quantities of Interest (QoIs):**

* ``active_power``: Evaluates the current cellular activation (:math:`p_{act}`) at the cube's centroid ``[0.5, 0.5, 0.5]``.
* ``disp_y_top_face``: Evaluates transverse displacement (:math:`u_y`) on the top boundary at ``[0.5, 1.0, 0.5]``.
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

    MPI parallel run with random orientations:

    .. code-block:: bash

        mpirun -n 6 python3 playground_hill_type_remodel.py --orientation random

    Enable strain-driven adaptation with dispersed starting fibers:

    .. code-block:: bash

        python3 playground_hill_type_remodel.py --orientation random_dispersed --enable-remodeling --driven-by strain

    Enable stress-driven adaptation:

    .. code-block:: bash

        python3 playground_hill_type_remodel.py --orientation spherical --enable-remodeling --driven-by stress
"""  # noqa: E501

import argparse
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

from fenicsoft import io
from fenicsoft.materials import fiber_orientation
from fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig
from fenicsoft.materials.cell.active.aniso.law import Constitutive as ActiveMaterial
from fenicsoft.materials.cell.active.aniso.law import Parameters as ActiveParams
from fenicsoft.materials.iso.neo_hooke import Constitutive as NeoHookeMaterial
from fenicsoft.materials.iso.neo_hooke import Parameters as NeoHookeParams
from fenicsoft.materials.volumetric import QuadraticVolumetricPenalty, VolumetricPenaltyParameters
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

	project_prefix: Path = Path("./active_cube_results")
	mesh_resolution: int = 20

	young: float = 10.0
	poisson: float = 0.3

	active_f_max: float = 40.0
	active_lmbda_opt: float = 1.05
	active_width: float = 0.3

	quadrature_degree: int = 2
	displacement_degree: int = 1
	foi_degree: int = 0

	sol_tol: list[float] = field(default_factory=lambda: [1e-6, 1e-6])
	n_iter_max: int = 15

	steps: Sequence[io.Step] = field(
		default_factory=lambda: [
			io.Step(duration=2.0, init_dt=0.1, min_dt=0.01),  # step 0: contraction
			io.Step(duration=5.0, init_dt=0.2, min_dt=0.01),  # step 1: hold (remodeling)
			io.Step(duration=2.0, init_dt=0.1, min_dt=0.01),  # step 2: relaxation
			io.Step(duration=2.0, init_dt=0.1, min_dt=0.01),  # step 3: contraction
			io.Step(duration=5.0, init_dt=0.2, min_dt=0.01),  # step 4: hold (remodeling)
			io.Step(duration=2.0, init_dt=0.1, min_dt=0.01),  # step 5: relaxation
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


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Orchestrates the active tissue simulation and post-processing.

	This function coordinates the full simulation lifecycle: environment setup,
	problem assembly, active material initialization, remodeling triggers,
	and solving.
	"""
	suffix = f"_remodel_{user_inputs.driven_by}" if user_inputs.enable_remodeling else ""
	output_dir = Path(f"{user_inputs.project_prefix}_{user_inputs.orientation}{suffix}")

	if rank == 0:
		output_dir.mkdir(parents=True, exist_ok=True)
		remodel_status = "enabled" if user_inputs.enable_remodeling else "disabled"
		drive_info = f" (driven by: {user_inputs.driven_by})" if user_inputs.enable_remodeling else ""
		print("Initializing simulation...")
		print(f"  -> orientation : {user_inputs.orientation}")
		print(f"  -> remodeling  : {remodel_status}{drive_info}")
		print(f"  -> output dir  : {output_dir}")

	begin_t = time.perf_counter()

	mesh = dolfin.UnitCubeMesh(user_inputs.mesh_resolution, user_inputs.mesh_resolution, user_inputs.mesh_resolution)

	left_boundary = dolfin.CompiledSubDomain("near(x[0], 0.0)")
	right_boundary = dolfin.CompiledSubDomain("near(x[0], 1.0)")
	boundaries_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
	left_boundary.mark(boundaries_mf, 1)
	right_boundary.mark(boundaries_mf, 2)

	problem = initialise_problem(mesh, boundaries_mf, user_inputs)

	material, active_mat, f0_target, f0_initial = setup_materials(problem, mesh, user_inputs)

	problem = set_weak_form_and_bcs(problem, material, boundaries_mf)

	problem = set_qois_fois(problem, active_mat, material, f0_target, f0_initial, user_inputs)

	success = solve_problem(problem, output_dir, user_inputs)

	end_t = time.perf_counter()
	if rank == 0:
		print("\nSimulation finished!")
		print(f"--> Total integration time: {end_t - begin_t:.3f} seconds")
		print(f"--> Open {output_dir}/cube.xdmf in paraview.")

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
		name="displacement", family="CG", degree=user_inputs.displacement_degree
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = Kinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)
	problem.set_quadrature_degree(quadrature_degree=user_inputs.quadrature_degree)

	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	return problem


def setup_materials(
	problem: dolfin_mech.problems.Problem, mesh: dolfin.Mesh, user_inputs: UserInputs
) -> tuple[Any, Any, Any, Any]:
	"""Configures the passive hydrogel and active fiber composite material."""
	mu = user_inputs.young / (2.0 * (1.0 + user_inputs.poisson))

	passive_params = NeoHookeParams.from_shear_modulus(mu=mu)
	vol_params = VolumetricPenaltyParameters.from_young_poisson(young=user_inputs.young, poisson=user_inputs.poisson)

	passive_mat = NeoHookeMaterial(problem.kinematics, passive_params, name="matrix") + QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=vol_params, name="hydrogel_volumetric"
	)

	# Generate base UFL expression
	if user_inputs.orientation == "spherical":
		f0_expr = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0)
	elif user_inputs.orientation == "direction":
		f0_expr = fiber_orientation.from_direction_angles(alpha=45.0, beta=45.0, gamma=90.0)
	elif user_inputs.orientation == "random":
		f0_expr = fiber_orientation.from_random_field(mesh, seed=42)
	elif user_inputs.orientation == "random_dispersed":
		base_f0 = fiber_orientation.from_vector((1.0, 0.0, 0.0))
		f0_expr = fiber_orientation.from_dispersed_direction(mean_direction=base_f0, mesh=mesh, max_angle=85.0, seed=42)
	elif user_inputs.orientation == "dispersed":
		base_f0 = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0)
		f0_expr = fiber_orientation.from_dispersed_direction(mean_direction=base_f0, mesh=mesh, max_angle=30.0, seed=42)
	elif user_inputs.orientation == "vector":
		f0_expr = fiber_orientation.from_vector((1.0, 1.0, 0.0))
	else:
		raise ValueError(f"Unknown orientation method: {user_inputs.orientation}")

	if user_inputs.enable_remodeling:
		# Project into DG0 state variable so it can be updated
		v_fibers = dolfin.VectorFunctionSpace(mesh, "DG", 0)
		f0_target = dolfin.project(f0_expr, v_fibers, solver_type="cg", preconditioner_type="jacobi")
		f0_target.rename("reference_fiber", "reference_fiber")

		f0_initial = dolfin.Function(v_fibers)
		f0_initial.assign(f0_target)
		f0_initial.rename("initial_fiber", "initial_fiber")
	else:
		f0_target = f0_expr
		f0_initial = f0_expr

	# Smooth, continuous bump of cells
	phi_c_expr = dolfin.Expression("max_val * sin(pi * x[0])", max_val=0.2, pi=math.pi, degree=2)
	v_phi = dolfin.FunctionSpace(mesh, "DG", 0)
	phi_c = dolfin.project(phi_c_expr, v_phi)
	phi_c.rename("cell_fraction", "cell_fraction")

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

	return material, active_mat, f0_target, f0_initial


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
			sub_domain_id=1,
			val=[0.0, 0.0, 0.0],
			k_step=step_idx,
		)

		# Right Boundary (Clamped)
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=2,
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
		point=[0.5, 0.5, 0.5],
		update_type="direct",
	)

	problem.add_qoi(
		name="disp_y_top_face",
		expr=problem.displacement_subsol.subfunc[1],
		point=[0.5, 1.0, 0.5],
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


def solve_problem(problem: dolfin_mech.problems.Problem, output_dir: Path, user_inputs: UserInputs) -> bool:
	"""Executes the temporal integration of the mechanical system."""
	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={"sol_tol": user_inputs.sol_tol, "n_iter_max": user_inputs.n_iter_max},
		write_iter=False,
	)

	base_path_str = str(output_dir / "cube")

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=user_inputs.time_integrator_param,
		print_out=base_path_str,  # type: ignore
		print_sta=base_path_str,  # type: ignore
		write_qois=base_path_str + "-qois",  # type: ignore
		write_sol=base_path_str,  # type: ignore
	)

	success = integrator.integrate()
	integrator.close()

	return success


# ----------------------------------- #
# Main Script                         #
# ----------------------------------- #
if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Test Anisotropic Active Stress with various fiber orientations.")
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
	args = parser.parse_args()

	# Create frozen UserInputs dynamically overriding with CLI args
	cli_inputs = UserInputs(
		orientation=args.orientation, enable_remodeling=args.enable_remodeling, driven_by=args.driven_by
	)

	# FE Solving
	sim_success = main(user_inputs=cli_inputs)
