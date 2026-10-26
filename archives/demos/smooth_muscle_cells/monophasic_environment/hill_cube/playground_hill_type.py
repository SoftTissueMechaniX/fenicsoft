r"""Playground to test the Hill-type Anisotropic Active Stress model.

This module simulates the active contraction of a 1x1x1 unit cube to validate
various fiber orientation generation methods and the macroscopic Hill-type
active stress response.

Problem Description
-------------------
The simulation domain is a 3D cube constrained by zero-displacement boundary
conditions on two opposing faces (Left: :math:`x=0` and Right: :math:`x=1`).
As the active tension increases, the cube deforms anisotropically (e.g.,
shearing or twisting), dictated solely by the prescribed fiber orientation.

Constitutive Model
------------------
The material is defined as a passive hyperelastic matrix (Neo-Hookean + Volumetric
penalty) embedded with active muscle cells. The active contribution to the Second
Piola-Kirchhoff stress tensor is based on a Hill-type formulation:

.. math::
    \mathbf{S}_{act} = \frac{\phi_{c,ref}}{J} \, p_{act}(t) \, f_{FL}(\lambda_c) \, (\mathbf{f}_0 \otimes \mathbf{f}_0)

where :math:`\mathbf{f}_0` is the normalized fiber direction field,
:math:`p_{act}(t)` is the activation function, and :math:`f_{FL}` is the
Force-Length relationship evaluated dynamically from the fiber stretch.
Please refer to the documentation of `archives.src.fenicsoft.materials.cell.active.aniso.law`.

Loading Protocol
----------------
The temporal activation factor :math:`p_{act}(t)` is driven in two sequential steps:

1. **Ramp Phase (t = 0.0 to 0.3):** Active tension increases linearly from 0.0 to 0.75.
2. **Sinusoidal Phase (t = 0.3 to 12.3):** Activation oscillates around 0.75 with an
   amplitude of 0.25 (fluctuating between 0.50 and 1.0) to simulate cyclic
   muscle twitching behavior.

Fiber Orientations (CLI Arguments)
----------------------------------
The script accepts a command-line argument ``--orientation`` to test different
factory methods for generating the structural fiber direction :math:`\mathbf{f}_0`:

* ``spherical``: Evaluated from constant polar and azimuthal angles (90°, 45°).
* ``direction``: Evaluated from Cartesian direction angles (45°, 45°, 90°).
* ``random``: A spatially varying uniform random field per element.
* ``dispersed``: A base spherical vector with a 30-degree uniform conical dispersion.
* ``vector``: A direct raw spatial vector input (automatically normalized via UFL).

Examples:
	Execute the simulation via MPI, passing the desired orientation method:

	.. code-block:: bash

		mpirun -n 6 python3 playground_hill_type.py --orientation spherical
		mpirun -n 6 python3 playground_hill_type.py --orientation direction
		mpirun -n 6 python3 playground_hill_type.py --orientation random
		mpirun -n 6 python3 playground_hill_type.py --orientation dispersed
		mpirun -n 6 python3 playground_hill_type.py --orientation vector

"""

import argparse
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

# Import the new functional module
from fenicsoft.materials import fiber_orientation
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
from fenicsoft.operators.hyper_elasticity.pk1 import HyperElasticity

# speed up attempt
# dolfin.parameters["form_compiler"]["optimize"] = True
# dolfin.parameters["form_compiler"]["cpp_optimize"] = True
# dolfin.parameters["form_compiler"]["cpp_optimize_flags"] = "-O3 -ffast-math"


@dataclass(slots=True, frozen=True)
class UserInputs:
	"""Configuration parameters for the Hill-type active stress cube playground.

	Attributes:
		mesh_resolution (Tuple[int, int, int]): Number of cells along each axis of the unit cube mesh.
		quadrature_degree (int): Polynomial degree for the quadrature.

		displacement_family (str): Finite element family (e.g. "CG", "DG") for the displacement subsol.
		displacement_name (str): Name given to the displacement subsol.
		displacement_degree (int): Polynomial degree for the displacement field.
		foi_degree (int): Polynomial degree for the fields of interests (foi).

		step0_deltat (float): Duration of the ramp-up step.
		step0_dt_ini (float): Initial pseudo-time increment of the ramp-up step.
		step0_dt_min (float): Minimum pseudo-time increment of the ramp-up step.
		step1_deltat (float): Duration of the sinusoidal hold step.
		step1_dt_ini (float): Initial pseudo-time increment of the hold step.
		step1_dt_min (float): Minimum pseudo-time increment of the hold step.

		young (float): Young modulus of the passive Neo-Hookean matrix.
		poisson (float): Poisson ratio of the passive Neo-Hookean matrix.

		spherical_polar_angle (float): Polar angle (degrees) used by the "spherical" fiber orientation.
		spherical_azimuth_angle (float): Azimuth angle (degrees) used by the "spherical" fiber orientation.
		direction_alpha (float): Alpha angle (degrees) used by the "direction" fiber orientation.
		direction_beta (float): Beta angle (degrees) used by the "direction" fiber orientation.
		direction_gamma (float): Gamma angle (degrees) used by the "direction" fiber orientation.
		random_seed (int): Seed used by the "random" fiber orientation.
		dispersed_polar_angle (float): Polar angle (degrees) of the base direction for the "dispersed"
			fiber orientation.
		dispersed_azimuth_angle (float): Azimuth angle (degrees) of the base direction for the "dispersed"
			fiber orientation.
		dispersed_max_angle (float): Maximum dispersion angle (degrees) for the "dispersed" fiber orientation.
		dispersed_seed (int): Seed used by the "dispersed" fiber orientation.
		vector_direction (Tuple[float, float, float]): Raw direction vector used by the "vector" fiber
			orientation.

		phi_c (float): Cell volume fraction.
		activation_ramp_fin (float): Target activation level reached at the end of the ramp step.
		activation_freq (float): Frequency (Hz) of the sinusoidal activation during the hold step.
		activation_amplitude (float): Amplitude of the sinusoidal activation during the hold step.
		f_max (float): Maximum active stress magnitude.
		lmbda_opt (float): Optimal fiber stretch for the force-length relationship.
		active_width (float): Force-length relationship width parameter.

		bc_val (Tuple[float, float, float]): Prescribed displacement on the clamped left/right faces.

		active_power_name (str): Name given to the active power QOI.
		active_power_point (Tuple[float, float, float]): Point at which the active power QOI is evaluated.
		disp_y_top_face_name (str): Name given to the top-face Y-displacement QOI.
		disp_y_top_face_point (Tuple[float, float, float]): Point at which the top-face Y-displacement
			QOI is evaluated.

		cauchy_stress_name (str): Name given to the total Cauchy stress FOI.
		green_lagrange_strain_name (str): Name given to the Green-Lagrange strain FOI.
		current_fibers_name (str): Name given to the current fiber direction FOI.

		solver_parameters (Dict[str, Any]): dolfin_mech solver parameters.
		integrator_parameters (Dict[str, Any]): dolfin_mech integrator parameters.
		output_dir_template (str): ``str.format`` template (with an ``{orientation}`` placeholder) used to
			build the output directory name.
		output_stem (str): Base filename stem for the integrator outputs.
	"""

	mesh_resolution: Tuple[int, int, int] = (20, 20, 20)
	quadrature_degree: int = 2

	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	displacement_degree: int = 1
	foi_degree: int = 0

	step0_deltat: float = 0.3
	step0_dt_ini: float = 0.1
	step0_dt_min: float = 0.01
	step1_deltat: float = 12.0
	step1_dt_ini: float = 0.05
	step1_dt_min: float = 0.01

	young: float = 10.0
	poisson: float = 0.3

	spherical_polar_angle: float = 90.0
	spherical_azimuth_angle: float = 45.0
	direction_alpha: float = 45.0
	direction_beta: float = 45.0
	direction_gamma: float = 90.0
	random_seed: int = 42
	dispersed_polar_angle: float = 90.0
	dispersed_azimuth_angle: float = 45.0
	dispersed_max_angle: float = 30.0
	dispersed_seed: int = 42
	vector_direction: Tuple[float, float, float] = (1.0, 1.0, 0.0)

	phi_c: float = 0.2
	activation_ramp_fin: float = 0.75
	activation_freq: float = 1.0
	activation_amplitude: float = 0.25
	f_max: float = 50.0
	lmbda_opt: float = 1.05
	active_width: float = 0.3

	bc_val: Tuple[float, float, float] = (0.0, 0.0, 0.0)

	active_power_name: str = "active_power"
	active_power_point: Tuple[float, float, float] = (0.5, 0.5, 0.5)
	disp_y_top_face_name: str = "disp_y_top_face"
	disp_y_top_face_point: Tuple[float, float, float] = (0.5, 1.0, 0.5)

	cauchy_stress_name: str = "cauchy_stress_total"
	green_lagrange_strain_name: str = "green_lagrange_strain"
	current_fibers_name: str = "current_fibers"

	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6, 1e-6],
			"n_iter_max": 15,
		}
	)

	integrator_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2,
			"decel_coeff": 2,
		}
	)

	output_dir_template: str = "active_cube_results_{orientation}"
	output_stem: str = "cube"


def main():
	"""Main script of a playground to test Hill type active branch."""
	user_inputs = UserInputs()

	# --- 1. Command Line Arguments for Testing ---
	parser = argparse.ArgumentParser(description="Test Anisotropic Active Stress with various fiber orientations.")
	parser.add_argument(
		"--orientation",
		type=str,
		choices=["spherical", "direction", "random", "dispersed", "vector"],
		default="spherical",
		help="Choose the fiber orientation generation method to test.",
	)
	args = parser.parse_args()

	print(f"Initializing simulation with '{args.orientation}' fiber orientation...")

	mesh = dolfin.UnitCubeMesh(*user_inputs.mesh_resolution)

	left_boundary = dolfin.CompiledSubDomain("near(x[0], 0.0)")
	right_boundary = dolfin.CompiledSubDomain("near(x[0], 1.0)")
	boundaries_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
	left_boundary.mark(boundaries_mf, 1)
	right_boundary.mark(boundaries_mf, 2)

	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(boundaries=boundaries_mf)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = Kinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)
	problem.set_quadrature_degree(quadrature_degree=user_inputs.quadrature_degree)

	problem.add_step(Deltat=user_inputs.step0_deltat, dt_ini=user_inputs.step0_dt_ini, dt_min=user_inputs.step0_dt_min)
	problem.add_step(Deltat=user_inputs.step1_deltat, dt_ini=user_inputs.step1_dt_ini, dt_min=user_inputs.step1_dt_min)
	sim_step = problem.steps

	young = user_inputs.young
	nu = user_inputs.poisson
	mu = young / (2.0 * (1.0 + nu))

	passive_params = NeoHookeParams.from_shear_modulus(mu=mu)
	vol_params = VolumetricPenaltyParameters.from_young_poisson(young=young, poisson=nu)

	passive_mat = NeoHookeMaterial(problem.kinematics, passive_params, name="matrix") + QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=vol_params, name="hydrogel_volumetric"
	)

	# ----------------------------------------------------------------- #
	# Active Material (Cells / Fibers) - ORIENTATION TESTING
	# ----------------------------------------------------------------- #
	if args.orientation == "spherical":
		# Orient fibers at 45 degrees in the XY plane.
		f0 = fiber_orientation.from_spherical_angles(
			polar_angle=user_inputs.spherical_polar_angle, azimuth_angle=user_inputs.spherical_azimuth_angle
		)

	elif args.orientation == "direction":
		# Equivalent orientation using Cartesian axis angles
		f0 = fiber_orientation.from_direction_angles(
			alpha=user_inputs.direction_alpha, beta=user_inputs.direction_beta, gamma=user_inputs.direction_gamma
		)

	elif args.orientation == "random":
		# Purely random spatial field
		f0 = fiber_orientation.from_random_field(mesh, seed=user_inputs.random_seed)

	elif args.orientation == "dispersed":
		# Base direction of 45 deg, but with a 30 degree uniform conical dispersion
		base_f0 = fiber_orientation.from_spherical_angles(
			polar_angle=user_inputs.dispersed_polar_angle, azimuth_angle=user_inputs.dispersed_azimuth_angle
		)
		f0 = fiber_orientation.from_dispersed_direction(
			mean_direction=base_f0,
			mesh=mesh,
			max_angle=user_inputs.dispersed_max_angle,
			seed=user_inputs.dispersed_seed,
		)

	elif args.orientation == "vector":
		# Direct raw vector input (e.g., a diagonal fiber in the XY plane)
		# The factory method will automatically normalize this to a unit vector
		f0 = fiber_orientation.from_vector(user_inputs.vector_direction)

	else:
		# This satisfies the linter by proving all branches return or assign f0
		raise ValueError(f"Unknown orientation method: {args.orientation}")

	phi_c = dolfin.Constant(user_inputs.phi_c)  # cell volume fraction

	# Activation ramps from 0 to activation_ramp_fin during step 0
	# Activation then makes a sinus around this value with the configured amplitude
	def variation(t: float) -> float:
		return user_inputs.activation_ramp_fin + user_inputs.activation_amplitude * math.sin(
			2.0 * math.pi * user_inputs.activation_freq * (t - problem.steps[1].t_ini)
		)

	alpha_t = [
		ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=user_inputs.activation_ramp_fin),
		ActivePowerConfig.function(k_step=1, func=variation),
	]

	active_params = ActiveParams(
		phi_c=phi_c,
		f0=f0,
		f_max=user_inputs.f_max,
		activation_configs=alpha_t,
		simulation_steps=sim_step,
		use_force_length=True,
		lmbda_opt=user_inputs.lmbda_opt,
		W=user_inputs.active_width,
	)
	active_mat = ActiveMaterial(problem.kinematics, active_params, name="fibers")

	material = active_mat + passive_mat

	for step in [0, 1]:
		op_hyper_el = HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=material,
			measure=problem.dV,
			k_step=step,
		)

		problem.add_operator(op_hyper_el, k_step=step)

		# Clamp the left face
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=1,
			val=list(user_inputs.bc_val),
			k_step=step,
		)

		# Clamp the right face
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=2,
			val=list(user_inputs.bc_val),
			k_step=step,
		)

	def get_p_active(_: Any) -> float:
		return active_mat.current_activation

	problem.add_qoi(
		name=user_inputs.active_power_name,
		expr=get_p_active,
		point=list(user_inputs.active_power_point),
		update_type="direct",
	)

	problem.add_qoi(
		name=user_inputs.disp_y_top_face_name,
		expr=problem.displacement_subsol.subfunc[1],
		point=list(user_inputs.disp_y_top_face_point),
		update_type="direct",
	)

	set_fois_active_fibers(
		problem,
		material,
		user_inputs,
	)

	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem, parameters=user_inputs.solver_parameters, write_iter=False
	)

	# Dynamic output directory based on chosen test
	output_dir = Path(user_inputs.output_dir_template.format(orientation=args.orientation))
	output_dir.mkdir(exist_ok=True)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=user_inputs.integrator_parameters,
		print_out=str(output_dir / user_inputs.output_stem),  # type: ignore
		print_sta=str(output_dir / user_inputs.output_stem),  # type: ignore
		write_qois=str(output_dir / user_inputs.output_stem) + "-qois",  # type: ignore
		write_sol=str(output_dir / user_inputs.output_stem),  # type: ignore
	)

	print(f"Starting active contraction simulation ({args.orientation})...")
	start_time = time.perf_counter()
	integrator.integrate()
	integrator.close()
	end_time = time.perf_counter()
	elapsed_time = end_time - start_time
	print("Simulation finished!")
	print(f"--> Total integration time: {elapsed_time:.3f} seconds")
	print(f"Simulation finished! Open {output_dir}/cube.xdmf in ParaView.")


def set_fois_active_fibers(
	problem: dolfin_mech.problems.Problem,
	material: Any,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""FOIs for Anisotropic Active Stress analysis."""
	# Initialize the DG function spaces for the FOIs
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	# Total Cauchy Stress (Passive + Active)
	sigma_total = material.cauchy
	problem.add_foi(name=user_inputs.cauchy_stress_name, expr=sigma_total, fs=problem.mfoi_fs, update_type="project")

	# Green-Lagrange Strain
	strain_gl = problem.kinematics.E
	problem.add_foi(
		name=user_inputs.green_lagrange_strain_name, expr=strain_gl, fs=problem.mfoi_fs, update_type="project"
	)

	# Current Fiber Direction (Push-forward of f0)
	active_mat = next((m for m in material.components if "fibers" in m.name), None)

	if active_mat:
		f_tensor = problem.kinematics.F

		# NOTE: Removed .expr here because f0 is now directly a UflExpr
		f_current = f_tensor * active_mat._parameters.f0

		# Normalize to keep it a pure directional unit vector
		f_current_norm = f_current / dolfin.sqrt(dolfin.inner(f_current, f_current))

		problem.add_foi(
			name=user_inputs.current_fibers_name,
			expr=f_current_norm,
			fs=problem.vfoi_fs,
			update_type="project",
		)

	return problem


if __name__ == "__main__":
	main()
