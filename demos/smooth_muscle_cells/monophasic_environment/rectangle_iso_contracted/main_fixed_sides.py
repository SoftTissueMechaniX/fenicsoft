r"""Active Stress Contraction Simulation - Fixed Boundaries.

Code Author: Parsa Namazian, May 2026

This module provides a reference implementation of a finite-strain hyperelastic
simulation for a cell-populated collagen hydrogel. It is designed to model the
mechanical effects of active stress generation within a homogeneous medium that
is mechanically constrained at its lateral boundaries.

Unlike the free-contraction model, this simulation imposes fixed displacements
at two opposing sides, inducing a non-homogeneous stress field and stress
concentrations near the constrained faces.

Problem Description
-------------------
The computational domain consists of a rectangular collagen block of dimensions
:math:`L_x \times L_y \times L_z`. A spatially homogeneous distribution of active
cells is assumed.

The loading protocol consists of a subcritical loading strategy to aid
nonlinear solver convergence, divided into two phases:

1. **Ramp phase (Steps 0-4):** Active stress gradually increases from zero to
   its maximum prescribed value of :math:`5000` Pa across 5 distinct substeps
   (:math:`1000` Pa per step).
2. **Hold phase (Step 5):** Active stress remains constant to observe the
   equilibrium contracted state under the fixed boundary constraints.

Strong Form & Kinematics
------------------------
The deformation kinematics are defined by the mapping from the reference
configuration :math:`\mathbf{X}` to the current configuration :math:`\mathbf{x}`
via the displacement field :math:`\mathbf{u}`:

.. math::
   \mathbf{x} = \mathbf{X} + \mathbf{u}

The deformation gradient tensor is given by:

.. math::
   \mathbf{F} = \mathbf{I} + \nabla_X \mathbf{u}

Neglecting inertial terms (quasi-static assumption) and in the absence of body
forces, the spatial equilibrium equation is:

.. math::
   \nabla_x \cdot \boldsymbol{\sigma} = \mathbf{0}

where :math:`\boldsymbol{\sigma}` is the total Cauchy stress tensor.

Constitutive Model
------------------
The total strain energy density is composed of passive and active contributions:

**1. Passive Hyperelasticity:**

.. math::
   W_{passive} = W_{iso}(\bar{I}_1) + W_{vol}(J)

* **Isochoric:** A Neo-Hookean model governed by the shear modulus :math:`\mu`.
* **Volumetric:** A quadratic penalty formulation governed by the bulk modulus
  :math:`\kappa`, enforcing compressibility based on a specified Poisson ratio.

**2. Active Cell Stress:**
The magnitude of the isotropic active stress depends on the cell volume
fraction :math:`\phi_c`, the interaction parameter :math:`\lambda`, and
the maximum active stress :math:`P_{active}`.

Boundary Conditions
-------------------
To simulate mechanical clamping at the ends of the sample, zero-displacement
conditions are imposed on the left and right faces of the box:

* **Left boundary (** :math:`x = 0` **):** :math:`u_x = u_y = u_z = 0`
* **Right boundary (** :math:`x = L_x` **):** :math:`u_x = u_y = u_z = 0`

All other exterior boundaries (top, bottom, front, back) remain traction-free.

Postprocessing
--------------
The Cauchy stress tensor :math:`\boldsymbol{\sigma}` is extracted to compute the
deviatoric stress:

.. math::
   \mathbf{s} = \boldsymbol{\sigma} - \frac{1}{3} \text{tr}(\boldsymbol{\sigma}) \mathbf{I}

and the Von Mises stress is evaluated and projected into a Discontinuous
Galerkin (DG0) space for visualization:

.. math::
   \sigma_{VM} = \sqrt{\frac{3}{2} (\mathbf{s} : \mathbf{s})}

"""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

from fenicsoft import io
from fenicsoft.materials.cell.active.iso import (
	ActivePowerConfig,
)
from fenicsoft.materials.cell.active.iso import (
	Constitutive as ActiveMaterial,
)
from fenicsoft.materials.cell.active.iso import (
	Parameters as ActiveParams,
)
from fenicsoft.materials.iso.neo_hooke import (
	Constitutive as NeoHookeMaterial,
)
from fenicsoft.materials.iso.neo_hooke import (
	Parameters as NeoHookeParams,
)
from fenicsoft.materials.volumetric import (
	QuadraticVolumetricPenalty,
	VolumetricPenaltyParameters,
)
from fenicsoft.mesh_geometries import (
	BoxGeometry,
	BoxMarker,
	BoxMeshGenerator,
	GmshKeys,
	MeshOptions,
)

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(frozen=True)
class UserInputs:
	"""Configuration dataclass for the active stress contraction simulation (fixed boundaries).

	Attributes:
		project_prefix : pathlib.Path
			The root directory for simulation outputs and meshes.
		stem_name : str
			The base name used for generating result folders and output files.
		stem_mesh_name : str
			The base name used for generating the Gmsh mesh files.
		regenerate_mesh : bool
			If True, forces the regeneration of the mesh.
		lx : float
			Length of the computational domain in the X-direction (meters).
		ly : float
			Width of the computational domain in the Y-direction (meters).
		lz : float
			Height of the computational domain in the Z-direction (meters).
		min_char_length : float
			Minimum characteristic element size for Gmsh (meters).
		max_char_length : float
			Maximum characteristic element size for Gmsh (meters).
		young : float
			Young's modulus of the passive collagen matrix in Pascals (Pa).
		poisson : float
			Poisson's ratio of the passive matrix (overridden at runtime if needed).
		phi_c : float
			Volume fraction of the active cells within the medium.
		cil_coeff : float
			Cell interaction parameter regulating active stress.
		P_active : float
			Maximum magnitude of the active isotropic contraction stress in Pascals (Pa).
		displacement_family : str
			Finite element family (e.g. "CG", "DG") for the displacement subsol.
		displacement_name : str
			Name given to the displacement subsol.
		displacement_degree : int
			Polynomial degree for the displacement field.
		foi_degree : int
			Polynomial degree for the fields of interests (foi).
	"""

	# File system
	project_prefix: Path = Path("./outputs_active_stress")
	stem_name: str = "contraction_active"
	stem_mesh_name: str = "box_mesh"
	regenerate_mesh: bool = True

	# Geometry
	lx: float = 1.0e-3
	ly: float = 1.0e-3
	lz: float = 1.0e-3
	min_char_length: float = 2.0e-4
	max_char_length: float = 2.0e-4

	# Material
	young: float = 50.0  # Pa
	poisson: float = 0.3  # overridden at runtime

	# Cell
	phi_c: float = 0.8
	cil_coeff: float = 50.0
	P_active: float = 5000.0  # Pa

	# Function spaces
	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	displacement_degree: int = 2
	foi_degree: int = 0


def main(user_inputs: UserInputs = UserInputs()) -> None:
	"""Executes the simulation pipeline for a hydrogel with fixed lateral sides.

	This function coordinates mesh generation, problem formulation, material
	definition, boundary condition application, and time integration using a
	Newton-based nonlinear solver.

	Args:
		user_inputs : UserInputs, optional
			A dataclass instance containing all required parameters. Defaults to
			the base UserInputs configuration.
	"""
	# Mesh
	sim_paths = io.configure_environment(
		user_inputs.project_prefix,
		user_inputs.stem_name,
	)
	mesh_file = sim_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	geometry_config = BoxGeometry(
		length=user_inputs.lx,
		width=user_inputs.ly,
		height=user_inputs.lz,
	)

	if not mesh_file.exists() or user_inputs.regenerate_mesh:
		msh_file = None
		if rank == 0:
			if sim_paths.mesh_folder.exists():
				shutil.rmtree(sim_paths.mesh_folder)
			sim_paths.mesh_folder.mkdir(parents=True, exist_ok=True)

			mesh_opts = MeshOptions(
				min_size=user_inputs.min_char_length,
				max_size=user_inputs.max_char_length,
				generate_quads=False,
				extra_opts={GmshKeys.TERMINAL: 0, GmshKeys.OPTIMIZE_NETGEN: 1},
			)
			with BoxMeshGenerator(geometry_config, mesh_opts, sim_paths.mesh_folder) as gen:
				msh_file = gen.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			io.convert_msh_to_xdmf(msh_file, prune_z=False)
			logging.getLogger(__name__).info("Mesh generated.")

		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	xdmf_base = sim_paths.mesh_folder / user_inputs.stem_mesh_name
	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base)

	# Problem setup
	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)

	# Material
	material = define_material(problem, user_inputs)

	# Boundary conds
	problem = set_boundary_conditions(problem, boundaries_mf)

	# Weak form
	problem = set_weak_form(problem, material, user_inputs)

	# FOIs
	problem = set_qois_fois(problem, material, user_inputs)

	# Solve
	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={"sol_tol": [1e-8], "n_iter_max": 50},
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters={
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 1.5,
			"decel_coeff": 1.5,
		},
		write_sol=str(sim_paths.results_base_name),  # type: ignore
	)

	integrator.integrate()
	integrator.close()


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initializes the finite element problem, kinematics, and subcritical loading steps.

	Configures a continuous Galerkin (CG) function space of degree 2 for the
	displacement field. Sets up 5 active-stress ramping substeps followed by a
	single hold step to ensure nonlinear solver convergence under heavy constraints.

	Args:
		mesh : dolfin.Mesh
			The computational mesh representing the domain.
		domains_mf : dolfin.MeshFunction
			Mesh function marking volumetric subdomains.
		boundaries_mf : dolfin.MeshFunction
			Mesh function marking boundary facets.
		points_mf : dolfin.MeshFunction
			Mesh function marking specific vertices/points.
		user_inputs : UserInputs
			Dataclass containing simulation configuration parameters.

	Returns:
		dolfin_mech.problems.Problem
			The initialized FEniCS mechanical problem object.
	"""
	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = Kinematics(
		U=problem.displacement_subsol.subfunc,
		U_old=problem.displacement_subsol.func_old,
	)

	problem.set_quadrature_degree(quadrature_degree=2)

	# Subcritical loading — ramp P_active in 5 substeps of 1000 Pa each
	for k in range(5):  # type: ignore
		problem.add_step(Deltat=0.2, dt_ini=0.005, dt_min=0.0005)

	# Hold phase
	problem.add_step(Deltat=0.5, dt_ini=0.05, dt_min=0.005)

	return problem


def define_material(problem: dolfin_mech.problems.Problem, user_inputs: UserInputs) -> Any:
	"""Constructs the hyperelastic and active constitutive material model.

	The active stress is configured to ramp incrementally across 5 designated
	substeps (0 to 5000 Pa) and then remain constant during the 6th step.

	Args:
		problem : dolfin_mech.problems.Problem
			The initialized mechanical problem containing kinematics and step data.
		user_inputs : UserInputs
			Dataclass containing material parameters.

	Returns:
		Any (Constitutive combined material)
			The combined constitutive material model object.
	"""
	young = user_inputs.young
	poisson = user_inputs.poisson
	mu = young / (2.0 * (1.0 + poisson))

	params_iso = NeoHookeParams.from_shear_modulus(mu=mu)
	params_vol = VolumetricPenaltyParameters.from_young_poisson(young=young, poisson=poisson)

	mat_iso = NeoHookeMaterial(problem.kinematics, params_iso, name="collagen_iso")
	mat_vol = QuadraticVolumetricPenalty(problem.kinematics, params_vol, name="collagen_vol")

	active_params = ActiveParams(
		phi_c=dolfin.Constant(user_inputs.phi_c),  # type: ignore
		power_configs=[
			ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=1000.0),
			ActivePowerConfig.ramp(k_step=1, ini=1000.0, fin=2000.0),
			ActivePowerConfig.ramp(k_step=2, ini=2000.0, fin=3000.0),
			ActivePowerConfig.ramp(k_step=3, ini=3000.0, fin=4000.0),
			ActivePowerConfig.ramp(k_step=4, ini=4000.0, fin=5000.0),
			ActivePowerConfig.constant(k_step=5, value=5000.0),
		],
		simulation_steps=problem.steps,
		lmbda=user_inputs.cil_coeff,
	)
	mat_active = ActiveMaterial(problem.kinematics, active_params, name="active_cells")

	return mat_iso + mat_vol + mat_active


def set_boundary_conditions(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction
) -> dolfin_mech.problems.Problem:
	"""Applies fixed displacement constraints to the lateral boundaries.

	Constrains all spatial degrees of freedom (X, Y, Z) to zero on the left and
	right faces of the bounding box across all simulation time steps.

	Args:
		problem : dolfin_mech.problems.Problem
			The mechanical problem where constraints will be added.
		boundaries_mf : dolfin.MeshFunction
			Mesh function identifying the boundary facets.

	Returns:
		dolfin_mech.problems.Problem problem
			The updated problem object with boundary conditions applied.
	"""
	fixed_tags = [
		BoxMarker.LEFT,
		BoxMarker.RIGHT,
	]

	for step in range(len(problem.steps)):
		for tag in fixed_tags:
			problem.add_constraint(
				V=problem.displacement_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=tag,
				val=[0.0, 0.0, 0.0],
				k_step=step,
			)

	return problem


def set_weak_form(
	problem: dolfin_mech.problems.Problem, material: Any, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Assembles the variational weak form of the equilibrium equation.

	Defines the virtual work equation for the hyperelastic material using the
	first Piola-Kirchhoff stress tensor :math:`\mathbf{P}`.

	Args:
		problem : dolfin_mech.problems.Problem
			The mechanical problem containing the test and trial functions.
		material : Any (Constitutive)
			The combined constitutive material model.
		user_inputs : UserInputs
			Dataclass containing simulation configurations.

	Returns:
		dolfin_mech.problems.Problem
			The updated problem object with the mechanical operator added.
	"""
	from fenicsoft.operators.hyper_elasticity.pk1 import HyperElasticity

	for step in range(len(problem.steps)):
		op_mech = HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=material,
			measure=problem.dV,
			k_step=step,
		)
		problem.add_operator(op_mech, k_step=step)

	return problem


def set_qois_fois(
	problem: dolfin_mech.problems.Problem, material: Any, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Configures Fields of Interest (FOIs) for postprocessing.

	Calculates the Cauchy stress tensor :math:`\boldsymbol{\sigma}`, extracts
	its deviatoric component :math:`\mathbf{s}`, and computes the Von Mises
	stress. The resulting scalar field is projected onto a degree 0
	Discontinuous Galerkin (DG0) function space for visualization.

	Args :
		problem : dolfin_mech.problems.Problem
			The mechanical problem object to attach the FOI to.
		material : Any (Constitutive)
			The material model used to extract the Cauchy stress tensor.
		user_inputs : UserInputs
			Dataclass containing simulation configurations.

	Returns:
		dolfin_mech.problems.Problem
			The updated problem object containing the projection expression.
	"""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	sigma = material.cauchy
	identity = dolfin.Identity(3)
	dev = sigma - (1.0 / 3.0) * dolfin.tr(sigma) * identity
	von_mises = dolfin.sqrt(3.0 / 2.0 * dolfin.inner(dev, dev))

	problem.add_foi(
		name="von_mises",
		expr=von_mises,
		fs=problem.sfoi_fs,
		update_type="project",
	)

	return problem


if __name__ == "__main__":
	io.configure_logging(rank)
	main(UserInputs())
