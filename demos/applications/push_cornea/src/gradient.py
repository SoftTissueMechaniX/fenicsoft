"""Module file for the "push_cornea" demo that handles the gradient computation."""

import logging
import sys
from pathlib import Path

import dolfin
import dolfin_mech
from dolfin import Function

import fenicsoft
from fenicsoft.mesh_geometries import CorneaMarker

project_root = str(Path(__file__).resolve().parents[4])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

from demos.applications.push_cornea.src.user_inputs import UserInputs  # noqa: E402

logger = logging.getLogger(__name__)


def compute_gradient(xdmf_base_filepath: Path, user_inputs: UserInputs) -> Function:
	r"""Main function.

	Solves the following differential field equation on the cornea mesh and returns the solution.

	The boundary conditions are 0 at on the bottom face and 1 on the top face of the cornea.

	.. math::
		\Delta g = 0

	Introduces its own dolfin problem in order to solve it.

	Does not saves anything to the disk.

	Args:
		xdmf_base_filepath (Path): base path for the cornea mesh files.
		user_inputs (UserInputs): User-provided configuration options.

	Returns:
		Function: The field function defined over the cornea that verifies
			the differential equation with the boundary conditions.
	"""
	logger.log(logging.INFO, "Computing gradient.")

	if hasattr(compute_gradient, "cache"):
		logger.log(logging.INFO, "Cache Found! returning previoulsy computed function.")
		return compute_gradient.cache  # type: ignore

	mesh, domains, boundaries, points = fenicsoft.io.load_mesh_data(xdmf_base_filepath)

	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)

	gradient_subsol = problem.add_scalar_subsol(
		name=user_inputs.gradient_name, family=user_inputs.gradient_family, degree=2
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.add_step(
		Deltat=1.0,
		dt_ini=1.0,
	)

	problem.add_operator(
		fenicsoft.operators.DarcyGradient(
			function=gradient_subsol.subfunc,
			test=gradient_subsol.dsubtest,
			conductivity=dolfin.Identity(3),
			dx=problem.dV,
		)
	)

	problem.add_constraint(
		V=gradient_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.TOP,
		val=1.0,
	)

	problem.add_constraint(
		V=gradient_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.BOTTOM,
		val=0.0,
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(
			problem=problem,
			parameters=user_inputs.solver_parameters,
		),
		parameters=user_inputs.integrator_parameters,
		print_sta=False,  # type:ignore
		write_qois=False,  # type:ignore
		write_sol=False,  # type:ignore
	)

	assert integrator.integrate(), "Integrator failed to compute gradient: Aborting!"

	compute_gradient.cache = gradient_subsol.subfunc  # type: ignore

	logger.log(logging.INFO, "Done computing gradient.")

	return gradient_subsol.subfunc
