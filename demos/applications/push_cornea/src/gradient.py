r"""Through-thickness coordinate :math:`g` of the cornea, used for the graded material parameters.

.. image:: /_static/resources/gradient_cornea_diagram.svg
	:alt: g = 0 on the bottom face, g = 1 on the top face
	:width: 100%
	:align: center
"""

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
	r"""Solve :math:`\Delta g = 0` on the cornea, :math:`g = 0` on BOTTOM and :math:`g = 1` on TOP.

	.. math::
		\int_{\Omega_0} \nabla g \cdot \nabla \delta g \,\mathrm dV = 0

	Own problem (``DarcyGradient`` with :math:`\mathbf K = \mathbf I`, :math:`P_2`), nothing written to disk. The
	result is cached on the function: the mesh is assumed unchanged between calls.

	Args:
	    xdmf_base_filepath: Base path of the mesh files.
	    user_inputs: Inputs.

	Returns:
	    :math:`g`.

	Raises:
	    AssertionError: If the solve fails.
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

	fenicsoft.integration.add_step(problem, fenicsoft.integration.Step(duration=1.0, init_dt=1.0, min_dt=1.0))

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
	integrator.close()  # release the .out log before the process ends (fenicsoft.io.exit_now does not)

	compute_gradient.cache = gradient_subsol.subfunc  # type: ignore

	logger.log(logging.INFO, "Done computing gradient.")

	return gradient_subsol.subfunc
