r"""Worker of the identification: one Terzaghi consolidation at :math:`(E, k)`, solved in dimensionless variables.

:class:`TerzaghiWorker` is a :class:`fenicsoft.optimisation.Worker`: the driver (``main.py``) builds it once (mesh,
measurement times) and its runner calls :meth:`TerzaghiWorker.simulate` at each :math:`(E, k)` NLopt tries, in-process
(``SerialRunner``) or on MPI ranks (``MpiRunner``: ``mpirun -n N python3 -m fenicsoft.optimisation <run_dir>``).

Parameters (SI): ``{"young": E, "conductivity": k}``. The model is the one of ``nondim_parameters/main.py`` (its
functions are reused as they are): St Venant--Kirchhoff skeleton, Darcy, unknowns :math:`(\hat{\mathbf u}, \hat p)`
(P2/P1),

.. math::
	R_u = \int_{\Omega_0} \big(\hat{\mathbf S} - J \hat p\, \mathbf C^{-1}\big) : \delta\mathbf E \,\mathrm d\hat V
	      + \int_{\hat x=0} \hat p_0\, J\mathbf F^{-T}\mathbf N\cdot\delta\mathbf u \,\mathrm d\hat S = 0, \qquad
	R_p = \int_{\Omega_0} \frac{J - J^n}{\Delta \hat t}\,\delta p
	      + \hat k\, J\mathbf C^{-1} \hat\nabla \hat p \cdot \hat\nabla \delta p \,\mathrm d\hat V = 0,

:math:`\hat p = 0` on the drained face :math:`x = 0` (from :math:`t = 0`), :math:`u_x = 0` on :math:`x = L`,
:math:`u_y = 0` on :math:`y \in \{0, W\}`, :math:`\hat p(t = 0) = \hat p_0` elsewhere.

**Nondimensionalisation, per evaluation.** The scales follow the evaluated parameters:

.. math::
	L_0 = L, \qquad \mu_0 = M(E, \nu), \qquad t_0 = \frac{L^2}{k M}, \qquad
	\hat E = \frac{E}{\mu_0}, \quad \hat k = \frac{k \mu_0 t_0}{L_0^2} = 1, \quad \hat t = \frac{t}{t_0},

so whatever :math:`(E, k)` NLopt tries (:math:`k` over four decades), the solved system is :math:`\mathcal O(1)`.
The measurement times :math:`t_j` (SI) become :math:`\hat t_j = t_j/t_0`: one step per interval, ending exactly at
each :math:`\hat t_j`.

**Outputs.** Returned (**SI**, ``outputs.json`` of the run folder): ``time`` :math:`t_j`, ``settlement``
:math:`u(t_j)` at :math:`(0, W/2)`, ``pressure_bottom`` :math:`p_b(t_j)` at :math:`(L, W/2)`. Files of the run folder:
``results/terzaghi.dat`` (raw QOIs, solver time :math:`\hat t`), ``terzaghi.sta`` / ``.out`` (solver logs); with
``write_solution`` also ``results/terzaghi.xdmf`` (geometry in m, time in s, fields dimensionless).
"""

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import dolfin
import dolfin_mech
import numpy
from terzaghi_inputs import FloatArray, UserInputs, nondim

from fenicsoft import io, materials
from fenicsoft.io import read_qois, xdmf_units
from fenicsoft.optimisation import SimulationError, Worker

logger = logging.getLogger(__name__)


def build_problem(model: nondim.UserInputs, mesh_base: Path) -> dolfin_mech.problems.Problem:
	r"""Problem of the module docstring, in hats, with the two measured QOIs in SI.

	Args:
	    model: ``nondim_parameters`` inputs at the evaluated :math:`(E, k)` (:meth:`terzaghi_inputs.UserInputs.model`).
	    mesh_base: Base path of the XDMF mesh files (in m).

	Returns:
	    The problem.
	"""
	scales = model.scales
	mesh, domains, boundaries, points = io.load_mesh_data(mesh_base)
	mesh.coordinates()[:] = scales.nondimensionalize_length(mesh.coordinates())  # X_hat = X / L0
	mesh.bounding_box_tree().build(mesh)
	coefficients = nondim.DimensionlessCoefficients.from_inputs(model)  # E_hat, p0_hat, k_hat, t_hat steps

	problem = nondim.initialise_problem(mesh, domains, boundaries, points, model, coefficients)
	material = materials.iso.kirchhoff.Constitutive(
		kinematics=problem.kinematics,
		parameters=materials.iso.kirchhoff.Parameters.from_young_poisson(
			young=coefficients.young, poisson=model.poisson
		),
		name="kirchhoff",
	)
	nondim.set_boundary_dirichlet(problem, boundaries)
	nondim.set_boundary_neumann(problem, coefficients.load)
	nondim.set_weak_form(problem, material, coefficients.conductivity)

	# QOIs in SI (u = L0 u_hat, p = mu0 p_hat) at y = W/2, on the loaded and the impermeable faces
	u_func, p_func = problem.displacement_subsol.func, problem.pl_subsol.func
	mid = scales.nondimensionalize_length(model.width / 2.0)
	problem.add_qoi(
		name="settlement", expr=scales.redimensionalize_length(u_func[0]), point=[0.0, mid], update_type="direct"
	)
	problem.add_qoi(
		name="pressure_bottom", expr=scales.redimensionalize_stress(p_func), point=[1.0, mid], update_type="direct"
	)
	return problem


@dataclass(frozen=True)
class TerzaghiWorker(Worker):
	r"""Terzaghi consolidation at :math:`(E, k)` (module docstring).

	Attributes:
	    mesh: Base path of the XDMF mesh files (in m).
	    times: Measurement times :math:`t_j` (s), from 0, increasing: one solver step per interval.
	    increments_per_segment: Constant increments per step (:class:`terzaghi_inputs.UserInputs`).
	    write_solution: Also write the XDMF fields.
	"""

	mesh: Path
	times: Tuple[float, ...]
	increments_per_segment: int = UserInputs().increments_per_segment
	write_solution: bool = False

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, FloatArray]:
		r"""Solve at :math:`(E, k)` = ``parameters["young"], parameters["conductivity"]``.

		Args:
		    parameters: ``{"young": E, "conductivity": k}``, SI.
		    output_dir: Run folder.

		Returns:
		    SI curves ``time``, ``settlement``, ``pressure_bottom`` (rank 0; empty on the other ranks).

		Raises:
		    SimulationError: A step did not converge.
		"""
		inputs = dataclasses.replace(UserInputs(), increments_per_segment=self.increments_per_segment)
		model = inputs.model(parameters["young"], parameters["conductivity"], numpy.asarray(self.times))
		problem = build_problem(model, self.mesh)

		(output_dir / "results").mkdir(parents=True, exist_ok=True)
		results_base = output_dir / "results" / inputs.stem_name
		integrator = dolfin_mech.core.TimeIntegrator(
			problem=problem,
			solver=dolfin_mech.core.NonlinearSolver(
				problem=problem,
				parameters={"sol_tol": list(model.sol_tol), "n_iter_max": model.n_iter_max},
				relax_type="constant",
				write_iter=False,
			),
			parameters=model.time_integrator_param,
			print_out=str(output_dir / inputs.stem_name),  # type: ignore
			print_sta=str(output_dir / inputs.stem_name),  # type: ignore
			write_qois=str(results_base),  # type: ignore
			write_sol=str(results_base) if self.write_solution else False,  # type: ignore
		)
		try:
			converged = integrator.integrate()
		finally:
			integrator.close()
		if not converged:
			raise SimulationError("time integration did not converge")
		if dolfin.MPI.rank(dolfin.MPI.comm_world) != 0:
			return {}
		# dolfin_mech writes the QOIs to a file only: read back, time redimensionalised (t = t0 t_hat)
		qois = read_qois(f"{results_base}.dat")
		if self.write_solution:
			xdmf_units.redimensionalize_results(Path(f"{results_base}.xdmf"), model.scales.length, model.scales.time)
		return {
			"time": model.scales.redimensionalize_time(qois["t"]),
			"settlement": qois["settlement"],
			"pressure_bottom": qois["pressure_bottom"],
		}
