r"""Integration and regression tests for hyperelastic material laws.

This module validates the proper implementation of all hyperelastic
constitutive laws by simulating both the bending and the torsion of a
3D cantilever beam and comparing the numerical results against analytical
theories (Euler-Bernoulli for bending, Saint-Venant for torsion).

Boundary Conditions
-------------------
The simulations are performed on a 3D box mesh (cantilever beam) with the following
boundary conditions:

* **Bending Test:**
    * **Clamped Edge:** The left face (:math:`x = 0`) is fully clamped (Dirichlet :math:`\mathbf{u} = \mathbf{0}`).
    * **Loading:** A uniform pressure :math:`P` is applied to the top face (:math:`z = H`) via a Neumann BC.

* **Torsion Test:**
    * **Clamped Edge:** The left face (:math:`x = 0`) is fully clamped (Dirichlet :math:`\mathbf{u} = \mathbf{0}`).
    * **Loading:** A pure torsional moment :math:`T` is applied to the right face (:math:`x = L`).

Analytical Solutions
--------------------
The numerical results are validated against linear analytical theories with a tolerance
margin of 5% to account for 3D anticlastic bending, Timoshenko shear deformations, and
Poynting effects (non-linear warping coupling).

**1. Euler-Bernoulli Bending**

The maximum vertical deflection at the free end is given by:

.. math::
    \delta_{max} = \frac{q L^4}{8 E I}

where:
	* :math:`q` is the linear load (:math:`P \times W`).
	* :math:`L` is the beam length.
	* :math:`E` is the equivalent small-strain Young's modulus.
	* :math:`I` is the area moment of inertia (:math:`I = \frac{W H^3}{12}`).

**2. Saint-Venant Torsion**

The twist angle :math:`\theta` at the free end for a rectangular cross-section is:

.. math::
    \theta = \frac{T L}{G K}

where:
	* :math:`T` is the applied torsional moment.
	* :math:`G` is the equivalent shear modulus (or :math:`\mu`).
	* :math:`K` is the torsional constant given by :math:`K = \beta W H^3`
	* with :math:`\beta = \frac{1}{3} - 0.21 \frac{H}{W} \left(1 - \frac{H^4}{12 W^4}\right)` (assuming :math:`W \ge H`)

Tested Materials
----------------
The following hyperelastic material formulations are mapped to their equivalent small-strain
properties and validated:

+-------------------------------+---------------------------------------------------------+
| Material Model                | Formulation Details                                     |
+===============================+=========================================================+
| Kirchhoff                     | Standard St. Venant-Kirchhoff (pure displacement).      |
+-------------------------------+---------------------------------------------------------+
| Isochoric Neo-Hookean         | Deviatoric Neo-Hookean + Logarithmic Volumetric Penalty.|
+-------------------------------+---------------------------------------------------------+
| Exponential (HGO-iso)         | Isotropic Exponential + Ogden Volumetric Penalty.       |
+-------------------------------+---------------------------------------------------------+
| Incompressible Neo-Hookean    | Strictly incompressible (Mixed P2-P1 Taylor-Hood space).|
+-------------------------------+---------------------------------------------------------+
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import dolfin
import dolfin_mech
import pandas as pd
import pytest
from dolfin_mech.operators import Operator

# Material imports based on the provided project structure
from rosaly_hydrogels import io
from rosaly_hydrogels.materials.iso.exponential import Constitutive as ExponentialMaterial
from rosaly_hydrogels.materials.iso.exponential import Parameters as ExponentialParameters
from rosaly_hydrogels.materials.iso.kirchhoff import Constitutive as KirchhoffMaterial
from rosaly_hydrogels.materials.iso.kirchhoff import Parameters as KirchhoffParameters
from rosaly_hydrogels.materials.iso.neo_hooke import Constitutive as IsochoricNeoHookean
from rosaly_hydrogels.materials.iso.neo_hooke import Incompressible as IncompressibleNeoHookean
from rosaly_hydrogels.materials.iso.neo_hooke import IncompressibleParameters
from rosaly_hydrogels.materials.iso.neo_hooke import Parameters as IsochoricParameters
from rosaly_hydrogels.materials.volumetric import (
	LogQuadraticVolumetricPenalty,
	OgdenVolumetricPenalty,
	VolumetricPenaltyParameters,
)
from rosaly_hydrogels.mesh_geometries import (
	BoxGeometry,
	BoxMarker,
	BoxMeshGenerator,
	GmshKeys,
	MeshOptions,
)
from rosaly_hydrogels.operators.hyper_elasticity import VolumetricConstraint
from rosaly_hydrogels.operators.hyper_elasticity.pk1 import HyperElasticity

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

# ================================================================= #
# speed up for tests
# ================================================================= #
dolfin.parameters["form_compiler"]["quadrature_degree"] = 4
dolfin.parameters["form_compiler"]["optimize"] = True
dolfin.parameters["form_compiler"]["cpp_optimize"] = True
dolfin.parameters["form_compiler"]["cpp_optimize_flags"] = "-O3 -ffast-math"


@dataclass(frozen=True)
class BeamConfig:
	"""Configuration parameters for the cantilever beam tests."""

	length: float = 10.0
	width: float = 1.0
	height: float = 1.0
	pressure_load: float = 1.0
	torsional_moment: float = 0.5
	char_length: float = 0.5


# ----------------------------------------------------------------- #
#                        Analytical Solutions                       #
# ----------------------------------------------------------------- #


def get_analytical_deflection(config: BeamConfig, equivalent_youngs: float) -> float:
	r"""Compute the analytical maximum deflection of a cantilever beam."""
	inertia = (config.width * (config.height**3)) / 12.0
	linear_load = config.pressure_load * config.width
	return (linear_load * (config.length**4)) / (8.0 * equivalent_youngs * inertia)


def get_analytical_twist(config: BeamConfig, shear_modulus: float) -> float:
	r"""Compute the analytical twist angle of a rectangular cantilever beam.

	Using Saint-Venant's torsion theory for a rectangular cross-section.
	The twist angle theta is given by:

	.. math::
	    \theta = (T * L) / (G * K)

	"""
	w = max(config.width, config.height)
	h = min(config.width, config.height)

	# Saint-Venant's approximation coefficient for rectangular sections
	beta = (1.0 / 3.0) - 0.21 * (h / w) * (1.0 - (h**4) / (12.0 * w**4))
	coeff_torsion = beta * w * (h**3)

	theta = (config.torsional_moment * config.length) / (shear_modulus * coeff_torsion)
	return theta


# ----------------------------------------------------------------- #
#                        Custom Operators                           #
# ----------------------------------------------------------------- #


class StaticTorsionLoad(Operator):
	r"""Custom Neumann boundary operator to apply a pure torsional moment.

	Applies a shear traction field :math:`\mathbf{t}` that generates a
	pure moment around the X-axis.
	"""

	def __init__(self, u_test: Any, measure: dolfin.Measure, mesh: dolfin.Mesh, config: BeamConfig):
		"""Initialises the operator."""
		self.measure = measure
		coord = dolfin.SpatialCoordinate(mesh)

		y, z = coord[1], coord[2]  # type: ignore
		w, h = config.width, config.height
		y_c, z_c = w / 2.0, h / 2.0

		# Polar moment of inertia
		polar_momentum_inertia = (w * h**3) / 12.0 + (h * w**3) / 12.0
		c = config.torsional_moment / polar_momentum_inertia

		# Torsional shear traction vector
		t = dolfin.as_vector((0.0, -c * (z - z_c), c * (y - y_c)))
		self.res_form = -dolfin.inner(t, u_test) * self.measure


# ----------------------------------------------------------------- #
#                        Simulation Runners                         #
# ----------------------------------------------------------------- #


def setup_material_and_operators(
	problem: dolfin_mech.problems.Problem, mat_type: str, mat_params: Dict[str, float]
) -> Tuple[Any, List[Operator]]:
	"""Factory to build the requested material law and its specific operators."""
	operators = []

	if mat_type == "kirchhoff":
		params = KirchhoffParameters.from_young_poisson(young=mat_params["young"], poisson=mat_params["poisson"])
		material = KirchhoffMaterial(problem.kinematics, params, name="kirchhoff")

	elif mat_type == "isochoric_neo_hookean":
		iso_params = IsochoricParameters.from_shear_modulus(mu=mat_params["mu"])
		iso_mat = IsochoricNeoHookean(problem.kinematics, iso_params, name="iso_nh")
		pen_params = VolumetricPenaltyParameters(kappa=mat_params["kappa"])
		pen_mat = LogQuadraticVolumetricPenalty(problem.kinematics, pen_params, name="penalty")
		material = iso_mat + pen_mat

	elif mat_type == "exponential":
		exp_params = ExponentialParameters(k1=mat_params["k1"], k2=mat_params["k2"])
		exp_mat = ExponentialMaterial(problem.kinematics, exp_params, name="iso_exp")
		pen_params = VolumetricPenaltyParameters(kappa=mat_params["kappa"])
		pen_mat = OgdenVolumetricPenalty(problem.kinematics, pen_params, name="penalty")
		material = exp_mat + pen_mat

	elif mat_type == "incompressible":
		params = IncompressibleParameters.from_shear_modulus(mu=mat_params["mu"], p=problem.p_subsol.subfunc)
		material = IncompressibleNeoHookean(problem.kinematics, params, name="strict_nh")
		incomp_op = VolumetricConstraint(
			kinematics=problem.kinematics, p_test=problem.p_subsol.dsubtest, measure=problem.dV
		)
		operators.append(incomp_op)
	else:
		raise ValueError(f"Unknown material type: {mat_type}")

	solid_operator = HyperElasticity(
		disp=problem.displacement_subsol.subfunc,
		disp_test=problem.displacement_subsol.dsubtest,
		material=material,
		measure=problem.dV,
	)
	operators.append(solid_operator)

	return material, operators


def run_simulation(
	config: BeamConfig, output_dir: Path, mat_type: str, mat_params: Dict[str, float], sim_type: str
) -> Dict[str, Any]:
	"""Unified runner for both bending and torsion, supporting all materials."""
	mesh_folder = output_dir / "mesh"
	stem_name = f"{sim_type}_mesh"
	xdmf_base_path = mesh_folder / stem_name

	if rank == 0:
		mesh_folder.mkdir(parents=True, exist_ok=True)
		mesh_options = MeshOptions(
			min_size=config.char_length,
			max_size=config.char_length,
			generate_quads=False,
			extra_opts={GmshKeys.TERMINAL: 0, GmshKeys.OPTIMIZE_NETGEN: 1},
		)
		with BoxMeshGenerator(
			BoxGeometry(config.length, config.width, config.height), mesh_options, mesh_folder
		) as generator:
			msh_file = generator.generate(mesh_stem_name=stem_name)
		io.convert_msh_to_xdmf(msh_file, prune_z=False)

	comm.Barrier()

	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base_path)
	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)

	problem.displacement_subsol = problem.add_vector_subsol(name="displacement", family="CG", degree=2)
	if mat_type == "incompressible":
		problem.p_subsol = problem.add_scalar_subsol(name="pressure", family="CG", degree=1)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)
	problem.add_step(Deltat=1.0, dt_ini=1.0, dt_min=1.0)

	_, extra_ops = setup_material_and_operators(problem, mat_type, mat_params)
	for op in extra_ops:
		problem.add_operator(operator=op, k_step=0)

	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=boundaries_mf,
		sub_domain_id=BoxMarker.LEFT,
		val=[0.0, 0.0, 0.0],
		k_step=0,
	)

	if sim_type == "bending":
		load_op = dolfin_mech.operators.loading.SurfacePressure(
			U_test=problem.displacement_subsol.dsubtest,
			kinematics=problem.kinematics,
			N=problem.mesh_normals,
			measure=problem.dS(int(BoxMarker.TOP)),
			P_val=config.pressure_load,
		)
		problem.add_qoi(
			name="target_qoi",
			expr=problem.displacement_subsol.subfunc[2],
			point=[config.length, config.width / 2.0, config.height / 2.0],
			update_type="direct",
		)

	elif sim_type == "torsion":
		load_op = StaticTorsionLoad(
			u_test=problem.displacement_subsol.dsubtest,
			measure=problem.dS(int(BoxMarker.RIGHT)),
			mesh=mesh,
			config=config,
		)
		# Measure Z displacement at the edge (y = W) to deduce the twist angle
		problem.add_qoi(
			name="target_qoi",
			expr=problem.displacement_subsol.subfunc[2],
			point=[config.length, config.width, config.height / 2.0],
			update_type="direct",
		)

	problem.add_operator(operator=load_op, k_step=0)  # type: ignore

	# 6. Solve
	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem, parameters={"sol_tol": [1e-8, 1e-8], "n_iter_max": 15}, relax_type="constant", write_iter=False
	)
	qoi_base_path = str(output_dir / f"results-{sim_type}-qois")

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters={"n_iter_for_accel": 4, "n_iter_for_decel": 16, "accel_coeff": 2, "decel_coeff": 2},
		print_out=str(output_dir / f"solver-{sim_type}"),  # type: ignore
		print_sta=str(output_dir / f"solver-{sim_type}"),  # type: ignore
		write_qois=qoi_base_path,  # type: ignore
		write_sol=str(output_dir / f"results-{sim_type}"),  # type: ignore
	)

	success = integrator.integrate()
	integrator.close()
	comm.Barrier()

	target_val = 0.0
	if rank == 0:
		qoi_file = Path(f"{qoi_base_path}.dat")
		if qoi_file.exists():
			df = pd.read_csv(qoi_file, sep=r"\s+", skiprows=1, names=["t", "target_qoi"])
			target_val = df["target_qoi"].iloc[-1]

	target_val = comm.bcast(target_val, root=0)

	output = abs(target_val)
	if sim_type == "torsion":
		# Theta approx = u_z / (W/2)
		output = output / (config.width / 2.0)

	return {"success": success, "value": output}


# ----------------------------------------------------------------- #
#                           Test Cases                              #
# ----------------------------------------------------------------- #

# Base parameters
E_target = 1e5
mu_target = 1e5 / 3.0
kappa_val = 1e6
poisson_val = 0.0

# Solid mechanics conversion formulas
# E = 9 * K * G / (3 * K + G)  <- Compressible
# E = 3 * G                    <- Incompressible (v = 0.5)
# G = E / (2 * (1 + v))

# Tuple format: (mat_type, params, equivalent_youngs, equivalent_shear)
TEST_MATERIALS = [
	("kirchhoff", {"young": E_target, "poisson": poisson_val}, E_target, E_target / (2.0 * (1.0 + poisson_val))),
	(
		"isochoric_neo_hookean",
		{"mu": mu_target, "kappa": kappa_val},
		(9.0 * kappa_val * mu_target) / (3.0 * kappa_val + mu_target),
		mu_target,
	),
	(
		"exponential",
		{"k1": mu_target, "k2": 1.0, "kappa": kappa_val},
		(9.0 * kappa_val * mu_target) / (3.0 * kappa_val + mu_target),
		mu_target,
	),
	("incompressible", {"mu": mu_target}, 3.0 * mu_target, mu_target),
]


@pytest.mark.parametrize("mat_type, mat_params, eq_youngs, _", TEST_MATERIALS)
def test_material_bending(tmp_path: Path, mat_type: str, mat_params: Dict[str, float], eq_youngs: float, _) -> None:
	"""Ensure hyperelastic laws converge and match Euler-Bernoulli."""
	config = BeamConfig()
	results = run_simulation(config, tmp_path, mat_type, mat_params, sim_type="bending")

	assert results["success"] is True, f"Newton-Raphson failed for {mat_type}."

	num_deflection = results["value"]
	ana_deflection = get_analytical_deflection(config, eq_youngs)
	err = abs(num_deflection - ana_deflection) / ana_deflection

	print(
		f"\n[BENDING - {mat_type.upper()}] Num:{num_deflection:.5e} | Ana: {ana_deflection:.5e} | Err: {err * 100:.2f}%"
	)

	# 5% margin for Timoshenko effects
	assert num_deflection == pytest.approx(
		ana_deflection, rel=0.05
	), f"[{mat_type}] Bending mismatch! Numeric: {num_deflection:.5f}, Analytical: {ana_deflection:.5f}"


@pytest.mark.parametrize("mat_type, mat_params, _, eq_shear", TEST_MATERIALS)
def test_material_torsion(tmp_path: Path, mat_type: str, mat_params: Dict[str, float], _, eq_shear: float) -> None:
	"""Ensure hyperelastic laws converge and match Saint-Venant Torsion."""
	config = BeamConfig()
	results = run_simulation(config, tmp_path, mat_type, mat_params, sim_type="torsion")

	assert results["success"] is True, f"Newton-Raphson failed for {mat_type}."

	num_twist = results["value"]
	ana_twist = get_analytical_twist(config, eq_shear)
	err = abs(num_twist - ana_twist) / ana_twist

	print(
		f"\n[TORSION - {mat_type.upper()}] Num: {num_twist:.5e} rad | Ana: {ana_twist:.5e} rad | Err: {err * 100:.2f}%"
	)

	# 5% margin for warping non-linearities
	assert num_twist == pytest.approx(
		ana_twist, rel=0.05
	), f"[{mat_type}] Torsion mismatch! Numeric: {num_twist:.5e}, Analytical: {ana_twist:.5e}"
