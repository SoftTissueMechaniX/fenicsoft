r"""Integration (slow): the two identification demos, reduced, converge to known parameters.

Each test runs the worker of a demo (imported from ``demos/``, not copied) through the whole pipeline. The reference
curves are computed **by the same FE worker at the target** :math:`\mathbf p^\star`, so that :math:`J(\mathbf p^\star)
= 0` exactly (no model or discretisation error): the identified parameters must be the target, up to the optimiser
tolerance. The cost is the demo's misfit squared, :math:`J = \widehat{\mathrm{RMSE}}^2` (quadratic near
:math:`\mathbf p^\star`: ``LN_BOBYQA`` converges in a few tens of solves).

* **Terzaghi** (``demos/analytical_consolidation_1D/terzaghi_identification``): :math:`(E, k)` of a poro-elastic
  column, settlement and pressure curves, :math:`k` on a log map; 5 measurement intervals, 2 increments each; solves on
  2 MPI ranks (:class:`~fenicsoft.optimisation.MpiRunner`): FE under MPI, through ``worker.json`` / ``outputs.json``.
* **Cylinder bending** (``demos/cylinder_bending_identification``): :math:`(E, \nu)` of a neo-Hookean cantilever,
  tip deflection and anticlastic displacement; coarse mesh (:math:`h = 0.8`), 2 load intervals; solves in-process
  (:class:`~fenicsoft.optimisation.SerialRunner`).

Checks: relative errors on the parameters below :math:`10^{-3}`, :math:`J < 10^{-8}`, no failed solve. Excluded from
``make test-fast``.
"""

import dataclasses
import shutil
import sys
from pathlib import Path
from typing import Dict

import pytest

from fenicsoft.optimisation import (
	BoundedParameter,
	Identification,
	MpiRunner,
	NloptSettings,
	Outputs,
	SerialRunner,
	Worker,
	run_nlopt,
)

DEMOS = Path(__file__).resolve().parents[3] / "demos"
TERZAGHI_DIR = DEMOS / "analytical_consolidation_1D" / "terzaghi_identification"
CYLINDER_DIR = DEMOS / "cylinder_bending_identification"
#: Optimiser of both tests.
SETTINGS = NloptSettings(algorithm="LN_BOBYQA", max_evaluations=80, xtol_abs=1e-4)


def demo_on_path(folder: Path) -> None:
	r"""Put a demo folder on ``sys.path``: its modules import each other by plain name, as the scripts do.

	Args:
	    folder: Demo folder.
	"""
	if str(folder) not in sys.path:
		sys.path.insert(0, str(folder))


def reference_at(worker: Worker, target: Dict[str, float], run_dir: Path) -> Outputs:
	r"""Curves of ``worker`` at the target (the synthetic data of the test).

	Args:
	    worker: Demo worker.
	    target: Target parameters.
	    run_dir: Run folder.

	Returns:
	    The reference outputs.
	"""
	result = SerialRunner().run(worker, target, run_dir)
	assert result.success and result.outputs is not None, result.message
	return result.outputs


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not available")
def test_terzaghi_identification_recovers_the_target(tmp_path: Path) -> None:
	r""":math:`(E, k)` from :math:`(1.4 E^\star, k^\star/2)`: target recovered on 2 MPI ranks."""
	demo_on_path(TERZAGHI_DIR)
	from reference import make_cost
	from terzaghi_inputs import UserInputs, nondim
	from terzaghi_worker import TerzaghiWorker

	inputs = dataclasses.replace(UserInputs(), project_prefix=tmp_path, n_times=5)
	model = inputs.model(inputs.young_initial, inputs.conductivity_initial, inputs.times)
	mesh = nondim.build_mesh(model).mesh_folder / model.stem_mesh_name
	worker = TerzaghiWorker(mesh=mesh, times=tuple(inputs.times.tolist()), increments_per_segment=2)
	target = {"young": inputs.young_target, "conductivity": inputs.conductivity_target}
	misfit = make_cost(reference_at(worker, target, tmp_path / "reference"))

	identification = Identification(
		parameters=[
			BoundedParameter("young", 1.4 * target["young"], *inputs.young_bounds),
			BoundedParameter("conductivity", target["conductivity"] / 2, *inputs.conductivity_bounds, log_scale=True),
		],
		worker=worker,
		runner=MpiRunner(n_ranks=2, timeout=600.0, environment={"OMP_NUM_THREADS": "1"}),
		cost=lambda outputs: misfit(outputs) ** 2,
		output_dir=tmp_path,
	)
	result = run_nlopt(identification, SETTINGS)

	assert result.success, result.message
	assert result.n_failures == 0
	for name, value in target.items():
		assert result.parameters[name] == pytest.approx(value, rel=1e-3), name
	assert result.objective < 1e-8


def test_cylinder_bending_identification_recovers_the_target(tmp_path: Path) -> None:
	r""":math:`(E, \nu)` from :math:`(1.5, 0.2)`: target :math:`(1, 0.3)` recovered (in-process solves)."""
	demo_on_path(CYLINDER_DIR)
	from analytical import make_cost
	from cylinder_worker import CylinderBendingWorker
	from inputs import UserInputs

	from fenicsoft.io import convert_msh_to_xdmf
	from fenicsoft.mesh_geometries import CylinderGeometry, CylinderMeshGenerator, MeshOptions

	inputs = UserInputs()
	geometry = CylinderGeometry(radius=inputs.radius, height=inputs.length)
	with CylinderMeshGenerator(geometry, MeshOptions(min_size=0.8, max_size=0.8), tmp_path / "mesh") as generator:
		convert_msh_to_xdmf(generator.generate(inputs.stem_mesh_name))
	times = (0.0, 0.5, 1.0)
	worker = CylinderBendingWorker(
		mesh=tmp_path / "mesh" / inputs.stem_mesh_name,
		times=times,
		forces=tuple(inputs.force_max * t for t in times),
	)
	target = {"young": inputs.young_target, "poisson": inputs.poisson_target}
	misfit = make_cost(reference_at(worker, target, tmp_path / "reference"))

	identification = Identification(
		parameters=[
			BoundedParameter("young", 1.5, *inputs.young_bounds),
			BoundedParameter("poisson", 0.2, *inputs.poisson_bounds),
		],
		worker=worker,
		runner=SerialRunner(),
		cost=lambda outputs: misfit(outputs) ** 2,
		output_dir=tmp_path,
	)
	result = run_nlopt(identification, SETTINGS)

	assert result.success, result.message
	assert result.n_failures == 0
	for name, value in target.items():
		assert result.parameters[name] == pytest.approx(value, rel=1e-3), name
	assert result.objective < 1e-8
