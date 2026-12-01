r"""Microtissue between pillars, stage B: the side patches released progressively, the core held by four pillars.

Starts from the stage A state on the core patch (``pillars_cut_to_core.py``): :math:`\mathbf s_A = (\mathbf u_A,
p_A, \Phi_{c,A}, \theta_A, \varphi_A, \varepsilon_{a,A})`, reference configuration unchanged. Model, pillar pins,
nondimensionalisation and outputs: those of stage A (``pillars_biaxial.py``, reused). The time restarts at 0;
``fibre_initial`` is the stage A final orientation.

Progressive release (as the 10 s contact removal step of Mostert et al. 2026)
-------------------------------------------------------------------------------
Cutting the side patches leaves, on the cut-face nodes, the unbalanced discrete reaction of stage A

.. math::
	\mathbf r_A = R_u(\mathbf s_A; \delta\mathbf u)
	= \int_{gel} (\mathbf P_S + \mathbf P_h)(\mathbf s_A) : \nabla\delta\mathbf u
	+ \int_{pil} \mathbf P_S^{pil}(\mathbf u_A) : \nabla\delta\mathbf u
	- \int J_A p_A \mathbf F_A^{-T} : \nabla\delta\mathbf u

(zero at the interior nodes up to the stage A Newton tolerance). The momentum row of the release step (step 0) is

.. math::
	R_u(\mathbf s; \delta\mathbf u) - \bar\beta(t)\, R_u(\mathbf s_A; \delta\mathbf u) = 0,
	\qquad \bar\beta(t) = 1 - t/t_{rel},

(:class:`ResidualRelease`): exact equilibrium at :math:`t = 0`, the side reaction ramped linearly to 0 over
:math:`t_{rel}` = ``steps[0].duration`` (``RELEASE_DURATION`` = 5 s), then removed. The frozen term does not depend
on the unknowns (no Jacobian contribution); the other rows are those of stage A.

Unknowns: those of stage A (:math:`\mathbf u, p, \varepsilon_a` and, by default, :math:`\Phi_c, \tilde\phi_s,
\theta, \varphi`).

Boundary conditions (:data:`STAGE_B`)
-------------------------------------
.. image:: /_static/resources/mostert2026_constraints_bcs_pillars.svg
	:alt: Microtissue on pillars: stage B keeps the core patch (between the dashed cuts) and its four ringed pillars
	:width: 100%
	:align: center

* :math:`\mathbf u = \mathbf 0` on ``PILLAR_BASE_CORE`` (four pillars);
* :math:`p = 0` on ``FRONT/BACK/TOP/BOTTOM_GEL`` and on the two cut faces ``CUT_FACES`` from :math:`t = 0`
  (:math:`p_A \approx 0` there, stage A drained at 48 h);
* cut faces: traction :math:`\bar\beta(t)\,\mathbf r_A` (weakly), traction-free once :math:`\bar\beta = 0`; no cell
  flux;
* :math:`\alpha = 1` held (continuity with the end of stage A).

Outputs
-------
``outputs_pillars_uniaxial_release/`` (its ``mesh/`` folder holds the cut): ``results/`` (XDMF of every substep of
the release and drainage steps, then every 1800 s; QOIs ``.dat``: core pillar lid deflections, means of :math:`J`,
:math:`\lambda_a`, :math:`T_{see}`), ``.sta``, ``.out`` (the norms :math:`\|R_u(\mathbf s_A)\|`,
:math:`\|\mathbf r_A\|` and their difference are logged before the solve: the difference must be :math:`\approx 0`),
SI checkpoints if completed.

Run (after stage A and the cut): ``mpirun -np 30 python3 pillars_uniaxial_release.py``.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import dolfin
import dolfin_mech
import ufl_legacy
from dolfin_mech import core, operators

import fenicsoft
from fenicsoft import integration, io
from fenicsoft.materials.cell.active.activation import ActivatedStep, ActivePowerConfig

project_root = str(Path(__file__).resolve().parents[2])  # folder holding mostert2026_constraints/
if project_root not in sys.path:
	sys.path.insert(0, project_root)

import mostert2026_constraints.pillars.pillars_biaxial as stage_a  # noqa: E402
from mostert2026_constraints.pillars.pillars_scaling import Coefficients  # noqa: E402

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)
logger = logging.getLogger(__name__)

M = stage_a.M
STAGE_B = stage_a.PillarRegion(
	gel=(int(M.GEL_CORE),),
	pillars=(int(M.PILLAR_CORE),),
	clamped=(int(M.PILLAR_BASE_CORE),),
	drained=(*(int(m) for m in (M.FRONT_GEL, M.BACK_GEL, M.TOP_GEL, M.BOTTOM_GEL)), stage_a.CUT_FACES),
)
"""Stage B: core patch, its four pillar bases clamped, cut faces drained."""
RELEASE_DURATION = 5.0
""":math:`t_{rel}` (s) of the article runs (Mostert et al.: 10 s)."""
DRAINAGE_END = 120.0
"""End (s) of the fine-dt drainage step after the release."""
STAGE_DURATION = 48 * 3600.0
"""Stage B duration (s), Mostert et al. (uniaxial)."""
MOMENTUM_OPERATORS = (
	fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity,
	fenicsoft.operators.fluid_stress.pk1.FluidStress,
)
"""Operators of the momentum row :math:`R_u` (gel and pillar laws, :math:`-Jp\\mathbf F^{-T}`)."""


def release_steps(release_duration: float = RELEASE_DURATION) -> Tuple[ActivatedStep, ...]:
	r"""Stage B steps, :math:`\alpha = 1` held: release, drainage to 2 min, hold to 48 h.

	Args:
	    release_duration: :math:`t_{rel}` (s), duration of the release ramp :math:`\bar\beta` 1 -> 0.

	Returns:
	    The three steps: (0) release, every substep written; (1) drainage to :data:`DRAINAGE_END`, every substep
	    written; (2) hold to :data:`STAGE_DURATION`, one frame every 1800 s; no plateau exit.
	"""
	constant = ActivePowerConfig.constant(value=1.0)
	hold = STAGE_DURATION - DRAINAGE_END
	return (
		ActivatedStep(
			duration=release_duration,
			init_dt=0.1,
			min_dt=0.05,
			max_dt=0.5,
			min_simu_seconds=release_duration,
			write_period=1,
			activation=constant,
		),
		ActivatedStep(
			duration=DRAINAGE_END - release_duration,
			init_dt=0.2,
			min_dt=0.05,
			max_dt=2.0,
			min_simu_seconds=DRAINAGE_END - release_duration,
			write_period=1,
			activation=constant,
		),
		ActivatedStep(
			duration=hold,
			init_dt=2.0,
			min_dt=0.25,
			max_dt=1800.0,
			min_simu_seconds=hold,
			write_period=integration.TimeInterval(1800.0),
			activation=constant,
		),
	)


@dataclass(slots=True, frozen=True)
class UserInputs(stage_a.UserInputs):
	r"""Stage B configuration, SI units: stage A inputs (same cell law), release steps and stage B outputs.

	Attributes:
	    steps: :func:`release_steps` (:math:`t_{rel}` = ``steps[0].duration``).
	    project_prefix: Output folder (its ``mesh`` folder holds the cut).
	    stem_name: Output file stem.
	    stem_mesh_name: Core mesh file stem.
	"""

	steps: Sequence[ActivatedStep] = field(default_factory=release_steps)
	project_prefix: Path = Path("./outputs_pillars_uniaxial_release")
	stem_name: str = "pillars_uniaxial_release"
	stem_mesh_name: str = "pillars_core_mesh"


class ResidualRelease(operators.Operator):
	r"""Frozen momentum residual, ramped down: :math:`R \mathrel{+}= -\bar\beta(t)\,R_u(\mathbf s_A;\delta\mathbf u)`.

	Args:
	    frozen_form: :math:`R_u(\mathbf s_A; \delta\mathbf u)` (no dependence on the unknowns).
	    measure: A volume measure (``dolfin_mech`` filters the operators on ``measure.integral_type()``).

	Attributes:
	    measure: Volume measure.
	    tv_beta: :math:`\bar\beta`, 1 -> 0 linearly over the step (``set_value_at_t_step``).
	    res_form: Residual form.
	"""

	def __init__(self, frozen_form: Any, measure: dolfin.Measure) -> None:
		r"""Build :math:`-\bar\beta R_u(\mathbf s_A)` with :math:`\bar\beta(0) = 1`."""
		self.measure = measure
		self.tv_beta = core.TimeVaryingConstant(val_ini=1.0, val_fin=0.0)
		self.res_form = -self.tv_beta.val * frozen_form

	def set_value_at_t_step(self, t_step: float) -> None:
		r""":math:`\bar\beta = 1 - t_{step}`.

		Args:
		    t_step: Normalized time within the step, in :math:`[0, 1]`.
		"""
		self.tv_beta.set_value_at_t_step(t_step)


def frozen_momentum_form(problem: dolfin_mech.problems.Problem, k_step: int = 0) -> Any:
	r""":math:`R_u(\mathbf s_A; \delta\mathbf u)`: momentum operators of step ``k_step`` on frozen copies.

	Every unknown and old value (``sol_func``, ``sol_old_func``, each ``subsol.func_old``) is replaced by a copy of
	its current value (call once the initial state and BCs are set): :math:`\mathbf s = \mathbf s^n = \mathbf s_A`,
	hence :math:`D_a = 0` (isometric Hill chain).

	Args:
	    problem: Assembled stage B problem, before the solve.
	    k_step: Step whose momentum operators are frozen.

	Returns:
	    The frozen form.

	Raises:
	    RuntimeError: No momentum operator in the step.
	"""
	forms = [op.res_form for op in problem.steps[k_step].operators if isinstance(op, MOMENTUM_OPERATORS)]
	if not forms:
		raise RuntimeError(f"No momentum operator in step {k_step}.")
	old: Any = getattr(problem, "sol_old_func", None)
	mapping: Dict[Any, Any] = {}  # dolfin Functions as keys (hashed by UFL, not declared hashable)
	mapping[problem.sol_func] = problem.sol_func.copy(deepcopy=True)
	if old is not None:
		mapping[old] = problem.sol_func.copy(deepcopy=True)  # s^n = s_A
	for subsol in problem.subsols:
		mapping[subsol.func_old] = subsol.func_old.copy(deepcopy=True)
	return ufl_legacy.replace(sum(forms), mapping)


def check_release(
	problem: dolfin_mech.problems.Problem, release: ResidualRelease, k_step: int = 0, dt: float = 1.0
) -> float:
	r"""Log :math:`\|R_u(\mathbf s_A)\|`, :math:`\|\mathbf r_A\|` and their difference (exact freeze: 0).

	Args:
	    problem: Assembled problem at the initial state.
	    release: The release operator (:math:`\bar\beta = 1`).
	    k_step: Release step.
	    dt: Dimensionless :math:`\Delta t` set on the step operators for the check (reset by the integrator).

	Returns:
	    :math:`\|R_u(\mathbf s_A) - \mathbf r_A\|_2`.
	"""
	for op in problem.steps[k_step].operators:
		op.set_dt(dt)
		op.set_value_at_t_step(0.0)
	live = sum(op.res_form for op in problem.steps[k_step].operators if isinstance(op, MOMENTUM_OPERATORS))
	norm_live = dolfin.assemble(live).norm("l2")
	norm_frozen = dolfin.assemble(-release.res_form).norm("l2")
	norm_diff = dolfin.assemble(live + release.res_form).norm("l2")
	if rank == 0:
		logger.info(
			f"Release check: |R_u(s_A)| = {norm_live:.4e}, |r_A| = {norm_frozen:.4e}, "
			f"|R_u(s_A) - r_A| = {norm_diff:.4e} (must be ~0)."
		)
	return norm_diff


def add_release(problem: dolfin_mech.problems.Problem, coefficients: Coefficients) -> None:
	r""":class:`ResidualRelease` on step 0 (hook ``add_operators`` of ``pillars_biaxial.run``).

	Args:
	    problem: Assembled problem at the stage A state, BCs set.
	    coefficients: Dimensionless coefficients (initial :math:`\Delta t` of step 0 for the check).
	"""
	release = ResidualRelease(frozen_momentum_form(problem, k_step=0), measure=problem.dV)
	check_release(problem, release, k_step=0, dt=coefficients.steps[0].init_dt)
	problem.add_operator(operator=release, k_step=0)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Stage B: load the cut, scale, assemble with the release, solve, checkpoint.

	Args:
	    user_inputs: Configuration.

	Returns:
	    True if the simulation completed.

	Raises:
	    FileNotFoundError: ``pillars_cut_to_core.py`` not run.
	"""
	simulation_paths = io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	mesh, domains_mf, boundaries_mf, _ = io.load_mesh_data(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	initial = stage_a.read_handover(mesh, simulation_paths.mesh_folder, user_inputs)
	return stage_a.run(
		user_inputs, simulation_paths, mesh, domains_mf, boundaries_mf, STAGE_B, initial, add_operators=add_release
	)


if __name__ == "__main__":
	io.configure_logging(rank)
	if not main():
		comm.Abort(errorcode=1)
