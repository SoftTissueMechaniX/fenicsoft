"""Real-FEniCS integration test for the plateau early-exit feature.

Requires a real ``dolfin``/``dolfin_mech`` install (and Gmsh) to run at all -- like every other
test under ``tests/integration/``, this cannot execute in an environment without FEniCS. See
``main_plateau_exit.py``'s own module docstring for the full physical/numerical rationale behind
the chosen duration/min_simu_seconds/sol_tol/stagnation_plateau_relative_error -- those were derived
analytically (a first-mode Terzaghi decay-rate estimate) and must be confirmed against an
actual solve; that same docstring says what to check first if this test fails.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from main_plateau_exit import _DURATION_S, _MIN_SIMU_SECONDS, run_with_plateau  # noqa: E402 #type: ignore

#: How far below _DURATION_S the plateau-enabled run's own final t must land to count as a
#: genuine early exit rather than noise
_EARLY_EXIT_CEILING_FRACTION = 0.85


def test_plateau_exit_stops_meaningfully_before_the_control_runs_full_duration(tmp_path: Path) -> None:
	"""The plateau-enabled run exits early; an otherwise-identical control run does not.

	Runs the *same* consolidation problem twice, in separate output directories: once with
	``min_simu_seconds`` left at its default ``None`` (the control -- reproducing the base
	``dolfin_mech.core.TimeIntegrator`` behavior exactly, see ``fenicsoft.io.Step``'s own
	docstring), once with it set to ``_MIN_SIMU_SECONDS`` (the only difference in configuration).
	Both must succeed; only the second should stop before the step's own nominal ``t_fin``.
	"""
	success_control, final_t_control = run_with_plateau(tmp_path / "control", min_simu_seconds=None)
	assert success_control is True
	assert final_t_control == pytest.approx(_DURATION_S, rel=1e-6)

	success_plateau, final_t_plateau = run_with_plateau(tmp_path / "plateau", min_simu_seconds=_MIN_SIMU_SECONDS)
	assert success_plateau is True
	assert final_t_plateau is not None
	# Respects its own floor: never exits before min_simu_seconds has actually elapsed.
	assert final_t_plateau >= _MIN_SIMU_SECONDS
	# Actually exited early: a comfortable margin below the control's own full duration, not a
	# borderline difference that could just as easily be numerical noise in the final substep.
	assert final_t_plateau < _EARLY_EXIT_CEILING_FRACTION * _DURATION_S
