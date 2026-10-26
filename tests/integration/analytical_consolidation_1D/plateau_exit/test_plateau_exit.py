r"""Plateau early exit of :class:`~fenicsoft.integration.DecimatedTimeIntegrator` on a real Terzaghi solve.

Settings and their rationale: ``main_plateau_exit.py``. Requires ``dolfin``, ``dolfin_mech`` and Gmsh.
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
	r"""The plateau run exits in :math:`[t_{min}, 0.85\, t_{fin})`; the control run reaches :math:`t_{fin}`."""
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
