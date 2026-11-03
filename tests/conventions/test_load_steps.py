r"""Load steps are registered with :func:`fenicsoft.integration.add_step` / ``add_steps``, never directly.

A direct ``problem.add_step(Deltat=...)`` (``dolfin_mech``) skips the fields ``dolfin_mech`` does not know
(``min_simu_seconds``): the plateau exit of ``DecimatedTimeIntegrator`` is then silently off. Checked in ``src/``,
``demos/`` and ``tests/`` (``archives/`` excluded); only ``integration/step.py`` may call it.
"""

import ast
from pathlib import Path
from typing import List

import pytest

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = ROOT / "src" / "fenicsoft" / "integration" / "step.py"
SOURCES = sorted(p for folder in ("src", "demos", "tests") for p in (ROOT / folder).rglob("*.py") if p != ALLOWED)


def direct_add_steps(path: Path) -> List[str]:
	"""Calls ``<obj>.add_step(Deltat=...)`` of ``path`` (the ``dolfin_mech`` signature).

	Args:
		path: Python file.

	Returns:
		``"<file>:<line>"`` of each direct call.
	"""
	tree = ast.parse(path.read_text(encoding="utf-8"))
	return [
		f"{path.relative_to(ROOT)}:{node.lineno}"
		for node in ast.walk(tree)
		if isinstance(node, ast.Call)
		and isinstance(node.func, ast.Attribute)
		and node.func.attr == "add_step"
		and any(keyword.arg == "Deltat" for keyword in node.keywords)
	]


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_direct_dolfin_mech_add_step(path: Path) -> None:
	"""No ``problem.add_step(Deltat=...)``: use ``fenicsoft.integration.add_step`` / ``add_steps``."""
	assert direct_add_steps(path) == []
