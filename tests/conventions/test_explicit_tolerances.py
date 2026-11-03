r"""Every ``approx`` / ``isclose`` / ``allclose`` call in ``tests/`` states its tolerance.

.. math::
	|a - b| \le \max(\mathrm{rel}\,|b|,\ \mathrm{abs}) \ \text{(pytest)}, \quad
	|a - b| \le \max(\mathrm{rel}\,\max(|a|, |b|),\ \mathrm{abs}) \ \text{(math)}, \quad
	|a - b| \le \mathrm{atol} + \mathrm{rtol}\,|b| \ \text{(numpy)}

Required keywords (the defaults are hidden and scale dependent, e.g. ``numpy.isclose``'s ``atol=1e-8``):

* ``pytest.approx``: ``rel`` or ``abs``;
* ``math.isclose``: ``rel_tol`` or ``abs_tol``;
* ``numpy.isclose``, ``numpy.allclose``, ``numpy.testing.assert_allclose``: ``rtol`` and ``atol``.

Forbidden: ``numpy.testing.assert_almost_equal``, ``assert_array_almost_equal`` and ``assert_approx_equal``. Their
tolerance is a number of ``decimal`` places (absolute :math:`1.5\cdot10^{-d}`, or significant digits), default 7:
use ``assert_allclose`` with ``rtol`` and ``atol`` instead.

``isclose``/``allclose`` are recognised through their module (``math.``, ``np.``, ``numpy.``): import the module,
not the function. Not checked: bare ``==`` on floats (exact by design, e.g. step ends) and the second, hidden
tolerance when only one is given (``approx(rel=...)`` keeps ``abs=1e-12``, ``isclose(abs_tol=...)`` keeps
``rel_tol=1e-9``).
"""

import ast
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

TESTS_DIR = Path(__file__).resolve().parents[1]

#: call name -> (keyword groups; each group needs at least one of its keywords)
RULES: Dict[str, Tuple[Tuple[str, ...], ...]] = {
	"approx": (("rel", "abs"),),
	"isclose": (("rel_tol", "abs_tol"),),
	"np.isclose": (("rtol",), ("atol",)),
	"np.allclose": (("rtol",), ("atol",)),
	"assert_allclose": (("rtol",), ("atol",)),
}

#: ``decimal``-based numpy comparisons, reported whatever their keywords
FORBIDDEN = ("assert_almost_equal", "assert_array_almost_equal", "assert_approx_equal")


def _rule_key(call: ast.Call) -> str:
	"""Name of the comparison called, ``""`` if not a tolerance comparison.

	Args:
		call: Call node.

	Returns:
		Key of :data:`RULES`, a name of :data:`FORBIDDEN`, or ``""``.
	"""
	func = call.func
	name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
	owner = func.value.id if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) else ""
	if name in ("isclose", "allclose") and owner in ("np", "numpy"):
		return f"np.{name}"
	if name == "isclose" and owner == "math":
		return "isclose"
	return name if name in ("approx", "assert_allclose", *FORBIDDEN) else ""


def missing_tolerances(path: Path) -> List[str]:
	"""Comparisons of ``path`` lacking a required tolerance keyword, or using a forbidden one.

	Args:
		path: Python test file.

	Returns:
		``"file:line name needs kw"`` / ``"file:line name is decimal-based..."`` entries (empty if compliant).
	"""
	issues = []
	for node in ast.walk(ast.parse(path.read_text())):
		key = _rule_key(node) if isinstance(node, ast.Call) else ""
		if not key:
			continue
		where = f"{path.relative_to(TESTS_DIR)}:{node.lineno}"
		if key in FORBIDDEN:
			issues.append(f"{where} {key} is decimal-based: use assert_allclose(rtol=..., atol=...)")
			continue
		given = {kw.arg for kw in node.keywords}
		for group in RULES[key]:
			if not given.intersection(group):
				issues.append(f"{where} {key} needs {' or '.join(group)}")
	return issues


@pytest.mark.parametrize("path", sorted(TESTS_DIR.rglob("*.py")), ids=lambda p: str(p.relative_to(TESTS_DIR)))
def test_tolerances_are_explicit(path: Path) -> None:
	"""No implicit default tolerance.

	Args:
		path: Python test file.
	"""
	issues = missing_tolerances(path)
	assert not issues, "\n".join(issues)
