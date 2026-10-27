r"""Shared test helpers: volume average over the unit cube.

``dolfin`` is imported inside the helper, so collecting the environment and convention tests does not need it.
"""

from typing import Any, Callable

import pytest


def cube_mean(expr: Any, mesh: Any = None) -> float:
	r"""Volume average over the unit cube, :math:`\int_\Omega e\,\mathrm dV` (:math:`|\Omega| = 1`).

	Args:
	    expr: UFL scalar.
	    mesh: Unit cube carrying the coefficients of ``expr``; ``None`` builds one (constants only).

	Returns:
	    The average.
	"""
	import dolfin

	if mesh is None:
		mesh = dolfin.UnitCubeMesh(1, 1, 1)
	return dolfin.assemble(expr * dolfin.dx(domain=mesh))


@pytest.fixture
def mean() -> Callable[..., float]:
	"""Volume average over the unit cube.

	Returns:
	    :func:`cube_mean`.
	"""
	return cube_mean
