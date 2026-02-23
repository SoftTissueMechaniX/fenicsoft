"""Environment checking and dependency validation suite using pytest.

This module verifies that the numerical and mechanical simulation stack
is correctly installed, importable, and functionally linked.
"""

import importlib
import importlib.metadata
from typing import Any, Dict

import nlopt
import numpy as np
import pytest
import scipy.linalg

# Dictionary of packages to check: {module_name: display_label}
PACKAGES: Dict[str, str] = {
	"dolfin": "FEniCS",
	"statsmodels": "Statsmodels",
	"imageio": "ImageIO",
	"trimesh": "Trimesh",
	"rtree": "Rtree",
	"nlopt": "NLopt",
	"pytz": "Pytz",
	"skopt": "Scikit-Optimize",
	"scipy": "Scipy",
	"numpy": "Numpy",
	"dolfin_mech": "Dolfin Mech",
}


@pytest.mark.parametrize("mod_name, label", PACKAGES.items())
def test_package_import(mod_name: str, label: str) -> None:
	"""Checks if each package can be imported and retrieves its version.

	Args:
		mod_name: The actual python module name used in import statements.
		label: The human-readable name of the package.

	Raises:
		AssertionError: If the module fails to import or version cannot be found.
	"""
	try:
		lib = importlib.import_module(mod_name)
		assert lib is not None, f"Failed to import {label} ({mod_name})"

		# Check for version for metadata logging (optional in pytest)
		if hasattr(lib, "__version__"):
			version = lib.__version__
		else:
			version = importlib.metadata.version(mod_name)
		print(f"  {label} version: {version}")
	except (ImportError, importlib.metadata.PackageNotFoundError) as e:
		pytest.fail(f"{label} ({mod_name}) is not installed or not found: {e}")


def test_nlopt_optimization() -> None:
	"""Validates NLopt functionality with a simple constrained optimization problem.

	The test solves:
		minimize f(x) = x^2
		subject to x >= 2

	This ensures the NLopt C-extensions are correctly linked to the Python interpreter.
	"""

	# Problem: min x^2 subject to x >= 2
	def myfunc(x: np.ndarray[Any, np.dtype[np.float64]], grad: np.ndarray[Any, np.dtype[np.float64]]) -> float:
		"""Objective function for NLopt: f(x) = x^2."""
		if grad.size > 0:
			grad[0] = 2.0 * x[0]
		return x[0] ** 2

	opt = nlopt.opt(nlopt.LD_MMA, 1)
	opt.set_min_objective(myfunc)
	opt.set_lower_bounds([2.0])
	opt.set_xtol_rel(1e-4)

	x = opt.optimize([10.0])

	assert np.isclose(x[0], 2.0, atol=1e-3), f"Optimization failed: expected 2.0, got {x[0]}"
	assert opt.last_optimum_value() is not None


def test_scipy_numpy_linkage() -> None:
	"""Checks SciPy/NumPy linkage via SVD (Singular Value Decomposition).

	This test ensures that SciPy is correctly interfacing with underlying
	BLAS/LAPACK libraries through NumPy arrays.
	"""
	try:
		a = np.random.rand(5, 5)
		_u, s, _vh = scipy.linalg.svd(a)
		assert s.shape == (5,), "SVD output shape mismatch"
	except Exception as e:
		pytest.fail(f"SciPy/NumPy linkage error: {e}")


def test_dolfin_mech_specific() -> None:
	"""Performs a specific health check for the dolfin_mech package.

	Ensures the module is not only present but contains expected metadata.
	"""
	try:
		import dolfin_mech

		assert hasattr(dolfin_mech, "__version__")
	except ImportError:
		pytest.fail("dolfin_mech is missing")
