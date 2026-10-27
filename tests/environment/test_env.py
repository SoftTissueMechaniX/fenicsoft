r"""Installed stack: imports, versions and basic linkage of the numerical libraries."""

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
	"h5py": "h5py",
}


@pytest.mark.parametrize("mod_name, label", PACKAGES.items())
def test_package_import(mod_name: str, label: str) -> None:
	r"""Each package of ``PACKAGES`` imports and reports a version."""
	try:
		lib = importlib.import_module(mod_name)
		assert lib is not None, f"Failed to import {label} ({mod_name})"

		if hasattr(lib, "__version__"):
			version = lib.__version__
		else:
			version = importlib.metadata.version(mod_name)
		print(f"  {label} version: {version}")
	except (ImportError, importlib.metadata.PackageNotFoundError) as e:
		pytest.fail(f"{label} ({mod_name}) is not installed or not found: {e}")


def test_nlopt_optimization() -> None:
	r"""NLopt (MMA) solves :math:`\min x^2` s.t. :math:`x \ge 2`: :math:`x = 2` (atol :math:`10^{-3}`)."""

	# Problem: min x^2 subject to x >= 2
	def myfunc(x: np.ndarray[Any, np.dtype[np.float64]], grad: np.ndarray[Any, np.dtype[np.float64]]) -> float:
		r""":math:`f(x) = x^2` and its gradient."""
		if grad.size > 0:
			grad[0] = 2.0 * x[0]
		return x[0] ** 2

	opt = nlopt.opt(nlopt.LD_MMA, 1)
	opt.set_min_objective(myfunc)
	opt.set_lower_bounds([2.0])
	opt.set_xtol_rel(1e-4)

	x = opt.optimize([10.0])

	assert np.isclose(x[0], 2.0, atol=1e-3, rtol=0.0), f"Optimization failed: expected 2.0, got {x[0]}"
	assert opt.last_optimum_value() is not None


def test_scipy_numpy_linkage() -> None:
	r"""SciPy SVD of a NumPy :math:`5 \times 5` matrix returns 5 singular values (BLAS/LAPACK link)."""
	try:
		a = np.random.rand(5, 5)
		_u, s, _vh = scipy.linalg.svd(a)
		assert s.shape == (5,), "SVD output shape mismatch"
	except Exception as e:
		pytest.fail(f"SciPy/NumPy linkage error: {e}")


def test_dolfin_mech_specific() -> None:
	r"""``dolfin_mech`` imports and has a ``__version__``."""
	try:
		import dolfin_mech

		assert hasattr(dolfin_mech, "__version__")
	except ImportError:
		pytest.fail("dolfin_mech is missing")
