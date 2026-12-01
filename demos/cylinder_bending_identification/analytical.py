r"""Analytical cantilever (Timoshenko / Saint-Venant flexure) and the synthetic "experimental" CSV.

Circular cylinder of radius :math:`R`, length :math:`L`, axis :math:`z`, clamped at :math:`z = 0`, end force
:math:`F \mathbf e_x` at :math:`z = L`. Small strains, isotropic material :math:`(E, \nu)` (the small-strain
limit of the compressible neo-Hookean law of the demo), :math:`I = \pi R^4/4`, :math:`A = \pi R^2`,
:math:`G = E/(2(1+\nu))`:

.. math::
	\delta(F) = u_x(0, 0, L) = \frac{F L^3}{3 E I} + \frac{F L}{k_s G A}, \qquad
	k_s = \frac{6(1+\nu)}{7+6\nu}

(bending + shear; :math:`k_s` of the Saint-Venant flexure of a circular section). The section at :math:`z` has the
curvature :math:`\kappa(z) = F (L - z)/(E I)`: axial strain :math:`\varepsilon_{zz} = -\kappa x`, lateral strains
:math:`\varepsilon_{xx} = \varepsilon_{yy} = \nu \kappa x`, hence the anticlastic lateral displacement

.. math::
	u_y(x, y, z) = \nu\, \kappa(z)\, x y = \frac{\nu F (L - z)}{E I}\, x y .

:math:`\delta \propto 1/E` (the shear term is a few % for :math:`L/R = 10`) and :math:`u_y \propto \nu/E`: the pair
:math:`(\delta, u_y)` identifies :math:`(E, \nu)`, :math:`\delta` alone only :math:`E`.

Valid away from the clamp (whose lateral restraint is ignored) and for :math:`\delta \ll L`.

Misfit of a simulation (:func:`make_cost`), each curve scaled by its peak, the reference linearly interpolated at the
simulated times :math:`t_i > 0`:

.. math::
	J = \sqrt{\tfrac12\big(\widehat{\mathrm{RMSE}}_\delta^2 + \widehat{\mathrm{RMSE}}_{u_y}^2\big)}.
"""

import math
from pathlib import Path
from typing import Callable, Dict, Mapping, Sequence

import numpy
from numpy.typing import ArrayLike, NDArray

from fenicsoft.io import export_to_csv, read_csv_columns
from fenicsoft.optimisation import Outputs, combined_rmse, curve_rmse

#: Array of floats.
FloatArray = NDArray[numpy.float64]
#: Measured quantities: outputs of the worker = columns of the reference CSV.
MEASURED = ("tip_deflection", "lateral_displacement")
#: Columns of the reference CSV, in order.
CSV_COLUMNS = ("time", "force", "tip_deflection", "lateral_displacement")


def second_moment_of_area(radius: float) -> float:
	r"""Second moment of area of a disc, :math:`I = \pi R^4 / 4`.

	Args:
	    radius: :math:`R`.

	Returns:
	    :math:`I`.
	"""
	return math.pi * radius**4 / 4.0


def shear_coefficient(poisson: float) -> float:
	r"""Shear coefficient of a circular section, :math:`k_s = 6(1+\nu)/(7+6\nu)`.

	Args:
	    poisson: :math:`\nu`.

	Returns:
	    :math:`k_s`.
	"""
	return 6.0 * (1.0 + poisson) / (7.0 + 6.0 * poisson)


def tip_deflection(force: ArrayLike, young: float, poisson: float, radius: float, length: float) -> FloatArray:
	r"""Tip deflection :math:`\delta = \frac{F L^3}{3 E I} + \frac{F L}{k_s G A}`.

	Args:
	    force: :math:`F` (float or array).
	    young: :math:`E`.
	    poisson: :math:`\nu`.
	    radius: :math:`R`.
	    length: :math:`L`.

	Returns:
	    :math:`\delta` (same shape as ``force``).
	"""
	inertia = second_moment_of_area(radius)
	shear_modulus = young / (2.0 * (1.0 + poisson))
	area = math.pi * radius**2
	bending = length**3 / (3.0 * young * inertia)
	shear = length / (shear_coefficient(poisson) * shear_modulus * area)
	return numpy.asarray(force, dtype=numpy.float64) * (bending + shear)


def lateral_displacement(
	force: ArrayLike, young: float, poisson: float, radius: float, length: float, point: Sequence[float]
) -> FloatArray:
	r"""Anticlastic lateral displacement :math:`u_y = \frac{\nu F (L - z)}{E I} x y` at ``point``.

	Args:
	    force: :math:`F` (float or array).
	    young: :math:`E`.
	    poisson: :math:`\nu`.
	    radius: :math:`R`.
	    length: :math:`L`.
	    point: :math:`(x, y, z)`.

	Returns:
	    :math:`u_y` (same shape as ``force``).
	"""
	x, y, z = point
	curvature_per_force = (length - z) / (young * second_moment_of_area(radius))
	return numpy.asarray(force, dtype=numpy.float64) * poisson * curvature_per_force * x * y


def reference_curves(
	times: ArrayLike,
	forces: ArrayLike,
	young: float,
	poisson: float,
	radius: float,
	length: float,
	lateral_point: Sequence[float],
	noise: float = 0.0,
	seed: int = 0,
) -> Dict[str, FloatArray]:
	r"""Analytical :math:`(t_j, F_j, \delta_j, u_{y,j})`, optionally with a Gaussian noise.

	The noise of each curve has a standard deviation ``noise`` times its maximum magnitude.

	Args:
	    times: :math:`t_j`, strictly increasing.
	    forces: :math:`F(t_j)`.
	    young: Target :math:`E`.
	    poisson: Target :math:`\nu`.
	    radius: :math:`R`.
	    length: :math:`L`.
	    lateral_point: Point of :math:`u_y`.
	    noise: Relative noise level (0: exact curves).
	    seed: Seed of the noise.

	Returns:
	    Arrays by :data:`CSV_COLUMNS` name.

	Raises:
	    ValueError: Sizes differ or times not strictly increasing.
	"""
	t = numpy.asarray(times, dtype=numpy.float64)
	f = numpy.asarray(forces, dtype=numpy.float64)
	if t.shape != f.shape or t.ndim != 1:
		raise ValueError("times and forces must be 1D arrays of the same size.")
	if numpy.any(numpy.diff(t) <= 0.0):
		raise ValueError("times must be strictly increasing.")
	curves: Dict[str, FloatArray] = {
		"time": t,
		"force": f,
		"tip_deflection": tip_deflection(f, young, poisson, radius, length),
		"lateral_displacement": lateral_displacement(f, young, poisson, radius, length, lateral_point),
	}
	if noise > 0.0:
		generator = numpy.random.default_rng(seed)
		for name in ("tip_deflection", "lateral_displacement"):
			scale = noise * float(numpy.max(numpy.abs(curves[name])))
			curves[name] = curves[name] + generator.normal(0.0, scale, size=curves[name].shape)
	return curves


def write_reference_csv(path: Path, curves: Dict[str, FloatArray]) -> Path:
	r"""Write the curves as a CSV with the :data:`CSV_COLUMNS` header (:func:`fenicsoft.io.export_to_csv`).

	Args:
	    path: CSV file (folder created).
	    curves: Arrays by column name.

	Returns:
	    ``path``.
	"""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	rows = [[float(value) for value in row] for row in zip(*(curves[name] for name in CSV_COLUMNS))]
	export_to_csv(rows, str(path), header=list(CSV_COLUMNS))
	return path


def read_reference_csv(path: Path) -> Dict[str, FloatArray]:
	r"""Reference (or experimental) curves: :data:`CSV_COLUMNS` of a CSV (:func:`fenicsoft.io.read_csv_columns`).

	The loading history must start at :math:`t_0 = 0` (first step of the simulation) and increase strictly (one
	step per interval :math:`[t_j, t_{j+1}]`, interpolation in :math:`t`).

	Args:
	    path: CSV file (``#`` lines, e.g. of a real experiment, skipped).

	Returns:
	    Arrays by column name.

	Raises:
	    ValueError: A column is missing, :math:`t_0 \ne 0`, or the times are not strictly increasing.
	"""
	curves = read_csv_columns(path, CSV_COLUMNS)
	times = curves["time"]
	if times.size < 2 or times[0] != 0.0 or numpy.any(numpy.diff(times) <= 0.0):
		raise ValueError(f"{path}: the times must start at 0 and increase strictly (at least 2 rows).")
	return curves


def make_cost(reference: Mapping[str, FloatArray]) -> Callable[[Outputs], float]:
	r"""Objective :math:`J` (module docstring) of the outputs of a simulation.

	Args:
	    reference: Reference curves (:func:`read_reference_csv`).

	Returns:
	    ``cost(outputs) -> J``.
	"""

	def cost(simulated: Outputs) -> float:
		loaded = simulated["time"] > 0.0  # t = 0: unloaded state, zero misfit by construction
		times = simulated["time"][loaded]
		errors = [curve_rmse(times, simulated[name][loaded], reference["time"], reference[name]) for name in MEASURED]
		return combined_rmse(errors)

	return cost
