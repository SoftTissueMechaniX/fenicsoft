r"""Synthetic "experimental" curves (Terzaghi) and the misfit :math:`J` of a simulation.

Measured, at the times :math:`t_j` (s):

* the settlement :math:`u(t) = u_x(0, W/2, t)` of the loaded face,
* the pressure :math:`p_b(t) = p(L, W/2, t)` at the impermeable face.

Terzaghi (small strains, oedometric modulus :math:`M`, :math:`c_v = kM`, :math:`T = c_v t/L^2`):

.. math::
	u(t) = \frac{p_0 L}{M}\Big(1 - \sum_{m} \frac{2}{\lambda_m^2} e^{-\lambda_m^2 T}\Big), \qquad
	p_b(t) = p_0 \sum_m \frac{2}{\lambda_m} \sin\lambda_m\, e^{-\lambda_m^2 T}, \qquad
	\lambda_m = (2m - 1)\frac{\pi}{2}.

The final settlement fixes :math:`M` (hence :math:`E`, :math:`\nu` known), the time scale fixes :math:`c_v` (hence
:math:`k`): the pair :math:`(E, k)` is identifiable.

Misfit (each curve scaled by its peak, simulated curve read at the measurement times):

.. math::
	J = \sqrt{\tfrac12\big(\widehat{\mathrm{RMSE}}_u^2 + \widehat{\mathrm{RMSE}}_{p_b}^2\big)}, \qquad
	\widehat{\mathrm{RMSE}}_q = \frac{1}{\max_j |q^{ref}_j|}
	\sqrt{\frac1n \sum_{j \ge 1} \big(q(t_j) - q^{ref}_j\big)^2}.
"""

import sys
from pathlib import Path
from typing import Callable, Dict

import numpy
from terzaghi_inputs import MEASURED, FloatArray, UserInputs

from fenicsoft import materials
from fenicsoft.io import export_to_csv, read_csv_columns
from fenicsoft.optimisation import combined_rmse, rmse

project_root = str(Path(__file__).resolve().parents[3])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

from demos.analytical_consolidation_1D.terzaghi_analytics import TerzaghiCase  # noqa: E402

#: Columns of the reference CSV and of the worker's ``measurements.csv``, in order.
CSV_COLUMNS = ("time", *MEASURED)
#: Measurements of a run, written by the worker (SI).
MEASUREMENTS_FILE = "measurements.csv"


def terzaghi_case(inputs: UserInputs, young: float, conductivity: float) -> TerzaghiCase:
	r"""Terzaghi's solution at :math:`(E, k)`, :math:`M = E(1-\nu)/((1+\nu)(1-2\nu))`.

	Args:
	    inputs: Inputs (:math:`L`, :math:`p_0`, :math:`\nu`).
	    young: :math:`E` (Pa).
	    conductivity: :math:`k` (m²/(Pa.s)).

	Returns:
	    The analytical case.
	"""
	modulus = float(materials.get_longitudinal_modulus_young_poisson(young, inputs.poisson))
	return TerzaghiCase(inputs.length, inputs.load_magnitude, modulus, conductivity)


def reference_curves(
	inputs: UserInputs, young: float, conductivity: float, noise: float = 0.0, seed: int = 0
) -> Dict[str, FloatArray]:
	r"""Terzaghi curves at the measurement times, with an optional Gaussian noise.

	Args:
	    inputs: Inputs (times, geometry, load).
	    young: :math:`E` (Pa).
	    conductivity: :math:`k` (m²/(Pa.s)).
	    noise: Relative noise: standard deviation ``noise`` :math:`\times \max_j |q_j|` (0: exact).
	    seed: Seed of the noise.

	Returns:
	    Arrays by :data:`CSV_COLUMNS` name.
	"""
	case = terzaghi_case(inputs, young, conductivity)
	times = inputs.times
	curves: Dict[str, FloatArray] = {
		"time": times,
		"settlement": case.settlement(times),
		"pressure_bottom": numpy.array([case.pressure([inputs.length], t)[0] for t in times]),
	}
	if noise > 0.0:
		generator = numpy.random.default_rng(seed)
		for name in MEASURED:
			scale = noise * float(numpy.max(numpy.abs(curves[name])))
			curves[name] = curves[name] + generator.normal(0.0, scale, size=times.shape)
	return curves


def write_curves(path: Path, curves: Dict[str, FloatArray]) -> Path:
	r"""Write the curves as a CSV with the :data:`CSV_COLUMNS` header.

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


def read_curves(path: Path) -> Dict[str, FloatArray]:
	r"""Curves of a CSV (reference or ``measurements.csv``): :data:`CSV_COLUMNS`, times from 0, increasing.

	Args:
	    path: CSV file (``#`` lines skipped).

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


def make_cost(reference: Dict[str, FloatArray]) -> Callable[[Path], float]:
	r"""Objective :math:`J` (module docstring) of a run folder, from its ``results/measurements.csv``.

	The simulated curve is linearly interpolated at :math:`t_j` (exact: the simulation steps end at :math:`t_j`);
	:math:`t_0 = 0` (imposed state) is left out.

	Args:
	    reference: Reference curves (:func:`read_curves`).

	Returns:
	    ``cost(run_dir) -> J``.
	"""
	times = reference["time"][1:]

	def cost(run_dir: Path) -> float:
		simulated = read_curves(run_dir / "results" / MEASUREMENTS_FILE)
		errors = []
		for name in MEASURED:
			q_ref = reference[name][1:]
			q_sim = numpy.interp(times, simulated["time"], simulated[name])
			errors.append(rmse(q_sim, q_ref) / float(numpy.max(numpy.abs(q_ref))))
		return combined_rmse(errors)

	return cost
