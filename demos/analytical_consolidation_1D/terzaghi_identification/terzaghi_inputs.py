r"""Inputs shared by the driver (``main.py``), the worker (``simulation.py``) and the reference (``reference.py``).

Everything is in SI: the user gives and reads :math:`E` (Pa) and :math:`k` (m²/(Pa.s)); the nondimensionalisation
is internal to the worker (``nondim_parameters`` recipe, scales of each evaluated :math:`(E, k)`).
"""

import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy
from numpy.typing import NDArray

from fenicsoft import integration
from fenicsoft.optimisation import ParameterUnit

project_root = str(Path(__file__).resolve().parents[3])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

import demos.analytical_consolidation_1D.nondim_parameters.main as nondim  # noqa: E402

#: Array of floats.
FloatArray = NDArray[numpy.float64]
#: Measured quantities: columns of the reference CSV and of the worker's ``measurements.csv``.
MEASURED = ("settlement", "pressure_bottom")
#: Display of the identified parameters in the summary (already SI: factor 1).
UNITS: Dict[str, ParameterUnit] = {
	"young": ParameterUnit(symbol="E", unit="Pa"),
	"conductivity": ParameterUnit(symbol="k", unit="m2/(Pa.s)"),
}


@dataclass(frozen=True)
class UserInputs:
	r"""Column, mesh, target material, measurement times and optimiser bounds, SI.

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of the simulation outputs.
	    length: :math:`L` (m), drainage length.
	    width: :math:`W` (m).
	    mesh_size: Element size (m): :math:`L/10`, P2/P1, enough for the measured curves (module docstring of
	        ``main.py``).
	    poisson: :math:`\nu`, known (not identified).
	    load_magnitude: :math:`p_0` (Pa), :math:`p_0/M \sim 10^{-4}`: small strains, as Terzaghi.
	    young_target: :math:`E^\star` (Pa) of the synthetic data.
	    conductivity_target: :math:`k^\star` (m²/(Pa.s)) of the synthetic data.
	    noise: Relative noise of the synthetic data (0: exact Terzaghi curves).
	    end_time: Last measurement time :math:`t_n` (s), :math:`\approx 2 t_0^\star` (:math:`T \approx 2`).
	    n_times: Number of measurement intervals :math:`n`.
	    increments_per_segment: Constant increments of each simulation step :math:`[t_j, t_{j+1}]` (backward Euler:
	        the time error dominates; 8 gives :math:`J = 4.7\cdot10^{-3}` at the target, 2 gives
	        :math:`1.9\cdot10^{-2}`).
	    sol_tol: Newton relative tolerances of :math:`(\hat{\mathbf u}, \hat p)`. Looser on :math:`\hat p` than in
	        ``nondim_parameters`` (:math:`10^{-10}`): a fast :math:`k` drains the column within the measurement
	        window, and a relative increment of a vanishing :math:`\hat p` stalls at round-off.
	    young_bounds: Bounds of :math:`E` (Pa): linear map, one decade at most.
	    conductivity_bounds: Bounds of :math:`k`: four decades, log map (``log_scale=True``).
	    young_initial: Initial guess of :math:`E` (Pa), :math:`3 E^\star`.
	    conductivity_initial: Initial guess of :math:`k`, :math:`k^\star/18`.
	"""

	project_prefix: Path = Path(__file__).resolve().parent / "outputs"
	stem_name: str = "terzaghi"
	length: float = 1.0e-4
	width: float = 1.0e-5
	mesh_size: float = 1.0e-5
	poisson: float = 0.4
	load_magnitude: float = 1.0
	young_target: float = 5.0e3
	conductivity_target: float = 1.8e-13
	noise: float = 0.0
	end_time: float = 10.0
	n_times: int = 10
	increments_per_segment: int = 8
	sol_tol: Tuple[float, float] = (1e-8, 1e-6)
	young_bounds: Tuple[float, float] = (1.0e3, 2.0e4)
	conductivity_bounds: Tuple[float, float] = (1.0e-15, 1.0e-11)
	young_initial: float = 1.5e4
	conductivity_initial: float = 1.0e-14

	@property
	def times(self) -> FloatArray:
		r"""Measurement times :math:`t_j = t_n (j/n)^2`, :math:`j = 0 \dots n` (s): dense early, as the curves."""
		return self.end_time * (numpy.arange(self.n_times + 1, dtype=numpy.float64) / self.n_times) ** 2

	def segments(self, times: FloatArray) -> Tuple[integration.Step, ...]:
		r"""One step per interval :math:`[t_j, t_{j+1}]`, ``increments_per_segment`` constant increments (s).

		Args:
		    times: :math:`t_j`, starting at 0, strictly increasing.

		Returns:
		    The steps, SI.
		"""
		steps = []
		for duration in numpy.diff(times):
			dt = float(duration) / self.increments_per_segment
			steps.append(integration.Step(duration=float(duration), init_dt=dt, min_dt=dt / 64.0, max_dt=dt))
		return tuple(steps)

	def model(self, young: float, conductivity: float, times: FloatArray) -> nondim.UserInputs:
		r"""Inputs of the ``nondim_parameters`` model at :math:`(E, k)`, coarse mesh, steps on ``times``.

		Its ``scales`` (:math:`L_0 = L`, :math:`\mu_0 = M(E)`, :math:`t_0 = L^2/(kM)`) follow the evaluated
		:math:`(E, k)`: every evaluation solves an :math:`\mathcal O(1)` problem.

		Args:
		    young: :math:`E` (Pa).
		    conductivity: :math:`k` (m²/(Pa.s)).
		    times: Measurement times :math:`t_j` (s).

		Returns:
		    The inputs of ``nondim_parameters/main.py``.
		"""
		return dataclasses.replace(
			nondim.UserInputs(),
			project_prefix=self.project_prefix,
			stem_name=self.stem_name,
			regenerate_mesh=True,
			length=self.length,
			width=self.width,
			min_char_length=self.mesh_size,
			max_char_length=self.mesh_size,
			load_magnitude=self.load_magnitude,
			young=young,
			poisson=self.poisson,
			hydraulic_conductivity=conductivity,
			sol_tol=self.sol_tol,
			steps=self.segments(times),
		)
