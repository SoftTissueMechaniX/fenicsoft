r"""Inputs shared by the driver (``main.py``) and the simulation worker (``simulation.py``).

Units of the simulation: mm, N, MPa (N/mm²), s. The summary of the identification is written in SI
(:data:`SI_FACTORS`).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

#: Factor bringing each identified parameter from the simulation units to SI: :math:`E` MPa -> Pa, :math:`\nu` (-).
SI_FACTORS: Dict[str, float] = {"young": 1.0e6, "poisson": 1.0}
#: SI unit of each identified parameter.
SI_UNITS: Dict[str, str] = {"young": "Pa", "poisson": "-"}
#: Symbol of each identified parameter (console summary).
SYMBOLS: Dict[str, str] = {"young": "E", "poisson": "nu"}


@dataclass(frozen=True)
class UserInputs:
	r"""Geometry, mesh, target material, loading, measurement points, solver and optimiser settings.

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of the simulation outputs.
	    stem_mesh_name: Base name of the mesh files.
	    radius: :math:`R`.
	    length: :math:`L` (axis :math:`z`).
	    mesh_min_size: Minimal mesh size.
	    mesh_max_size: Maximal mesh size.
	    displacement_degree: Degree of :math:`\mathbf u` (P2: accurate in bending on a coarse mesh).
	    quadrature_degree: Quadrature degree.
	    young_target: :math:`E^\star` of the synthetic data.
	    poisson_target: :math:`\nu^\star` of the synthetic data.
	    force_max: Final end force :math:`F_{max}` (tip deflection :math:`\approx L/100`: small strains).
	    n_load_points: Number of points :math:`(t_j, F_j)` of the reference curve, :math:`t_j \in [0, 1]`.
	    noise: Relative noise of the synthetic data (0: exact analytical curves).
	    increments_per_segment: Time increments of each simulation step :math:`[t_j, t_{j+1}]` (> 1: simulated
	        points between two reference points, compared through interpolation).
	    lateral_point_ratio: :math:`a/R` of the :math:`u_y` point :math:`(a, a, L/2)`; :math:`\sqrt 2 a < R`: the
	        point is inside the mesh (exact point evaluation under MPI, no extrapolation).
	    young_bounds: Bounds of :math:`E`.
	    poisson_bounds: Bounds of :math:`\nu`.
	    young_initial: Initial guess of :math:`E`.
	    poisson_initial: Initial guess of :math:`\nu`.
	    solver_parameters: ``dolfin_mech`` Newton parameters.
	    integrator_parameters: ``dolfin_mech`` time-integrator parameters.
	"""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "cylinder_bending"
	stem_mesh_name: str = "cylinder_mesh"

	radius: float = 1.0
	length: float = 10.0
	mesh_min_size: float = 0.25
	mesh_max_size: float = 0.4
	displacement_degree: int = 2
	quadrature_degree: int = 4

	young_target: float = 1.0
	poisson_target: float = 0.3
	force_max: float = 2.0e-4
	n_load_points: int = 6
	noise: float = 0.0
	increments_per_segment: int = 2
	lateral_point_ratio: float = 0.6

	young_bounds: Tuple[float, float] = (0.2, 5.0)
	poisson_bounds: Tuple[float, float] = (0.0, 0.49)
	young_initial: float = 2.0
	poisson_initial: float = 0.1

	solver_parameters: Dict[str, Any] = field(default_factory=lambda: {"sol_tol": [1e-8], "n_iter_max": 16})
	integrator_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 8,
			"accel_coeff": 1.5,
			"decel_coeff": 2.0,
		}
	)

	@property
	def tip_point(self) -> Tuple[float, float, float]:
		r"""Point of :math:`\delta = u_x`: centre of the loaded end, :math:`(0, 0, L)`."""
		return (0.0, 0.0, self.length)

	@property
	def lateral_point(self) -> Tuple[float, float, float]:
		r"""Point of :math:`u_y`: :math:`(a, a, L/2)`, :math:`a` = ``lateral_point_ratio`` :math:`R`."""
		a = self.lateral_point_ratio * self.radius
		return (a, a, 0.5 * self.length)
