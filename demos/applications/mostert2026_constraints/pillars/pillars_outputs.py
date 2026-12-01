r"""Microtissue between pillars: fields (FOIs) and quantities (QOIs) of interest, all in SI.

The solve is dimensionless (``pillars_scaling``); every output is multiplied back by its scale, so the
XDMF fields and the QOI file are in SI. The Hill fields are meaningful in the gel only (``gel_indicator``).

Fields (XDMF)
-------------
* point data: ``displacement_si``, ``pressure_si`` (scaled copies of the unknowns); with ``cell_transport``, the
  CG subsols ``cell_fraction`` and ``substrate_smoothed``;
* cell data: ``jacobian``, ``fluid_fraction`` (:math:`\chi_{gel}\phi_\ell`, 0 in the pillars),
  ``permeability_ratio``, ``theta``, ``phi`` (DG0 subsols with ``remodelling``, else FOIs), ``cell_fraction``
  (FOI without ``cell_transport``), ``eps_a`` (subsol),
  ``theta_deg``/``phi_deg`` (canonical, upper hemisphere), ``theta_wrapped_deg`` (in-plane axis, period 180),
  ``tilt_xy_deg`` (0: fibre in the :math:`xy` plane), ``angle_x_deg`` (0: along :math:`x`),
  with ``_current`` variants for :math:`\mathbf f = \mathbf F\mathbf f_0/\|\mathbf F\mathbf f_0\|`; stretches
  ``lambda_*``, tensions ``tension_*``, ``fibre``, ``fibre_initial``, ``fibre_current``, ``cell_cauchy``,
  ``total_cauchy`` (gel or pillar law), ``gel_indicator`` (1 in the gel).

QOIs (``.dat``)
---------------
``time_si``, ``cellular_activation``, probes on the core patch (``top_center_disp_z``, ``front_center_disp_y``,
``center_pressure``), averages over the gel ``mean_*``, order parameters ``order_x``, ``order_z``
(:math:`\langle\frac32 f_i^2-\frac12\rangle`: 1 aligned, 0 isotropic, :math:`-\frac12` orthogonal) and
``mean_tilt_xy_deg``.

Pillar deflections (Mostert et al. 2026, Fig. S5A): the pillar bases are clamped, so the displacement of a lid top is
the deflection of its pillar. Each lid top (:func:`tag_pillar_lids`, found from the facet tags, one per pillar) gives
``pillar_<corner|center>_x<X>_y<Y>_ux`` and ``_uy``, the mean in-plane displacement over that lid top (m; ``X, Y``:
reference centre in um). ``deflection_corner`` and ``deflection_center`` are the group means of the inward component
:math:`\mathbf u\cdot\mathbf n` (m), :math:`\mathbf n` the arrows of Fig. S5A: towards the tissue centre along the
diagonal for the four corner pillars, normal to their edge for the eight other ("center") pillars. The magnitude
:math:`\|\mathbf u_{xy}\|`, the measured quantity, is computed from ``_ux, _uy`` by ``pillars_post_processing``. Stage B
keeps the four core pillars ("center" pillars).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Tuple

import dolfin
import dolfin_mech
import numpy as np
from numpy.typing import NDArray

import fenicsoft.materials.orientation.spherical as spherical_mod
from fenicsoft.materials import saturated_mixture
from fenicsoft.materials.cell.active.hill import law as hill_law
from fenicsoft.materials.orientation import display, generic
from fenicsoft.operators.cell import ContractileEvolution

if TYPE_CHECKING:
	from mostert2026_constraints.pillars.pillars_biaxial import UserInputs

_E_X = dolfin.Constant((1.0, 0.0, 0.0))
_E_Z = dolfin.Constant((0.0, 0.0, 1.0))
_LINK_DISTANCE = 20e-6
"""Two lid-top facet midpoints closer than this (m) belong to the same pillar: far above the lid mesh size
(:math:`t_l/2` = 5 um), far below the gap between two lids (pillar spacing :math:`- 2 r_l` ~ 90 um)."""


@dataclass(frozen=True)
class PillarLid:
	"""One pillar, seen from its lid top.

	Attributes:
	    name: ``pillar_<corner|center>_x<X>_y<Y>``, reference centre in um.
	    tag: Its value in the lid facet function.
	    center: Reference centre of the lid top (m).
	    corner: Corner pillar of the full tissue (else "center" pillar of Mostert et al.).
	    inward: Unit in-plane direction of the expected deflection (diagonal or edge normal, towards the tissue).
	"""

	name: str
	tag: int
	center: Tuple[float, float]
	corner: bool
	inward: Tuple[float, float]


def _connected_components(points: NDArray[np.float64], link: float) -> NDArray[np.int64]:
	"""Label of each point, points closer than ``link`` connected (grid hashing, union-find)."""
	parent = list(range(len(points)))

	def find(i: int) -> int:
		while parent[i] != i:
			parent[i] = parent[parent[i]]
			i = parent[i]
		return i

	cells: Dict[Tuple[int, int], List[int]] = {}
	keys = np.floor(points / link).astype(int)
	for i, (kx, ky) in enumerate(keys):
		for dx in (-1, 0, 1):
			for dy in (-1, 0, 1):
				for j in cells.get((kx + dx, ky + dy), ()):
					if np.hypot(*(points[i] - points[j])) < link:
						parent[find(i)] = find(j)
		cells.setdefault((int(kx), int(ky)), []).append(i)
	roots = [find(i) for i in range(len(points))]
	_, labels = np.unique(roots, return_inverse=True)
	return labels


def tag_pillar_lids(
	mesh: dolfin.Mesh, boundaries_mf: dolfin.MeshFunction, lid_markers: Iterable[int], user_inputs: UserInputs
) -> Tuple[dolfin.MeshFunction, List[PillarLid]]:
	"""One facet tag per pillar lid top (the mesh tags group them by patch), same on every rank.

	Args:
	    mesh: Mesh, in :math:`L_0` units.
	    boundaries_mf: Facet tags.
	    lid_markers: Tags of the lid tops (``PILLAR_LID_TOP_*``).
	    user_inputs: Configuration (``scales``, tissue dimensions, ``pillar_edge_margin``).

	Returns:
	    Facet function (0 elsewhere, ``PillarLid.tag`` on each lid top) and the pillars, sorted by (x, y).
	"""
	s = user_inputs.scales
	comm = mesh.mpi_comm()
	local = np.flatnonzero(np.isin(boundaries_mf.array(), [int(m) for m in lid_markers]))
	xy_local = np.array([[dolfin.Facet(mesh, int(i)).midpoint()[k] for k in (0, 1)] for i in local]).reshape(-1, 2)
	chunks = comm.allgather(xy_local * s.length)  # SI
	offset = sum(len(c) for c in chunks[: comm.rank])
	points = np.concatenate(chunks) if chunks else np.zeros((0, 2))

	lid_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
	if len(points) == 0:
		return lid_mf, []
	labels = _connected_components(points, _LINK_DISTANCE)
	centers = [
		0.5 * (points[labels == k].min(axis=0) + points[labels == k].max(axis=0)) for k in range(labels.max() + 1)
	]
	order = sorted(range(len(centers)), key=lambda k: (round(centers[k][0] * 1e6), round(centers[k][1] * 1e6)))
	tag_of = {k: n + 1 for n, k in enumerate(order)}

	length_x = 2.0 * user_inputs.side_length_x + user_inputs.core_length_x
	width_y = user_inputs.width_y
	near = user_inputs.pillar_edge_margin + user_inputs.pillar_lid_radius
	lids: List[PillarLid] = []
	for k in order:
		x, y = (float(c) for c in centers[k])
		sx = (1.0 if x < length_x / 2.0 else -1.0) if min(x, length_x - x) < near else 0.0
		sy = (1.0 if y < width_y / 2.0 else -1.0) if min(y, width_y - y) < near else 0.0
		norm = float(np.hypot(sx, sy)) or 1.0
		lids.append(
			PillarLid(
				name=f"pillar_{'corner' if sx and sy else 'center'}_x{x * 1e6:.0f}_y{y * 1e6:.0f}",
				tag=tag_of[k],
				center=(x, y),
				corner=bool(sx and sy),
				inward=(sx / norm, sy / norm),
			)
		)
	values = lid_mf.array()
	values[local] = [tag_of[int(k)] for k in labels[offset : offset + len(local)]]
	return lid_mf, lids


def add_outputs(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	hill_material: hill_law.Constitutive,
	contractile: ContractileEvolution,
	gel_dx: dolfin.Measure,
	solid_cauchy: Any,
	gel_indicator: dolfin.Function,
	boundaries_mf: dolfin.MeshFunction,
	lid_markers: Iterable[int],
) -> None:
	r"""Register the FOIs and QOIs of the module docstring, all in SI.

	:math:`\mathbf u = L_0\hat{\mathbf u}` and :math:`p = \mu_0\hat p` are scaled copies of the unknowns,
	on their CG spaces (point data, no projection); the other fields are cell-wise
	(``local_solver``) projections on the DG FOI spaces (cell data).

	Args:
	    problem: Problem.
	    user_inputs: Configuration (``scales``, ``probes``).
	    hill_material: Hill law.
	    contractile: :math:`R_a` operator (provides :math:`T_0` and :math:`T_{CE}`).
	    gel_dx: Gel measure of the averages.
	    solid_cauchy: Dimensionless solid Cauchy stress (gel law in the gel, pillar law in the pillars).
	    gel_indicator: :math:`\chi_{gel}` (DG0), also masks ``fluid_fraction``.
	    boundaries_mf: Facet tags (lid tops, for the pillar deflections).
	    lid_markers: Tags of the lid tops.
	"""
	kin = problem.kinematics
	s = user_inputs.scales
	pressure = s.redimensionalize_stress(problem.pl_subsol.subfunc)
	f0 = spherical_mod.f0_from_theta_phi(problem.theta_func, problem.phi_func)
	f0_initial = spherical_mod.f0_from_theta_phi(problem.theta_initial, problem.phi_initial)
	fibre = display.current_direction(kin, f0)
	theta_deg, phi_deg = spherical_mod.canonical_theta_phi_degrees(problem.theta_func, problem.phi_func)

	def foi(name: str, expr: Any, fs: Any) -> None:
		# DG FOI spaces: cell-by-cell projection (cached local factorizations), not a global solve.
		problem.add_foi(name=name, expr=expr, fs=fs, update_type="local_solver")

	def scaled_copy(name: str, source: dolfin.Function, factor: float) -> None:
		# factor * source on the source's own space: exact, a vector scaling instead of a global L2 projection.
		copy = problem.add_foi(name=name, expr=source, fs=source.function_space(), update_type="interpolate")

		def update() -> None:
			copy.func.vector()[:] = factor * source.vector().get_local()

		copy.update = update

	# 1. Unknowns in SI, on their own (CG) spaces.
	scaled_copy("displacement_si", problem.displacement_subsol.func, s.length)
	scaled_copy("pressure_si", problem.pl_subsol.func, s.stress)

	# 2. Scalars, cell data.
	scalar_fois: Dict[str, Any] = {
		"jacobian": kin.J,
		"cell_fraction": problem.phic_func,
		"fluid_fraction": gel_indicator * saturated_mixture.eulerian_porosity(kin.J, problem.phi_s0, problem.phic_func),
		"permeability_ratio": problem.permeability.ratio,
		"theta": problem.theta_func,
		"phi": problem.phi_func,
		"theta_deg": theta_deg,
		"phi_deg": phi_deg,
		"theta_wrapped_deg": spherical_mod.wrapped_theta_degrees(problem.theta_func),
		"tilt_xy_deg": display.tilt_degrees(f0, _E_Z),
		"tilt_xy_current_deg": display.tilt_degrees(fibre, _E_Z),
		"angle_x_deg": generic.fiber_reorientation_angle(f0, _E_X, in_degrees=True),
		"angle_x_current_deg": generic.fiber_reorientation_angle(fibre, _E_X, in_degrees=True),
		"lambda_fibre": dolfin.sqrt(hill_material.inv4),
		"lambda_a": hill_material.lmbda_a,
		"lambda_e": dolfin.sqrt(hill_material.inv4e),
		"tension_see": s.redimensionalize_stress(hill_material.tension_see),
		"tension_pee": s.redimensionalize_stress(hill_material.tension_pee),
		"tension_ce": s.redimensionalize_stress(contractile.tension_ce),
		"tension_isometric": s.redimensionalize_stress(contractile.isometric_tension),
	}
	subsol_names = {subsol.name for subsol in problem.subsols}
	for name, expr in scalar_fois.items():
		if name not in subsol_names:  # theta, phi, cell_fraction: the subsol itself is written
			foi(name, expr, problem.sfoi_fs)

	# 3. Vectors and tensors, cell data.
	foi("fibre", f0, problem.vfoi_fs)
	foi("fibre_initial", f0_initial, problem.vfoi_fs)
	foi("fibre_current", fibre, problem.vfoi_fs)
	foi("cell_cauchy", s.redimensionalize_stress(hill_material.cauchy), problem.mfoi_fs)
	foi("total_cauchy", s.redimensionalize_stress(solid_cauchy) - pressure * kin.I, problem.mfoi_fs)
	foi("gel_indicator", gel_indicator, problem.sfoi_fs)

	# QOIs. Point probes in mesh coordinates.
	probes = {k: [s.nondimensionalize_length(c) for c in v] for k, v in user_inputs.probes.items()}
	# No set_allow_extrapolation: under MPI every rank would then return a value and the QOI averages them.

	def _time_si(_: Any) -> float:
		return s.redimensionalize_time(hill_material.current_time)

	def _activation(_: Any) -> float:
		return hill_material.current_activation

	problem.add_qoi(name="time_si", expr=_time_si, point=probes["center"], update_type="direct")
	problem.add_qoi(name="cellular_activation", expr=_activation, point=probes["center"], update_type="direct")
	problem.add_qoi(
		name="top_center_disp_z",
		expr=s.redimensionalize_length(problem.displacement_subsol.func[2]),
		point=probes["top"],
		update_type="direct",
	)
	problem.add_qoi(
		name="front_center_disp_y",
		expr=s.redimensionalize_length(problem.displacement_subsol.func[1]),
		point=probes["front"],
		update_type="direct",
	)
	problem.add_qoi(
		name="center_pressure",
		expr=s.redimensionalize_stress(problem.pl_subsol.func),
		point=probes["center"],
		update_type="direct",
	)

	# Gel averages: dolfin_mech assembles expr and divides by norm (gel volume, scale-free ratio).
	volume = dolfin.assemble(dolfin.Constant(1.0) * gel_dx)
	averages: Dict[str, Any] = {
		"mean_lambda_a": hill_material.lmbda_a,
		"mean_tension_see": s.redimensionalize_stress(hill_material.tension_see),
		"mean_tension_isometric": s.redimensionalize_stress(contractile.isometric_tension),
		"mean_jacobian": kin.J,
		"mean_permeability_ratio": problem.permeability.ratio,
		"order_x": display.order_parameter(fibre, _E_X),
		"order_z": display.order_parameter(fibre, _E_Z),
		"mean_tilt_xy_deg": display.tilt_degrees(fibre, _E_Z),
	}
	for name, expr in averages.items():
		problem.add_qoi(name=name, expr=expr * gel_dx, norm=volume, update_type="assembly")

	# Pillar deflections: mean displacement of each lid top (module docstring).
	mesh = boundaries_mf.mesh()
	lid_mf, lids = tag_pillar_lids(mesh, boundaries_mf, lid_markers, user_inputs)
	lid_ds = dolfin.Measure("ds", domain=mesh, subdomain_data=lid_mf)
	u_si = s.redimensionalize_length(problem.displacement_subsol.func)
	areas = {lid.tag: dolfin.assemble(dolfin.Constant(1.0) * lid_ds(lid.tag)) for lid in lids}
	for lid in lids:
		for axis, component in (("ux", 0), ("uy", 1)):
			problem.add_qoi(
				name=f"{lid.name}_{axis}",
				expr=u_si[component] * lid_ds(lid.tag),
				norm=areas[lid.tag],
				update_type="assembly",
			)
	for group, members in (("corner", [m for m in lids if m.corner]), ("center", [m for m in lids if not m.corner])):
		if members:
			form = sum(
				dolfin.dot(u_si, dolfin.Constant((*m.inward, 0.0))) / (len(members) * areas[m.tag]) * lid_ds(m.tag)
				for m in members
			)
			problem.add_qoi(name=f"deflection_{group}", expr=form, norm=1.0, update_type="assembly")
	if dolfin.MPI.rank(mesh.mpi_comm()) == 0:
		logging.getLogger(__name__).info(f"{len(lids)} pillar lids: " + ", ".join(m.name for m in lids))
