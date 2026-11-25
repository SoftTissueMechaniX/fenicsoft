r"""Shared helpers of the article figures of the f_max sweep (tension-only PEE).

Every ``fig_*.py`` script of this folder builds one figure of the article directly from the case folders of the
sweep (``$SWEEP_DIR/{pillars,cylinder_free,cylinder_held}/fmax_NNNkPa``, written by ``../launch_sweep.sh``;
default ``../outputs_sweep``): no data is copied.
Quantities that need a pass over the large HDF5 result files are cached in ``cache/<name>.npz`` (delete a file, or
pass ``--refresh`` to a script, to rebuild it). Figures go to ``out/<name>.pdf`` and ``out/<name>.png``.

Cases (``RUNS``):

* ``free``: free-floating disc (``cylinder_free``), 96 h;
* ``held``: the same disc cast in a rigid, impermeable well (``cylinder_held``), 96 h;
* ``pillars_A``: microtissue on twelve pillars, stage A, 48 h;
* ``pillars_B``: core patch on four pillars after the release, stage B, 48 h (times counted from the release).
"""

from __future__ import annotations

import os
import re
import sys
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, TypeAlias, cast

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import warnings

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

if TYPE_CHECKING:  # annotations only: matplotlib, h5py and pyvista are imported where they are used
	import h5py
	from matplotlib.axes import Axes
	from matplotlib.colorbar import Colorbar
	from matplotlib.colors import Colormap, Normalize
	from matplotlib.figure import Figure

Array: TypeAlias = NDArray[Any]
"""Array of the result files (float or integer, any shape)."""
HERE = Path(__file__).resolve().parent
SWEEP = Path(os.environ.get("SWEEP_DIR", HERE.parent / "outputs_sweep"))
"""Sweep folder (``launch_sweep.sh``: ``SWEEP_DIR``)."""
OUT = HERE / "out"
CACHE = HERE / "cache"
OUT.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

FMAX_KPA: Tuple[int, ...] = (40, 60, 80, 100, 120, 140, 160)
"""Levels of the sweep (kPa)."""
FMAX_REF = 80
"""Reference level (kPa): closest to the three deflections of Mostert et al. 2026 (Fig. S5A), see fig_fmax_sweep."""
T48 = 48 * 3600.0
"""Duration of one stage (s)."""

RUNS: Dict[str, Tuple[str, str, str]] = {
	"free": ("cylinder_free", "outputs_hill_cylinder_free/results", "hill_cylinder_free"),
	"held": ("cylinder_held", "outputs_hill_cylinder_held/results", "hill_cylinder_held"),
	"pillars_A": ("pillars", "outputs_pillars_biaxial/results", "pillars_biaxial"),
	"pillars_B": ("pillars", "outputs_pillars_uniaxial_release/results", "pillars_uniaxial_release"),
}
"""Case -> (geometry folder, results folder, file stem)."""

# Experimental values, Mostert et al. 2026 (non-beating cFB microtissues)
DEFLECTION_TARGETS: Dict[str, Tuple[float, float, float]] = {
	"A_corner": (23.0, 20.0, 26.0),
	"A_center": (18.0, 12.0, 26.0),
	"B_center": (23.0, 10.0, 38.0),
}
"""Pillar deflection (um), mean and SD band: corner and edge pillars at day 2 (end of stage A), core pillars at
day 4 (48 h after the release). Fig. S5A of Mostert et al. 2026."""
AI_CELLS = {"A": (0.02, 0.08), "B": (0.48, 0.09)}
"""In-plane anisotropy index of the cells (mean, SD): biaxial tissues, and 48 h after the release."""
AI_COLLAGEN = {"A": (0.03, 0.08), "B": (0.34, 0.08)}
"""Same for the collagen."""

ROI_HALF_SIDE = 65e-6
"""Half side of the central region of interest (m), as Mostert et al."""
PHI_S0 = 0.25
"""Initial collagen fraction (case parameters, identical in every run)."""

# ---------------------------------------------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------------------------------------------
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d8d7d2"
CASE_COLORS = {"free": "#de2d26", "held": "#08519c", "pillars": "#737373"}
"""One colour per boundary condition, ordered by the constraint: free (red), pillars (grey), held (blue)."""
CASE_LABELS = {"free": "free disc", "held": "held disc", "pillars": "pillars"}


def setup_style() -> None:
	"""Matplotlib defaults shared by all figures (Agg backend, small fonts for a two-column journal)."""
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	plt.rcParams.update(
		{
			"font.family": "DejaVu Sans",
			"font.size": 7.5,
			"axes.titlesize": 7.5,
			"axes.labelsize": 7.5,
			"legend.fontsize": 6.5,
			"xtick.labelsize": 6.5,
			"ytick.labelsize": 6.5,
			"axes.spines.top": False,
			"axes.spines.right": False,
			"axes.edgecolor": MUTED,
			"axes.labelcolor": INK,
			"xtick.color": INK,
			"ytick.color": INK,
			"axes.linewidth": 0.6,
			"lines.linewidth": 1.3,
			"legend.frameon": False,
			"savefig.dpi": 300,
			"pdf.fonttype": 42,
		}
	)


BLUE_RED = ["#08519c", "#3182bd", "#6baed6", "#8c8c8c", "#fb6a4a", "#de2d26", "#a50f15"]
"""Blue-grey-red palette of the ordered series (f_max, times, widths), colour-blind distinguishable (blue vs red),
with a mid-grey centre that stays visible on white."""


def blue_red(n: int):
	"""``n`` colours along :data:`BLUE_RED` (blue = first/smallest, red = last/largest)."""
	from matplotlib.colors import LinearSegmentedColormap

	cmap = LinearSegmentedColormap.from_list("blue_red", BLUE_RED)
	return [cmap(k / max(n - 1, 1)) for k in range(n)]


def fmax_colors() -> Dict[int, Tuple[float, float, float, float]]:
	"""One colour per f_max, blue (40 kPa) to red (160 kPa)."""
	return dict(zip(FMAX_KPA, blue_red(len(FMAX_KPA))))


def fmax_colorbar(fig: Figure, ax: Axes, label: str = r"$f_{\max}$ (kPa)", **kwargs: Any) -> Colorbar:
	"""Discrete colour bar of the f_max levels."""
	import matplotlib.pyplot as plt
	from matplotlib.colors import BoundaryNorm, ListedColormap

	colors = fmax_colors()
	cmap = ListedColormap([colors[f] for f in FMAX_KPA])
	bounds = np.arange(len(FMAX_KPA) + 1) - 0.5
	bar = fig.colorbar(plt.cm.ScalarMappable(norm=BoundaryNorm(bounds, cmap.N), cmap=cmap), ax=ax, **kwargs)
	bar.set_ticks(range(len(FMAX_KPA)))
	bar.set_ticklabels([str(f) for f in FMAX_KPA])
	bar.set_label(label)
	set_outline_width(bar, 0.4)
	return bar


def set_outline_width(bar: Colorbar, width: float) -> None:
	"""Line width of the frame of a colour bar (its ``outline`` is a Spine; the stubs type it as a mapping)."""
	cast(Any, bar.outline).set_linewidth(width)


def panel_label(ax: Axes, letter: str, x: float = -0.22, y: float = 1.04) -> None:
	"""Bold panel letter at the top left of ``ax``."""
	ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")


def save(fig: Figure, name: str) -> None:
	"""Write ``out/<name>.pdf`` and ``out/<name>.png``."""
	for ext in ("pdf", "png"):
		fig.savefig(str(OUT / f"{name}.{ext}"), bbox_inches="tight")
	print(f"written {OUT / name}.pdf/.png")


# ---------------------------------------------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------------------------------------------
def case_dir(case: str, fmax: int) -> Path:
	"""Folder of one case of the sweep."""
	return SWEEP / RUNS[case][0] / f"fmax_{fmax:03d}kPa"


def results_path(case: str, fmax: int, suffix: str) -> Path:
	"""``<case folder>/<results folder>/<stem><suffix>``."""
	_, folder, stem = RUNS[case]
	return case_dir(case, fmax) / folder / f"{stem}{suffix}"


def read_dat(case: str, fmax: int) -> Dict[str, Array]:
	"""QOI time series written by the demo (``.dat``): column name -> array (SI)."""
	path = results_path(case, fmax, ".dat")
	names = path.read_text().splitlines()[0].lstrip("#").split()
	data = np.atleast_2d(np.loadtxt(path))
	return {name: data[:, i] for i, name in enumerate(names)}


def at_time(series: Dict[str, Array], key: str, time_s: float) -> float:
	"""Value of ``key`` at the last stored time not after ``time_s`` (+1 s)."""
	t = series["time_si"]
	i = max(int(np.searchsorted(t, time_s + 1.0) - 1), 0)
	return float(series[key][i])


def cached(name: str, build: Callable[[], Dict[str, Array]]) -> Dict[str, Array]:
	"""Load ``cache/<name>.npz`` or build it with ``build()`` (``--refresh`` on the command line rebuilds)."""
	path = CACHE / f"{name}.npz"
	if path.exists() and "--refresh" not in sys.argv:
		with np.load(path, allow_pickle=False) as data:
			return {k: data[k] for k in data.files}
	print(f"building cache/{name}.npz ...")
	out = build()
	savez = cast(Callable[..., None], np.savez_compressed)  # arrays passed by name (kwargs)
	savez(path, **out)
	return out


def _first_group(pattern: str, text: str) -> str:
	"""First group of the first match of ``pattern`` in ``text``.

	Raises:
	    ValueError: No match (unexpected XDMF layout).
	"""
	match = re.search(pattern, text, re.S)
	if match is None:
		raise ValueError(f"Pattern {pattern!r} not found in the XDMF.")
	return match.group(1)


class Results:
	"""Lazy reader of the main XDMF/HDF5 pair of a run (fenicsoft demo output, ``xdmf_si_only``)."""

	def __init__(self, case: str, fmax: int) -> None:
		"""Parse the XDMF of ``case`` at ``fmax`` (kPa): time stamps and HDF5 dataset paths of every frame."""
		self.case, self.fmax = case, fmax
		self.xdmf = results_path(case, fmax, ".xdmf")
		text = self.xdmf.read_text()
		self.frames: List[Tuple[float, Dict[str, str]]] = []
		for grid in re.findall(r'<Grid Name="mesh" GridType="Uniform">(.*?)</Grid>', text, re.S):
			time = float(_first_group(r'<Time Value="([^"]+)"', grid))
			paths: Dict[str, str] = dict(re.findall(r'<Attribute Name="([^"]+)".*?h5:([^<]+)</DataItem>', grid, re.S))
			paths["topology"] = _first_group(r"h5:([^<]+/topology)", grid)
			paths["geometry"] = _first_group(r"h5:([^<]+/geometry)", grid)
			self.frames.append((time, paths))
		self.times = np.array([t for t, _ in self.frames])

	@cached_property
	def h5(self) -> h5py.File:
		"""HDF5 file of the run, opened read-only on first use."""
		import h5py

		return h5py.File(self.xdmf.with_suffix(".h5"), "r")

	def dataset(self, path: str) -> Array:
		"""Whole HDF5 dataset ``path`` as an array."""
		return np.asarray(cast(Any, self.h5[path])[()])

	def frame(self, time_s: float) -> int:
		"""Index of the stored frame closest to ``time_s``."""
		return int(np.argmin(np.abs(self.times - time_s)))

	def field(self, name: str, i: int) -> Array:
		"""Field ``name`` of frame ``i`` (cell or node values; scalars squeezed)."""
		data = self.dataset(self.frames[i][1][name])
		return data[:, 0] if data.ndim == 2 and data.shape[1] == 1 else data

	@cached_property
	def points(self) -> Array:
		"""Reference coordinates of the vertices (m)."""
		return self.dataset(self.frames[0][1]["geometry"])

	@cached_property
	def cells(self) -> Array:
		"""Tetrahedra (vertex indices)."""
		return self.dataset(self.frames[0][1]["topology"]).astype(np.int64)

	@cached_property
	def volumes(self) -> Array:
		"""Reference volume of every tetrahedron (m^3)."""
		x = self.points[self.cells]
		e = x[:, 1:] - x[:, :1]
		return np.abs(np.einsum("ij,ij->i", e[:, 0], np.cross(e[:, 1], e[:, 2]))) / 6.0

	@cached_property
	def centroids(self) -> Array:
		"""Reference centroids of the tetrahedra (m)."""
		return self.points[self.cells].mean(axis=1)

	@cached_property
	def gel(self) -> Array:
		"""Boolean mask of the gel cells (all cells for the discs)."""
		for _, paths in self.frames:
			if "gel_indicator" in paths:
				return self.dataset(paths["gel_indicator"])[:, 0] > 0.5
		return np.ones(len(self.cells), dtype=bool)

	@cached_property
	def centre_xy(self) -> Array:
		"""Centre of the gel footprint (m)."""
		x = self.points[self.cells[self.gel]].reshape(-1, 3)
		return 0.5 * (x[:, :2].min(axis=0) + x[:, :2].max(axis=0))

	@cached_property
	def roi(self) -> Array:
		"""Mask of the gel cells of the central 130 x 130 um region of interest (whole thickness)."""
		d = np.abs(self.centroids[:, :2] - self.centre_xy)
		return self.gel & np.all(d <= ROI_HALF_SIDE, axis=1)

	def cell_mean_of_nodal(self, values: Array) -> Array:
		"""Cell average of a P1 nodal field (exact for a linear field on a tetrahedron)."""
		return values[self.cells].mean(axis=1)

	def deformation_gradient(self, i: int) -> Array:
		"""Cell-wise F from the nodal displacement of frame ``i`` (linear interpolation on each tetrahedron)."""
		u = self.field("displacement_si", i)
		x = self.points[self.cells]
		du = u[self.cells]
		grad_t = np.linalg.solve(x[:, 1:] - x[:, :1], du[:, 1:] - du[:, :1])
		return np.eye(3) + np.transpose(grad_t, (0, 2, 1))


def weighted_mean(values: Array, weights: Array) -> float:
	"""Weighted average."""
	return float(np.sum(values * weights) / np.sum(weights))


def unit(vectors: Array) -> Array:
	"""Normalised rows."""
	return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def order_parameters(f: Array, w: Array) -> Array:
	r"""Diagonal of the order tensor :math:`\langle \tfrac32 f\otimes f - \tfrac12 I\rangle`: (S_x, S_y, S_z)."""
	w = w / w.sum()
	return 1.5 * np.einsum("e,ei->i", w, f**2) - 0.5


def anisotropy_index(f: Array, w: Array) -> Tuple[float, float]:
	r"""In-plane anisotropy index of Mostert et al. and mean angle (deg): :math:`|\langle e^{2i\psi}\rangle|`."""
	w = w / w.sum()
	z = np.sum(w * np.exp(2j * np.arctan2(f[:, 1], f[:, 0])))
	return float(abs(z)), float(np.degrees(0.5 * np.angle(z)) % 180.0)


def lambert(f: Array) -> Array:
	r"""Equal-area (Lambert azimuthal) projection of the axes :math:`\pm\mathbf f` onto the unit disc.

	The axis is taken with :math:`f_z\ge0`; :math:`(X,Y)=(f_x,f_y)/\sqrt{1+f_z}`, so that :math:`X^2+Y^2=1-f_z`:
	centre = along z, rim = in the xy plane. The map preserves areas, so an isotropic set is uniform on the disc.
	"""
	g = np.where(f[:, 2:3] < 0.0, -f, f)
	return g[:, :2] / np.sqrt(1.0 + g[:, 2:3])


def time_series(case: str, fmax: int) -> Dict[str, Array]:
	r"""Gel averages per stored frame, from the HDF5 file (cached in ``cache/ts_<case>_<fmax>.npz``).

	Keys: ``t`` (s, from the start of the run, i.e. from the release for ``pillars_B``); ``J`` = <J> (V/V0);
	``Phi_c`` = <Phi_c> (cell volume per reference volume); ``Phi_l`` = <J - Phi_s0 - Phi_c> (liquid volume per
	reference volume); ``p_max``, ``p_min`` (Pa, over the gel nodes); ``Te`` (<T_e>, Pa); ``lam_a``;
	``S`` (whole gel, S_x, S_y, S_z of the current directions); ``S_roi``; ``AI_roi``, ``psiM_roi`` (deg);
	``tilt`` (:math:`\langle\arcsin|f_z|\rangle`, deg). Averages weighted by the reference volume of the gel cells.
	"""

	def build() -> Dict[str, Array]:
		r = Results(case, fmax)
		gel, roi, vol = r.gel, r.roi, r.volumes
		w, w_roi = vol[gel], vol[roi]
		gel_nodes = np.unique(r.cells[gel])
		keys = ("t", "J", "Phi_c", "Phi_l", "p_max", "p_min", "Te", "lam_a", "tilt", "AI_roi", "psiM_roi")
		out = {k: [] for k in keys}
		out["S"], out["S_roi"] = [], []
		for i, (time, paths) in enumerate(r.frames):
			if "fibre_current" not in paths:
				continue
			jac = r.field("jacobian", i)[gel]
			phic = r.cell_mean_of_nodal(r.field("cell_fraction", i))[gel]
			p = r.field("pressure_si", i)[gel_nodes]
			f = unit(r.field("fibre_current", i))
			out["t"].append(time)
			out["J"].append(weighted_mean(jac, w))
			out["Phi_c"].append(weighted_mean(phic, w))
			out["Phi_l"].append(weighted_mean(jac - PHI_S0 - phic, w))
			out["p_max"].append(p.max())
			out["p_min"].append(p.min())
			out["Te"].append(weighted_mean(r.field("tension_see", i)[gel], w))
			out["lam_a"].append(weighted_mean(r.field("lambda_a", i)[gel], w))
			out["tilt"].append(weighted_mean(np.degrees(np.arcsin(np.abs(f[gel, 2]))), w))
			out["S"].append(order_parameters(f[gel], w))
			out["S_roi"].append(order_parameters(f[roi], w_roi))
			ai, psi = anisotropy_index(f[roi], w_roi)
			out["AI_roi"].append(ai)
			out["psiM_roi"].append(psi)
		return {k: np.array(v) for k, v in out.items()}

	return cached(f"ts_{case}_{fmax:03d}", build)


MOSTERT_XLSX = Path(os.environ.get("MOSTERT_XLSX", HERE / "resources" / "42003_2026_10121_MOESM4_ESM.xlsx"))
"""Source data of Mostert et al. 2026 (Communications Biology 9:1029, doi:10.1038/s42003-026-10121-2, Supplementary
Data 4: orientation histograms), copied in ``resources/``; ``MOSTERT_XLSX`` overrides the path."""


def mostert_histograms(sheet: str = "Fig2_panelC") -> Dict[str, Tuple[Array, Array, Array]]:
	r"""Orientation histograms of the non-beating BUMTs of Mostert et al. 2026 (6 deg bins, one column per tissue).

	``Fig2_panelC``: cells; ``Fig2_panelF``: collagen. In the source, 90 deg is the direction of the free edges after
	the release; the angles returned are measured from the free edges, in [-90, 90).

	Returns:
	    Day label (``"Day 1"``, ``"Day 2"``, ``"Day 4"``) -> (bin centres in deg, mean fraction, SD over the tissues).
	"""
	import openpyxl

	ws = openpyxl.load_workbook(MOSTERT_XLSX, data_only=True)[sheet]
	rows = list(ws.iter_rows(values_only=True))
	header = rows[0]
	starts = [i for i, v in enumerate(header) if v and i > 0] + [len(header)]
	data = np.array([[v if isinstance(v, (int, float)) else np.nan for v in r] for r in rows[1:31]], float)
	angle = (data[:, 0] - 90.0 + 90.0) % 180.0 - 90.0
	order = np.argsort(angle)
	out = {}
	for a, b in zip(starts[:-1], starts[1:]):
		block = data[:, a:b]
		block = block[:, ~np.all(np.isnan(block), axis=0)]
		out[str(header[a])] = (angle[order], np.nanmean(block, axis=1)[order], np.nanstd(block, axis=1, ddof=1)[order])
	return out


# ---------------------------------------------------------------------------------------------------------------
# Discrete, colour-blind-safe colour scales and field rendering
# ---------------------------------------------------------------------------------------------------------------
N_LEVELS = 12
"""Number of discrete colour levels of the field maps (at most 15, so that isolines show as colour steps)."""
DIVERGING = ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"]
"""Blue-white-red diverging palette (ColorBrewer RdBu, colour-blind safe)."""


def discrete_scale(
	cmap_name: str, vmin: float, vmax: float, n: int = N_LEVELS, colors: Optional[List[str]] = None
) -> Tuple[Colormap, Normalize, Array]:
	"""(cmap, norm, boundaries) of a discrete colour scale with ``n`` equal levels on [vmin, vmax].

	``cmap_name="blue_red"``: the sequential blue-yellow-red map RdYlBu (reversed), used for the field maps.

	``cmap_name``: a matplotlib map (viridis, cividis, magma: perceptually uniform and colour-blind safe), or
	``colors``: a list of colours interpolated linearly.
	"""
	import matplotlib.pyplot as plt
	from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

	if colors:
		base = LinearSegmentedColormap.from_list("custom", colors)
	elif cmap_name == "blue_red":
		base = plt.get_cmap("RdYlBu_r")
	else:
		base = plt.get_cmap(cmap_name)
	cmap = ListedColormap([base((k + 0.5) / n) for k in range(n)])
	bounds = np.linspace(vmin, vmax, n + 1)
	return cmap, BoundaryNorm(bounds, n, extend="neither"), bounds


def boundary_faces(cells: Array) -> Tuple[Array, Array]:
	"""Boundary triangles of a tetrahedral mesh: (faces (m, 3), index of the owning tetrahedron (m,))."""
	local = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
	faces = cells[:, local].reshape(-1, 3)
	key = np.sort(faces, axis=1)
	_, first, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
	keep = first[counts == 1]
	return faces[keep], keep // 4


def binned_map(xy: Array, values: Array, weights: Array, edges_x: Array, edges_y: Array) -> Array:
	"""Weighted average of ``values`` on a regular grid of the plane (NaN where empty), shape (ny, nx)."""
	w, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[edges_x, edges_y], weights=weights)
	h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[edges_x, edges_y], weights=weights * values)
	return np.where(w > 0, h / np.maximum(w, 1e-300), np.nan).T


def column_average(
	r: "Results",
	arrays: Dict[str, Array],
	centres_x: Array,
	centres_y: Array,
	dz: float = 2.5e-6,
	mask: Optional[Array] = None,
) -> Dict[str, Array]:
	"""Thickness average of fields of the gel on a regular grid of the plane, sampled with PyVista.

	The gel elements (``mask``, default ``r.gel``) form a VTK unstructured grid on the reference configuration.
	Each array is attached as cell data (one value per selected element, piecewise constant) or point data (one
	value per node, linear in each tetrahedron). PyVista samples them (``ImageData.sample``) at the pixel centres
	(``centres_x``, ``centres_y``, absolute coordinates) and at heights every ``dz`` through the gel; each vertical
	column of valid samples is averaged. Pixels whose column misses the gel (pillar shafts, outside) are NaN.
	Returns arrays of shape (ny, nx), and ``"n"``, the number of valid samples per column.
	"""
	import pyvista as pv

	sel = r.gel if mask is None else mask
	cells = r.cells[sel]
	grid = pv.UnstructuredGrid(
		np.hstack([np.full((len(cells), 1), 4), cells]).ravel(),
		np.full(len(cells), pv.CellType.TETRA, dtype=np.uint8),
		r.points,
	)
	for k, v in arrays.items():
		if len(v) == len(cells):
			grid.cell_data[k] = v
		else:
			grid.point_data[k] = v
	zg = r.points[np.unique(cells), 2]
	z = np.arange(zg.min() + 0.5 * dz, zg.max(), dz)
	nx, ny, nz = len(centres_x), len(centres_y), len(z)
	img = pv.ImageData(
		dimensions=(nx, ny, nz),
		spacing=(centres_x[1] - centres_x[0], centres_y[1] - centres_y[0], dz),
		origin=(centres_x[0], centres_y[0], z[0]),
	)
	s = img.sample(grid)
	valid = s["vtkValidPointMask"].reshape(nz, ny, nx).astype(bool)
	out = {"n": valid.sum(axis=0)}
	for k in arrays:
		v = np.where(valid, np.asarray(s[k]).reshape(nz, ny, nx), np.nan)
		with np.errstate(all="ignore"), warnings.catch_warnings():
			warnings.simplefilter("ignore", RuntimeWarning)
			out[k] = np.nanmean(v, axis=0)
	return out


def draw_surface_3d(
	ax: Any,
	points: Array,
	faces: Array,
	values: Array,
	cmap: Colormap,
	norm: Normalize,
	grey: Optional[Array] = None,
	z_scale: float = 1.0,
	view: Tuple[float, float] = (25, -60),
	zoom: float = 1.0,
	edges: bool = True,
) -> None:
	"""Boundary triangles in 3D (um), coloured by ``values`` (one per face); faces where ``grey`` is True in grey.

	``edges``: draw the mesh edges (as ParaView's "show edges"). ``z_scale`` = 1 keeps the true aspect ratio.
	"""
	from mpl_toolkits.mplot3d.art3d import Poly3DCollection

	p = points * 1e6
	p = p - np.array([0.5 * (p[:, 0].min() + p[:, 0].max()), 0.5 * (p[:, 1].min() + p[:, 1].max()), 0.0])
	p[:, 2] *= z_scale
	colors = cmap(norm(values))
	if grey is not None:
		colors[grey] = (0.62, 0.62, 0.62, 1.0)
	poly = Poly3DCollection(
		p[faces],
		facecolors=colors,
		edgecolors=(0.1, 0.1, 0.1, 0.45) if edges else "none",
		linewidths=0.08 if edges else 0,
		rasterized=True,
	)
	ax.add_collection3d(poly)
	span = p.max(axis=0) - p.min(axis=0)
	ax.set_xlim(p[:, 0].min(), p[:, 0].max())
	ax.set_ylim(p[:, 1].min(), p[:, 1].max())
	ax.set_zlim(p[:, 2].min(), p[:, 2].max())
	ax.set_box_aspect(tuple(span / span.max()), zoom=zoom)
	ax.view_init(*view)
	ax.set_axis_off()


def render_pyvista(
	r: "Results",
	i: int,
	node_values: Array,
	cmap: Colormap,
	bounds: Array,
	png: Path,
	deform: bool = True,
	view: Tuple[float, float, float] = (0.55, 1.0, 0.75),
	zoom: float = 1.3,
	window: Tuple[int, int] = (1400, 1000),
) -> Array:
	"""3D view of frame ``i`` with PyVista, coloured by ``node_values``; RGBA image (also written to ``png``).

	Crinkle clip by the plane y = y_centre (whole elements of the half y <= y_c), deformed by the displacement, mesh
	edges shown, true aspect ratio, gel coloured with the discrete colour scale (``cmap``, ``bounds``), pillars in grey.

	Off-screen rendering: on a machine without a display, run the script under ``xvfb-run -a python3 ...``.
	"""
	import pyvista as pv

	pv.OFF_SCREEN = True
	points = r.points + (r.field("displacement_si", i) if deform else 0.0)
	cells = np.hstack([np.full((len(r.cells), 1), 4), r.cells]).ravel()
	grid = pv.UnstructuredGrid(cells, np.full(len(r.cells), pv.CellType.TETRA, dtype=np.uint8), points * 1e6)
	grid.point_data["value"] = node_values
	grid.cell_data["gel"] = r.gel.astype(float)
	centre = np.r_[r.centre_xy * 1e6, 0.0]
	clip = grid.clip(normal=(0, 1, 0), origin=centre, invert=True, crinkle=True)
	gel = clip.threshold(0.5, scalars="gel")
	plotter = pv.Plotter(off_screen=True, window_size=window)
	plotter.set_background("white")
	plotter.add_mesh(
		gel,
		scalars="value",
		cmap=cmap,
		clim=(bounds[0], bounds[-1]),
		n_colors=len(bounds) - 1,
		show_edges=True,
		edge_color=(0.15, 0.15, 0.15),
		line_width=0.4,
		show_scalar_bar=False,
	)
	if (~r.gel).any():
		pil = clip.threshold(0.5, scalars="gel", invert=True)
		plotter.add_mesh(pil, color=(0.65, 0.65, 0.65), show_edges=True, edge_color=(0.3, 0.3, 0.3), line_width=0.3)
	plotter.view_vector(view, viewup=(0, 0, 1))
	plotter.reset_camera()
	plotter.camera.zoom(zoom)
	image = plotter.screenshot(str(png), transparent_background=True, return_img=True)
	plotter.close()
	return image
