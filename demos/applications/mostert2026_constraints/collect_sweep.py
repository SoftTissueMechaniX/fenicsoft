r"""Summary of the :math:`f_{max}` sweep: QOIs per case, CSV table, figure and calibration estimate.

Reads the ``.dat`` QOI files of every case folder ``$SWEEP_DIR/<geometry>/fmax_<NNN>kPa/`` (numpy only; matplotlib
for the figure if available), whatever the case's status (a failed case contributes its last written time).

Responses
---------
Pillars (Mostert et al. 2026, Fig. S5A; deflection = in-plane lid displacement, µm):

* stage A at 48 h: ``deflection_corner``, ``deflection_center`` (inward component, group means);
* stage B at 48 h after release: mean over the four core pillars of :math:`|\mathbf u_{xy}|` (the pull is diagonal
  after the release) and the inward (y) component ``deflection_center``.

Targets (mean [SD band]): corner day 2 = 23 [20, 26], center day 2 = 18 [12, 26], center day 4 = 23 [10, 38] µm.
The :math:`f_{max}` matching each target is linearly interpolated between the completed cases.

Gel disc (free floating, ``cyl_*``, folder ``cylinder_free/``) at 48 h and 96 h: radius change :math:`-\Delta R`
(``wall_disp_y``, µm), height change (``top_center_disp_z``, µm), :math:`V/V_0` (``mean_jacobian``). Held disc
(``cylh_*``, folder ``cylinder_held/``, rigid impermeable well): the same plus the radial wall reaction ``wall_force_r``
(µN) and ``wall_traction_r`` (Pa).

Outputs (``SWEEP_DIR``): ``sweep_summary.csv``, ``sweep_summary.png``.

Usage: ``SWEEP_DIR=<sweep folder> python3 collect_sweep.py`` (default ``./outputs_sweep`` next to this script).
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

ROOT = Path(os.environ.get("SWEEP_DIR", Path(__file__).resolve().parent / "outputs_sweep"))
"""Sweep folder (``launch_sweep.sh``: ``SWEEP_DIR``)."""
DISC_NAMES: Dict[str, str] = {"cyl": "hill_cylinder_free", "cylh": "hill_cylinder_held"}
"""Column prefix -> output name of the disc case (``hill_cylinder.UserInputs.case_name``)."""
T48 = 48 * 3600.0
TARGETS: Dict[str, Tuple[float, float, float]] = {
	"pil_A_corner_um": (23.0, 20.0, 26.0),
	"pil_A_center_um": (18.0, 12.0, 26.0),
	"pil_B_center_norm_um": (23.0, 10.0, 38.0),
}
"""Experimental mean and SD band (µm), Mostert et al. 2026, Fig. S5A."""


def read_dat(path: Path) -> Optional[Tuple[List[str], NDArray[np.float64]]]:
	"""Header and rows of a QOI ``.dat`` file.

	Args:
	    path: File.

	Returns:
	    ``(names, data)`` with ``data`` of shape (n_rows, n_names), or None if missing or empty.
	"""
	if not path.exists():
		return None
	names = path.read_text().splitlines()[0].lstrip("#").split()
	data = np.atleast_2d(np.loadtxt(path))
	if data.size == 0:
		return None
	return names, data


def row_at(names: List[str], data: NDArray[np.float64], time_si: float) -> Dict[str, float]:
	r"""Row at the last time :math:`\le` ``time_si`` (+1 s), as name -> value.

	Args:
	    names: Column names.
	    data: Rows.
	    time_si: Time (s).

	Returns:
	    Name -> value, plus ``reached`` (time of the row, s).
	"""
	t = data[:, names.index("time_si")]
	i = int(np.searchsorted(t, time_si + 1.0) - 1)
	row = dict(zip(names, data[max(i, 0)]))
	row["reached"] = float(t[max(i, 0)])
	return row


def pillars_case(folder: Path) -> Dict[str, float]:
	"""Pillar responses of one case (µm), NaN unless the stage reached 48 h (``*_t_h``: time reached).

	Args:
	    folder: Case folder.

	Returns:
	    Response -> value (NaN when not reached).
	"""
	out = {k: np.nan for k in ("pil_A_corner_um", "pil_A_center_um", "pil_A_t_h", "pil_B_center_norm_um")}
	out.update({"pil_B_center_inward_um": np.nan, "pil_B_t_h": np.nan})
	a = read_dat(folder / "outputs_pillars_biaxial/results/pillars_biaxial.dat")
	if a:
		row = row_at(*a, T48)
		out["pil_A_t_h"] = row["reached"] / 3600.0
		if row["reached"] >= T48 - 1.0:
			out.update(
				pil_A_corner_um=float(row["deflection_corner"]) * 1e6,
				pil_A_center_um=float(row["deflection_center"]) * 1e6,
			)
	b = read_dat(folder / "outputs_pillars_uniaxial_release/results/pillars_uniaxial_release.dat")
	if b:
		names, data = b
		row = row_at(names, data, T48)
		stems = sorted({m.group(1) for n in names if (m := re.match(r"(pillar_center_x\d+_y\d+)_ux", n))})
		norms = [np.hypot(row[f"{s}_ux"], row[f"{s}_uy"]) for s in stems]
		out["pil_B_t_h"] = row["reached"] / 3600.0
		if row["reached"] >= T48 - 1.0:
			out.update(
				pil_B_center_norm_um=float(np.mean(norms)) * 1e6,
				pil_B_center_inward_um=float(row["deflection_center"]) * 1e6,
			)
	return out


def cylinder_case(folder: Path, prefix: str = "cyl") -> Dict[str, float]:
	"""Cylinder responses of one case (free or held) at 48 h and 96 h.

	Args:
	    folder: Case folder.
	    prefix: Column prefix (``cyl`` free floating, ``cylh`` held).

	Returns:
	    Response -> value (NaN when not reached or not written).
	"""
	out: Dict[str, float] = {}
	name = DISC_NAMES[prefix]
	d = read_dat(folder / f"outputs_{name}" / "results" / f"{name}.dat")
	columns = {
		"minus_dR_um": ("wall_disp_y", 1e6),
		"dH_um": ("top_center_disp_z", 1e6),
		"V_over_V0": ("mean_jacobian", 1.0),
		"wall_force_uN": ("wall_force_r", 1e6),
		"wall_traction_Pa": ("wall_traction_r", 1.0),
	}
	for hours in (48, 96):
		row = row_at(*d, hours * 3600.0) if d else {}
		ok = row.get("reached", 0.0) >= hours * 3600.0 - 1.0
		for key, (name, factor) in columns.items():
			value = float(row[name]) * factor if ok and name in row else np.nan
			out[f"{prefix}_{hours}h_{key}"] = value
	out[f"{prefix}_t_h"] = row_at(*d, 1e12)["reached"] / 3600.0 if d else np.nan
	return out


def cylinder_held_case(folder: Path) -> Dict[str, float]:
	"""Held-cylinder responses (:func:`cylinder_case` with the ``cylh`` prefix).

	Args:
	    folder: Case folder.

	Returns:
	    Response -> value.
	"""
	return cylinder_case(folder, prefix="cylh")


def case_folder(geometry: str, fmax_kpa: int) -> Path:
	"""Case folder ``$SWEEP_DIR/<geometry>/fmax_<NNN>kPa`` (``launch_sweep.sh``).

	Args:
	    geometry: ``pillars``, ``cylinder_free`` or ``cylinder_held``.
	    fmax_kpa: :math:`f_{max}` (kPa).

	Returns:
	    The folder.
	"""
	return ROOT / geometry / f"fmax_{fmax_kpa:03d}kPa"


def interpolate_fmax(fmax: NDArray[np.float64], values: NDArray[np.float64], target: float) -> float:
	"""First :math:`f_{max}` where the response crosses ``target`` (linear between completed cases).

	Args:
	    fmax: :math:`f_{max}` (kPa), increasing.
	    values: Response.
	    target: Target value.

	Returns:
	    :math:`f_{max}` (kPa), NaN if not bracketed.
	"""
	ok = ~np.isnan(values)
	f, v = fmax[ok], values[ok]
	for i in range(len(f) - 1):
		if (v[i] - target) * (v[i + 1] - target) <= 0 and v[i + 1] != v[i]:
			return float(f[i] + (target - v[i]) * (f[i + 1] - f[i]) / (v[i + 1] - v[i]))
	return float("nan")


def main() -> None:
	"""Collect, write the CSV, print the calibration estimate, draw the figure."""
	cases = sorted({int(m.group(1)) for p in ROOT.glob("*/fmax_*kPa") if (m := re.search(r"fmax_(\d+)kPa", p.name))})
	readers = {"pillars": pillars_case, "cylinder_free": cylinder_case, "cylinder_held": cylinder_held_case}
	rows = []
	for f in cases:
		row: Dict[str, float] = {"f_max_kPa": f}
		for geometry, reader in readers.items():
			folder = case_folder(geometry, f)
			status = (folder / "STATUS").read_text().strip() if (folder / "STATUS").exists() else "-"
			row[f"{geometry}_status"] = status  # type: ignore[assignment]
			row.update(reader(folder) if folder.exists() else {})
		rows.append(row)
	if not rows:
		print("No case folder found.")
		return
	keys = list(dict.fromkeys(k for r in rows for k in r))
	with open(ROOT / "sweep_summary.csv", "w", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=keys)
		writer.writeheader()
		writer.writerows(rows)
	for r in rows:
		print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})

	fmax = np.array([r["f_max_kPa"] for r in rows], dtype=float)
	print("\nf_max matching the S5A targets (linear interpolation):")
	for key, (mean, low, high) in TARGETS.items():
		values = np.array([r.get(key, np.nan) for r in rows], dtype=float)
		est = [interpolate_fmax(fmax, values, t) for t in (low, mean, high)]
		print(
			f"  {key:22s} target {mean:.0f} um [{low:.0f}, {high:.0f}]: "
			f"f_max {est[1]:.0f} kPa [{est[0]:.0f}, {est[2]:.0f}]"
		)
	draw(rows, fmax)


def draw(rows: List[Dict[str, float]], fmax: NDArray[np.float64]) -> None:
	"""Pillar deflections vs :math:`f_{max}` with the targets, cylinder volumes, held-cylinder wall force.

	Args:
	    rows: Collected rows.
	    fmax: :math:`f_{max}` (kPa).
	"""
	try:
		import matplotlib

		matplotlib.use("Agg")
		import matplotlib.pyplot as plt
	except ImportError:
		print("matplotlib missing: no figure.")
		return

	def col(key: str) -> NDArray[np.float64]:
		return np.array([r.get(key, np.nan) for r in rows], dtype=float)

	series = (
		("pil_A_corner_um", "corner, day 2 (stage A)", "#2a78d6", "o"),
		("pil_A_center_um", "center, day 2 (stage A)", "#eb6834", "s"),
		("pil_B_center_norm_um", "center |u_xy|, day 4 (stage B)", "#1baf7a", "^"),
	)
	fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.6))
	for key, label, color, marker in series:
		mean, low, high = TARGETS[key]
		ax1.axhspan(low, high, color=color, alpha=0.08, lw=0)
		ax1.axhline(mean, color=color, lw=0.8, ls=":")
		ax1.plot(fmax, col(key), color=color, marker=marker, ms=7, lw=2, label=label)
	ax1.set_xlabel("f_max (kPa)")
	ax1.set_ylabel("pillar deflection (µm)")
	ax1.set_title("Pillars vs Mostert et al. Fig. S5A (dotted: exp. mean, band: SD)", loc="left", fontsize=10)
	ax1.legend(frameon=False, fontsize=8)
	for prefix, label, color, marker in (("cyl", "free floating", "#2a78d6", "o"), ("cylh", "held", "#eb6834", "s")):
		for hours, style in ((48, "-"), (96, "--")):
			values = col(f"{prefix}_{hours}h_V_over_V0")
			ax2.plot(fmax, values, color=color, marker=marker, ms=6, lw=2, ls=style, label=f"{label}, {hours} h")
	ax2.set_xlabel("f_max (kPa)")
	ax2.set_ylabel("V / V0")
	ax2.set_title("Cylinders: volume", loc="left", fontsize=10)
	ax2.legend(frameon=False, fontsize=8)
	for hours, style in ((48, "-"), (96, "--")):
		values = col(f"cylh_{hours}h_wall_force_uN")
		ax3.plot(fmax, values, color="#eb6834", marker="s", ms=6, lw=2, ls=style, label=f"{hours} h")
	ax3.set_xlabel("f_max (kPa)")
	ax3.set_ylabel("radial wall reaction (µN)")
	ax3.set_title("Held cylinder: force on the ring", loc="left", fontsize=10)
	ax3.legend(frameon=False, fontsize=8)
	for ax in (ax1, ax2, ax3):
		ax.grid(color="#e6e5e0", lw=0.8)
		ax.spines[["top", "right"]].set_visible(False)
	fig.tight_layout()
	fig.savefig(ROOT / "sweep_summary.png", dpi=160)
	print(f"Figure: {ROOT / 'sweep_summary.png'}")


if __name__ == "__main__":
	main()
