# ----------------------------------- #
# Author:		Thomas Lavigne	   #
# Affiliation:   LMS, Polytechnique   #
# Fund:		  ANR ROSALY		   #
# Date:		  18-12-2025		   #
# ----------------------------------- #
r"""Terzaghi post-processing: plots against the analytical solution and errors.

SI demos (``single_step``, ``initialising_step``): pressure at a point against
:class:`~demos.analytical_consolidation_1D.terzaghi_analytics.TerzaghiExpression` (:func:`plot_p_vs_p_analytics`)
and :math:`L^2` error in time (:func:`compute_l2_error`).

Nondimensionalised demos (``nondim_parameters``, ``nondim_operator``; numpy and pandas only): the QOIs are the
settlement :math:`u_x(0)` (``u0``) and the pressure at :math:`n` probes :math:`x_i` (``p_0`` ... ``p_{n-1}``), in
SI; errors per time step against :class:`~demos.analytical_consolidation_1D.terzaghi_analytics.TerzaghiCase`:

.. math::
	e_p(t) = \frac{1}{p_0}\sqrt{\frac{1}{n}\sum_i \big(p_h(x_i, t) - p(x_i, t)\big)^2}, \qquad
	e_u(t) = \frac{|u_h(0, t) - u(0, t)|}{u_\infty}

The summary keeps :math:`T \ge 0.05`: earlier, the pressure drop at :math:`x = 0` is a boundary layer thinner
than one element, which no mesh of the demos resolves.

Headless runs need the Matplotlib backend ``Agg``.
"""

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Union

import dolfin
import h5py
import matplotlib
import numpy
import pandas
from numpy.typing import NDArray

import demos.analytical_consolidation_1D.terzaghi_analytics as terzaghi_analytics

matplotlib.use("Agg")
from matplotlib import pyplot


def plot_p_vs_p_analytics(
	p: Union[List[float], numpy.typing.NDArray],
	t: Union[List[float], numpy.typing.NDArray],
	filename: str,
	length: float,
	x_loc: List[float],
	load_magnitude: float,
	cv: float,
	t_init: float,
	kmax: int,
) -> None:
	r"""Plot :math:`p(t)` against :math:`p_T(t)` at one point.

	Args:
	    p: Computed pressure.
	    t: Times.
	    filename: Figure path.
	    length: :math:`L`.
	    x_loc: Point :math:`(x, y, z)`.
	    load_magnitude: :math:`p_0`.
	    cv: :math:`c_v`.
	    t_init: :math:`t_{start}`.
	    kmax: :math:`k_{max}`.
	"""
	terzaghi_expr = terzaghi_analytics.TerzaghiExpression(
		p0=load_magnitude, length=length, cv=cv, t=0.0, tstart=t_init, kmax=kmax, degree=2
	)

	pl_terz = []
	for current_t in t:
		terzaghi_expr.t = current_t
		val = numpy.zeros(1)
		terzaghi_expr.eval(val, numpy.array(x_loc))
		pl_terz.append(val[0])
	pyplot.figure(figsize=(10, 6))
	pyplot.plot(t, p, label="Model", color="blue", linestyle="-", marker="o", markersize=4)
	pyplot.plot(t, pl_terz, label="Analytical", color="orange", linestyle="--", marker="x", markersize=4)
	pyplot.xlabel("Time (t)")
	pyplot.ylabel("Pressure (Pa)")
	pyplot.legend()
	pyplot.grid(True, linestyle=":", alpha=0.6)
	pyplot.savefig(filename, dpi=300)
	pass


def plot_data(
	values: Union[List[float], numpy.typing.NDArray],
	t: Union[List[float], numpy.typing.NDArray],
	labels: Tuple[str, str],
	filename: str,
) -> None:
	r"""Plot ``values(t)``.

	Args:
	    values: Ordinates.
	    t: Times.
	    labels: ``(y label, x label)``.
	    filename: Figure path.
	"""
	pyplot.figure(figsize=(10, 6))
	# Plot Displacement vs Time
	pyplot.plot(
		t,
		values,
		label="run_terzaghi (U)",
		color="green",
		linestyle="-",
		marker="s",  # Using squares to distinguish from the previous plot
		markersize=4,
	)
	pyplot.xlabel(labels[1])
	pyplot.ylabel(labels[0])
	pyplot.legend()
	pyplot.grid(True, linestyle=":", alpha=0.6)
	pyplot.savefig(filename, dpi=300)
	pass


def compute_l2_error(
	function_space: dolfin.FunctionSpace,
	t: numpy.typing.NDArray,
	length: float,
	load_magnitude: float,
	cv: float,
	t_init: float,
	kmax: int,
	xdmf_stem_name: str,
	pl_func_name: str,
) -> Tuple[List[float], List[float]]:
	r"""Compute :math:`\lVert p - p_T \rVert_{L^2}(t)` from the HDF5 results (serial).

	The XDMF file holds :math:`p` at the mesh vertices, in vertex order; the values are put back in DOF order with
	``dolfin.vertex_to_dof_map`` before :math:`\lVert p - p_T \rVert_{L^2}` is computed.

	Args:
	    function_space: Space of :math:`p` (scalar P1, the one used for the solve).
	    t: Requested times.
	    length: :math:`L`.
	    load_magnitude: :math:`p_0`.
	    cv: :math:`c_v`.
	    t_init: :math:`t_{start}`.
	    kmax: :math:`k_{max}`.
	    xdmf_stem_name: Base name of the XDMF/HDF5 files.
	    pl_func_name: Name of :math:`p` in the file.

	Returns:
	    ``(l2_errors, times)``: errors and the times actually read.

	Raises:
	    ValueError: If ``function_space`` is not a scalar P1 space.
	"""
	# Setup paths
	xdmf_path = f"{xdmf_stem_name}.xdmf"
	h5_path = f"{xdmf_stem_name}.h5"
	# Check files exist
	if not os.path.exists(xdmf_path) or not os.path.exists(h5_path):
		print(f"CRITICAL: Files not found ({xdmf_stem_name}).")
		return [], []
	# Parse the XDMF (XML) file to map Time -> HDF5 Path
	print(f"DEBUG: Parsing XML map from {xdmf_path}...")
	tree = ET.parse(xdmf_path)
	root = tree.getroot()
	# Store found data paths: { time_value: hdf5_internal_path }
	time_to_dataset = {}
	# Loop through all Grid nodes (Time steps)
	# Note: FEniCS generic XDMF structure usually nests Grids. We search recursively.
	for grid in root.findall(".//Grid"):
		# Check if this Grid has a Time stamp
		time_node = grid.find("Time")
		if time_node is None:
			continue
		t_val = float(time_node.get("Value", 0))
		# Look for the specific Attribute (Field) by Name
		# We assume the user provided name matches exactly (e.g. "liquid_pressure")
		target_attr = next((a for a in grid.findall("Attribute") if a.get("Name") == pl_func_name), None)

		if target_attr is not None:
			data_item = target_attr.find("DataItem")
			# Fix for Pylance: ensure text is not None before stripping
			if data_item is not None and data_item.text is not None:
				raw_path = data_item.text.strip()
				if ":" in raw_path:
					time_to_dataset[t_val] = raw_path.split(":")[-1]
	print(f"DEBUG: Found {len(time_to_dataset)} time steps for variable '{pl_func_name}'.")
	if not time_to_dataset:
		print(f"CRITICAL: Variable '{pl_func_name}' not found in XDMF.")
		# Print available names to help user debug
		available = set(a.get("Name") for a in root.findall(".//Attribute"))
		print(f"Available variables: {available}")
		return [], []
	# XDMF (``XDMFFile.write``) stores P1 vertex values in mesh vertex order (serial): reorder them into DOF order
	if function_space.ufl_element().degree() != 1 or function_space.num_sub_spaces() != 0:
		raise ValueError("compute_l2_error expects a scalar P1 space (XDMF vertex values).")
	vertex_to_dof = dolfin.vertex_to_dof_map(function_space)
	# Setup FEniCS Functions
	p_theo = dolfin.Function(function_space, name="Analytical Pressure")
	p_num = dolfin.Function(function_space, name="Numerical Pressure")
	terzaghi_expr = terzaghi_analytics.TerzaghiExpression(
		p0=load_magnitude, length=length, cv=cv, t=0.0, tstart=t_init, kmax=kmax, degree=2
	)
	l2_errors = []
	times_plotted = []
	# Read Data using h5py
	try:
		with h5py.File(h5_path, "r") as f:
			# We iterate over the requested times 't'
			# We match them to the closest available time in the XDMF map
			sorted_available_times = numpy.sort(list(time_to_dataset.keys()))
			for t_req in t:
				# Find closest time in file (to handle small float rounding diffs)
				# If exact match is expected, you can simplify.
				idx_closest = (numpy.abs(sorted_available_times - t_req)).argmin()
				t_found = sorted_available_times[idx_closest]
				# Check tolerance (e.g., if requested time is too far from any saved step)
				if abs(t_found - t_req) > 1e-5:
					# Skip if we don't have this time step
					continue
				dataset_path = time_to_dataset.get(t_found)

				if not isinstance(dataset_path, str) or dataset_path not in f:
					print(f"Warning: Path {dataset_path} not found in HDF5.")
					continue
				dataset = f[dataset_path]
				if not isinstance(dataset, h5py.Dataset):
					print(f"Warning: {dataset_path} is not a dataset. Skipping t={t_req}.")
					continue
				data = numpy.asarray(dataset[:]).ravel()
				# XDMF stores vertex values (mesh vertex order), not the DOF vector
				if data.size != vertex_to_dof.size:
					print(f"Warning: Size mismatch at t={t_req} ({data.size} vs {vertex_to_dof.size}). Skipping.")
					continue
				values = numpy.empty_like(data)
				values[vertex_to_dof] = data
				p_num.vector().set_local(values)
				p_num.vector().apply("insert")
				# Compute Error
				terzaghi_expr.t = t_req
				p_theo.interpolate(terzaghi_expr)
				error_l2 = dolfin.errornorm(p_theo, p_num, "L2")
				l2_errors.append(error_l2)
				times_plotted.append(t_req)
	except Exception as e:
		print(f"Error reading HDF5: {e}")
		return [], []
	if l2_errors:
		print("Successfully computed L2 errors")
	else:
		print("No errors computed.")
	return l2_errors, times_plotted


COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6")
"""One colour per plotted time, fixed order."""
T_PLOTTED = (0.02, 0.1, 0.3, 0.6, 1.0)
"""Dimensionless times :math:`T` of the pressure profiles."""


def read_qois(path: Path, n_probes: int, time_scale: float = 1.0) -> pandas.DataFrame:
	r"""QOI file of a demo, time in s.

	Args:
	    path: ``*-qois.dat`` written by ``dolfin_mech.core.TimeIntegrator``.
	    n_probes: Number of pressure probes.
	    time_scale: Factor bringing the solver time to s (:math:`t_0` if the solve runs in :math:`\hat t`).

	Returns:
	    Columns ``t`` (s), ``u0`` (m), ``p_0`` ... (Pa); the initial row :math:`t = 0` is dropped.
	"""
	names = ["t", "u0", *(f"p_{i}" for i in range(n_probes))]
	table = pandas.read_csv(path, sep=r"\s+", comment="#", header=None, names=names)
	table["t"] *= time_scale
	return table[table["t"] > 0.0].reset_index(drop=True)


@dataclass(frozen=True)
class Errors:
	r"""Errors against the analytical solution.

	Attributes:
	    history: Columns ``t`` (s), ``T``, ``pressure`` (:math:`e_p`), ``settlement`` (:math:`e_u`).
	    pressure: :math:`\max e_p` over :math:`T \ge T_{min}`.
	    settlement: :math:`\max e_u` over :math:`T \ge T_{min}`.
	    t_factor_min: :math:`T_{min}`.
	"""

	history: pandas.DataFrame
	pressure: float
	settlement: float
	t_factor_min: float

	def __str__(self) -> str:
		"""One line for the console."""
		return (
			f"max error vs Terzaghi (T >= {self.t_factor_min:g}): pressure {self.pressure:.2e} p0, "
			f"settlement {self.settlement:.2e} u_inf"
		)


def compute_errors(
	case: terzaghi_analytics.TerzaghiCase,
	table: pandas.DataFrame,
	probe_x: NDArray[numpy.float64],
	t_factor_min: float = 0.05,
) -> Errors:
	r""":math:`e_p(t)`, :math:`e_u(t)` and their maxima over :math:`T \ge T_{min}`.

	Args:
	    case: Analytical solution.
	    table: Output of :func:`read_qois`.
	    probe_x: Probe abscissae (m), in the order of the ``p_i`` columns.
	    t_factor_min: :math:`T_{min}`.

	Returns:
	    The errors.
	"""
	columns = [f"p_{i}" for i in range(len(probe_x))]
	times = table["t"].to_numpy()
	pressure = [
		float(numpy.sqrt(numpy.mean((row - case.pressure(probe_x, t)) ** 2))) / case.load
		for t, row in zip(times, table[columns].to_numpy())
	]
	settlement = numpy.abs(table["u0"].to_numpy() - case.settlement(times)) / case.final_settlement
	history = pandas.DataFrame(
		{"t": times, "T": case.time_factor(times), "pressure": pressure, "settlement": settlement}
	)
	kept = history[history["T"] >= t_factor_min]
	return Errors(
		history=history,
		pressure=float(kept["pressure"].max()),
		settlement=float(kept["settlement"].max()),
		t_factor_min=t_factor_min,
	)


def plot_results(
	case: terzaghi_analytics.TerzaghiCase,
	table: pandas.DataFrame,
	probe_x: NDArray[numpy.float64],
	errors: Errors,
	path: Path,
	title: str,
) -> Path:
	"""Pressure profiles, settlement and errors: FE (markers) against Terzaghi (lines).

	Args:
	    case: Analytical solution.
	    table: Output of :func:`read_qois`.
	    probe_x: Probe abscissae (m).
	    errors: Output of :func:`compute_errors`.
	    path: PNG file.
	    title: Figure title.

	Returns:
	    ``path``.
	"""
	x_um, x_fine = numpy.asarray(probe_x) * 1e6, numpy.linspace(0.0, case.length, 200)
	columns = [f"p_{i}" for i in range(len(probe_x))]
	fig, (ax_p, ax_u, ax_e) = pyplot.subplots(1, 3, figsize=(16, 4.6))

	for color, big_t in zip(COLORS, T_PLOTTED):
		row = table.iloc[int((table["t"] - case.t_start - big_t * case.consolidation_time).abs().argmin())]
		t_row = float(row["t"])
		ax_p.plot(x_fine * 1e6, case.pressure(x_fine, t_row), color=color, linewidth=1.5)
		ax_p.plot(x_um, row[columns].to_numpy(dtype=float), "o", color=color, markersize=5, markerfacecolor="none",
				  label=f"T = {float(case.time_factor(t_row)):.2f}")  # fmt: skip
	ax_p.set(xlabel=r"x ($\mu$m), drained and loaded at x = 0", ylabel="p (Pa)", title="Pressure profiles")

	t_fine = numpy.linspace(case.t_start, table["t"].max(), 400)
	ax_u.plot(t_fine, case.settlement(t_fine) * 1e9, color="#55544f", linewidth=1.5, label="Terzaghi")
	ax_u.plot(table["t"], table["u0"] * 1e9, "o", color=COLORS[0], markersize=4, markerfacecolor="none", label="FE")
	ax_u.set(xlabel="t (s)", ylabel=r"$u_x(0)$ (nm)", title="Settlement of the loaded face")

	history = errors.history
	ax_e.semilogy(history["T"], history["pressure"], color=COLORS[0], linewidth=1.5, label=r"pressure $e_p$")
	ax_e.semilogy(history["T"], history["settlement"], color=COLORS[1], linewidth=1.5, label=r"settlement $e_u$")
	ax_e.axvline(errors.t_factor_min, color="#8c8b85", linestyle=":", linewidth=1.0)
	ax_e.set(xlabel=r"$T = c_v (t - t_s)/L^2$", ylabel="relative error", title="Error vs Terzaghi")

	for ax in (ax_p, ax_u, ax_e):
		ax.grid(True, color="#e4e3df", linewidth=0.6)
		ax.legend(fontsize=8, frameon=False)
		for side in ("top", "right"):
			ax.spines[side].set_visible(False)
	fig.suptitle(f"{title}\n{errors}", fontsize=11)
	fig.tight_layout()
	path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(path, dpi=150)  # type:ignore
	pyplot.close(fig)
	return path
