# ----------------------------------- #
# Author:		Thomas Lavigne	   #
# Affiliation:   LMS, Polytechnique   #
# Fund:		  ANR ROSALY		   #
# Date:		  18-12-2025		   #
# ----------------------------------- #
r"""Terzaghi post-processing: plots against the analytical solution and :math:`L^2` errors.

Headless runs need the Matplotlib backend ``Agg``.
"""

import os
import xml.etree.ElementTree as ET
from typing import List, Tuple, Union

import dolfin
import h5py
import matplotlib
import numpy
import terzaghi_analytics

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
	# 1. Parse the XDMF (XML) file to map Time -> HDF5 Path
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
	# 2. Setup FEniCS Functions
	p_theo = dolfin.Function(function_space, name="Analytical Pressure")
	p_num = dolfin.Function(function_space, name="Numerical Pressure")
	terzaghi_expr = terzaghi_analytics.TerzaghiExpression(
		p0=load_magnitude, length=length, cv=cv, t=0.0, tstart=t_init, kmax=kmax, degree=2
	)
	l2_errors = []
	times_plotted = []
	# 3. Read Data using h5py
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
