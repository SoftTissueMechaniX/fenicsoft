# ----------------------------------- #
# Author:		Thomas Lavigne	   #
# Affiliation:   LMS, Polytechnique   #
# Fund:		  ANR ROSALY		   #
# Date:		  18-12-2025		   #
# ----------------------------------- #
"""Terzaghi post-processing and error analysis module.

This module provides utilities for plotting numerical results against Terzaghi
analytical solutions and computing L2 error norms from XDMF/HDF5 data.

.. note::
	**Headless Environments:** If running on a server or container without
	a display, ensure the Matplotlib backend is set to 'Agg' to avoid
	TclErrors related to display connections.
"""

import os
import xml.etree.ElementTree as ET
from typing import List, Tuple, Union

import dolfin
import h5py
import matplotlib
import numpy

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
	"""Plot numerical pressure vs. Terzaghi analytical solution over time.

	Args:
		p: Numerical pressure values.
		t: Time steps corresponding to the pressure values.
		filename: Path where the resulting plot will be saved.
		length: Drainage path length.
		x_loc: Spatial coordinates [x, y, z] for the analytical evaluation.
		load_magnitude: Initial applied load (p0).
		cv: Coefficient of consolidation.
		t_init: Start time of consolidation.
		kmax: Number of Fourier terms for the analytical series.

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
	"""Plot generic data (e.g., Displacement vs Time).

	Args:
		values: Data points to plot on the Y-axis.
		t: Time steps for the X-axis.
		labels: A tuple containing (Y-axis label, X-axis label).
		filename: Path to save the plot.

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
	"""Compute L2 error norms by reading HDF5 data directly via h5py.

	Note:
		This method is primarily for serial execution or specific HDF5 structures.
		For parallel/MPI runs, use `compute_l2_error_test`.

	Args:
		function_space: The FEniCS function space for the solution.
		t: Array of requested time steps.
		length: Drainage path length.
		load_magnitude: Initial pressure load.
		cv: Consolidation coefficient.
		t_init: Consolidation start time.
		kmax: Fourier terms.
		xdmf_stem_name: Base name of the XDMF/H5 files.
		pl_func_name: Name of the variable inside the XDMF file.

	Returns:
		A tuple (l2_errors, times_plotted) containing the calculated errors
		and the corresponding successful time steps.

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

				# Ensure dataset_path is a string and not None
				# & Check existence in HDF5 file
				if isinstance(dataset_path, str) and dataset_path in f:
					# Cast or ensure f[dataset_path] is accessed correctly
					dataset = f[dataset_path]
					if isinstance(dataset, h5py.Dataset):
						data = dataset[:]

						# Safety check on size
						if data.size != p_num.vector().local_size():
							print(f"Warning: Size mismatch at t={t_req}. Skipping.")
							continue

						p_num.vector().set_local(data)
					p_num.vector().apply("insert")
					# Compute Error
					terzaghi_expr.t = t_req
					p_theo.interpolate(terzaghi_expr)
					error_l2 = dolfin.errornorm(p_theo, p_num, "L2")
					l2_errors.append(error_l2)
					times_plotted.append(t_req)
				else:
					print(f"Warning: Path {dataset_path} not found in HDF5.")
	except Exception as e:
		print(f"Error reading HDF5: {e}")
		return [], []
	if l2_errors:
		print("Successfully computed L2 errors")
	else:
		print("No errors computed.")
	return l2_errors, times_plotted
