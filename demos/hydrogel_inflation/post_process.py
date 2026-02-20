"""Plot utilities."""
# Use plt.show() only if in an interactive environment
# plt.show()

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter

# headless
matplotlib.use("Agg")


def plot_3d_xz_angled_evolution(
	dat_file: str | Path,
	length: float,
	radius: float,
	y_c: float,
	z_c: float,
	n_pts: int = 20,
	n_ellipses: int = 15,
	frame_step: int = 1,
	magnify_factor: Any = "auto",
	output_folder: Path = Path("./coupled_plots"),
) -> None:
	r"""Generates dual 3D evolution GIFs for displacement and local strain.

	This function reconstructs the microchannel deformation and calculates the
	local radial strain :math:`\epsilon_\theta(x)` along the channel.
	It produces two GIFs and two folders of PNG frames, including the
	un-deformed reference state and transversal ellipses.

	**Local Radial Strain Calculation:**

	.. math::

	   \epsilon_\theta(x) = \frac{|u_{r, top}| + |u_{r, bottom}| + |u_{r, front}| + |u_{r, back}|}{4 R_0} \times 100

	Args:
	    dat_file (str | Path): Path to the .dat file.
	    length (float): Longitudinal dimension of the channel.
	    radius (float): Initial reference radius :math:`R_0`.
	    y_c (float): Y-coordinate of the center.
	    z_c (float): Z-coordinate of the center.
	    n_pts (int): Number of points along X.
	    n_ellipses (int): Number of transversal rings to display.
	    frame_step (int): Time-step sampling rate.
	    magnify_factor (Any): Scaling factor or "auto".
	    output_folder (Path): Root directory for outputs.
	"""
	plt.switch_backend("Agg")
	plt.rcParams["figure.max_open_warning"] = 0
	# --- 1. PARSING & PRE-PROCESSING ---
	my_column_names = ["t", "mean_radial_strain"]
	labels = ["top", "bottom", "front", "back"]
	for label in labels:
		for i in range(n_pts):
			my_column_names.extend([f"disp_cyl_{label}_{i}_0", f"disp_cyl_{label}_{i}_1", f"disp_cyl_{label}_{i}_2"])

	df = pd.read_csv(dat_file, sep=r"\s+", skiprows=1, names=my_column_names)
	df = df.sort_values("t").reset_index(drop=True)
	t_actual_max = df["t"].max()

	# Pre-compute local strain matrix (time x n_pts)
	u_radial_sum = np.zeros((len(df), n_pts))
	for i in range(n_pts):
		u_radial_sum[:, i] = (
			df[f"disp_cyl_top_{i}_2"].abs()
			+ df[f"disp_cyl_bottom_{i}_2"].abs()
			+ df[f"disp_cyl_front_{i}_1"].abs()
			+ df[f"disp_cyl_back_{i}_1"].abs()
		)
	local_strain_matrix = (u_radial_sum / (4 * radius)) * 100

	# Pre-compute max displacement per row for scaling/stats
	# For simplicity in global scaling, check all cardinal lines
	max_disp_global = 0.0
	for label in labels:
		uy = df[[f"disp_cyl_{label}_{i}_1" for i in range(n_pts)]].values
		uz = df[[f"disp_cyl_{label}_{i}_2" for i in range(n_pts)]].values
		mags = np.sqrt(uy**2 + uz**2)
		max_disp_global = max(max_disp_global, np.max(mags))

	if magnify_factor == "auto":
		magnify_factor = (radius * 0.4) / max_disp_global if max_disp_global > 1e-15 else 1.0

	# Normalizations
	norm_disp = Normalize(vmin=0, vmax=max_disp_global if max_disp_global > 0 else 1.0)
	norm_strain = Normalize(vmin=0, vmax=np.max(local_strain_matrix) if np.max(local_strain_matrix) > 0 else 1.0)

	# --- 2. DIRECTORY SETUP ---
	evo_folder_disp = output_folder / "png_frames_disp"
	evo_folder_strain = output_folder / "png_frames_strain"
	for folder in [evo_folder_disp, evo_folder_strain]:
		folder.mkdir(parents=True, exist_ok=True)

	# Geometry constants
	x_ref = np.linspace(0, length, n_pts)
	theta = np.linspace(0, 2 * np.pi, 100)
	refs_coords = {
		"top": [y_c, z_c + radius],
		"bottom": [y_c, z_c - radius],
		"front": [y_c + radius, z_c],
		"back": [y_c - radius, z_c],
	}
	ellipse_indices = np.linspace(0, n_pts - 1, n_ellipses, dtype=int)

	# --- 3. DUAL PLOTTING LOOP ---
	df_sampled = df.iloc[::frame_step].copy()
	print(f"Generating frames for {len(df_sampled)} time steps...")

	for idx_row, row in df_sampled.iterrows():
		for mode in ["displacement", "strain"]:
			fig = plt.figure(figsize=(14, 9))
			ax = fig.add_subplot(111, projection="3d")

			curr_norm = norm_disp if mode == "displacement" else norm_strain
			curr_cmap = cm.plasma if mode == "displacement" else cm.viridis
			curr_folder = evo_folder_disp if mode == "displacement" else evo_folder_strain

			# A. REFERENCE STATE (Gray Dashed)
			for label, coord in refs_coords.items():
				ax.plot(
					x_ref,
					np.full_like(x_ref, coord[0]),
					np.full_like(x_ref, coord[1]),
					color="gray",
					linestyle="--",
					lw=1.2,
					alpha=0.3,
					zorder=1,
				)

			# B. DEFORMED STATE (Local Color Segments)
			for label in labels:
				ux = np.array([row[f"disp_cyl_{label}_{i}_0"] for i in range(n_pts)])
				uy = np.array([row[f"disp_cyl_{label}_{i}_1"] for i in range(n_pts)])
				uz = np.array([row[f"disp_cyl_{label}_{i}_2"] for i in range(n_pts)])

				# Determine colors
				if mode == "displacement":
					val_to_color = np.sqrt(uy**2 + uz**2)
				else:
					val_to_color = local_strain_matrix[idx_row, :]

				colors = curr_cmap(curr_norm(val_to_color))

				for j in range(n_pts - 1):
					ax.plot(
						x_ref[j : j + 2] + ux[j : j + 2] * magnify_factor,
						refs_coords[label][0] + uy[j : j + 2] * magnify_factor,
						refs_coords[label][1] + uz[j : j + 2] * magnify_factor,
						color=colors[j],
						lw=3.5,
						zorder=3,
					)

			# C. ELLIPSES (Reference vs Deformed)
			for idx in ellipse_indices:
				# Reference ring
				ax.plot(
					np.full_like(theta, x_ref[idx]),
					y_c + radius * np.cos(theta),
					z_c + radius * np.sin(theta),
					color="dimgray",
					alpha=0.2,
					lw=1.0,
					linestyle=":",
					zorder=2,
				)

				# Deformed ring (Average radial expansion for the ring shape)
				uy_vals = [row[f"disp_cyl_{lbl}_{idx}_1"] for lbl in labels]
				uz_vals = [row[f"disp_cyl_{lbl}_{idx}_2"] for lbl in labels]
				c_y = y_c + (sum(uy_vals) / 4) * magnify_factor
				c_z = z_c + (sum(uz_vals) / 4) * magnify_factor

				# Local magnified radii
				r_y = (
					radius
					+ (abs(row[f"disp_cyl_front_{idx}_1"]) + abs(row[f"disp_cyl_back_{idx}_1"])) / 2 * magnify_factor
				)
				r_z = (
					radius
					+ (abs(row[f"disp_cyl_top_{idx}_2"]) + abs(row[f"disp_cyl_bottom_{idx}_2"])) / 2 * magnify_factor
				)

				ax.plot(
					np.full_like(theta, x_ref[idx] + row[f"disp_cyl_top_{idx}_0"] * magnify_factor),
					c_y + r_y * np.cos(theta),
					c_z + r_z * np.sin(theta),
					color="black",
					alpha=0.4,
					lw=1.2,
					zorder=4,
				)

			# Formatting
			ax.view_init(elev=15, azim=-75)
			ax.set_xlim(0, length)
			ax.set_ylim(y_c - 3 * radius, y_c + 3 * radius)
			ax.set_zlim(z_c - 3 * radius, z_c + 3 * radius)
			for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
				formatter = ScalarFormatter(useMathText=True)
				formatter.set_scientific(True)
				formatter.set_powerlimits((-2, 2))  # Triggered if numbers are < 10^-3 or > 10^3
				axis.set_major_formatter(formatter)

			mappable = cm.ScalarMappable(norm=curr_norm, cmap=curr_cmap)
			plt.colorbar(mappable, ax=ax, shrink=0.5, pad=0.1).set_label(
				"Displacement Magnitude [m]" if mode == "displacement" else "Local Strain [%]"
			)
			plt.title(f"Time: {row['t']:.3f}s | {mode.upper()}", fontweight="bold")

			plt.savefig(curr_folder / f"frame_{idx_row:04d}.png", bbox_inches="tight", dpi=100)
			plt.close(fig)
			plt.close("all")
			fig.clf()
		print(f"[Post-Proc] Step {idx_row} generated at t={row['t']:.3f}s", flush=True)

	# --- 4. ASSEMBLE GIFS ---
	for mode, folder in [("displacement", evo_folder_disp), ("strain", evo_folder_strain)]:
		# Get all PNG files, sorted numerically/alphabetically
		png_files = sorted(list(folder.glob("*.png")))

		if not png_files:
			print(f"Warning: No frames found in {folder}")
			continue

		# Load images as NumPy arrays
		image_data = [imageio.imread(str(p)) for p in png_files]

		gif_path = output_folder / f"hydrogel_{mode}_evolution.gif"

		# duration is in seconds per frame.
		# For a 5s GIF with N frames, use duration = 5.0 / len(image_data)
		frame_duration = 5.0 / len(image_data)

		# Use mimsave with explicit format and duration
		imageio.mimsave(
			str(gif_path),
			image_data,  # type: ignore
			format="GIF",  # type: ignore
			duration=frame_duration,
			loop=0,  # 0 means infinite loop
		)
		print(f"GIF generated: {gif_path}")

	# --- 5. END OF STEP ANALYSIS ---
	step_end_times = [0.5, 1.0, 1.5]
	print(f"\n--- Analysis at Step Endpoints (Global Scaling: x{magnify_factor:.2f}) ---")
	for target_t in step_end_times:
		if target_t > t_actual_max + 1e-6:
			continue
		idx = (df["t"] >= target_t - 1e-6).idxmax()
		row_s = df.iloc[idx]

		# Max radial displacement magnitude at this time step
		u_rad_mags = []
		for lbl in labels:
			uy_s = row_s[[f"disp_cyl_{lbl}_{i}_1" for i in range(n_pts)]].values
			uz_s = row_s[[f"disp_cyl_{lbl}_{i}_2" for i in range(n_pts)]].values
			u_rad_mags.append(np.max(np.sqrt(uy_s**2 + uz_s**2)))

		max_d = max(u_rad_mags)
		max_s = np.max(local_strain_matrix[idx, :])

		print(f"Time {row_s['t']:.3f}s:")
		print(f"  > Max Displacement: {max_d:.4e} m")
		print(f"  > Max Local Strain: {max_s:.4f} %")
		print("-" * 45)


def plot_3aiii_dynamics(
	dat_file: str | Path,
	output_folder: Path = Path("./plots"),
) -> None:
	"""Robustly reproduces Fig 3aiii with phase markers."""
	try:
		df = pd.read_csv(dat_file, sep=r"\s+", skiprows=1, header=None)
	except Exception as e:
		print(f"Error loading data: {e}")
		return

	# 1. Extract columns by position
	time_data = df.iloc[:, 0]
	strain_percent = (df.iloc[:, 1]) * 100

	# 2. Setup Phase Markers (from your UserInputs.steps)
	# Ramp ends at 0.5s, Sustain ends at 0.5 + 2 = 2.5s, Relax ends at 2.5 + 1.0 = 3.5s
	phases = [0.5, 1.0]

	# 3. Plotting
	_fig, ax1 = plt.subplots(figsize=(8, 5))
	color_strain = "midnightblue"

	ax1.plot(time_data, strain_percent, color=color_strain, lw=2.5, label="Strain")

	# Add vertical phase lines
	for p in phases:
		ax1.axvline(x=p, color="gray", linestyle="--", alpha=0.7, lw=1.2)

	# Label phases
	ax1.text(0.25, ax1.get_ylim()[1] * 0.05, "Ramp", horizontalalignment="center", alpha=0.6)
	ax1.text(0.75, ax1.get_ylim()[1] * 0.05, "Sustain", horizontalalignment="center", alpha=0.6)
	ax1.text(1.25, ax1.get_ylim()[1] * 0.05, "Relax", horizontalalignment="center", alpha=0.6)

	ax1.set_xlabel("Time [s]", fontsize=12)
	ax1.set_ylabel(r"Radial Strain $\epsilon$ [%]", color=color_strain, fontsize=12, fontweight="bold")

	ax1.set_ylim(0, min(10, np.max(strain_percent) * 1.2))
	ax1.grid(True, linestyle=":", alpha=0.4)

	plt.title("Dessalles et al. Reproduction: Hydrogel Dilation Phases", pad=15)

	output_folder.mkdir(parents=True, exist_ok=True)
	plt.savefig(output_folder / "fig_3aiii_dynamics_phases.png", dpi=300)
	plt.close()
	print(f"Plot with phase markers saved to: {output_folder / 'fig_3aiii_dynamics_phases.png'}")
