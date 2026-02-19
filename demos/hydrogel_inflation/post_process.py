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


def plot_3d_final_evolution(
	dat_file: str | Path,
	length: float,
	radius: float,
	y_c: float,
	z_c: float,
	n_pts: int = 20,
	magnify_factor: Any = "auto",
	output_folder: Path = Path("./coupled_plots"),
) -> None:
	"""Génère un GIF 3D de l'inflation avec couleur basée sur l'amplitude du déplacement."""
	import os

	# --- 1. PARSING ---
	my_column_names = ["t"]
	labels = ["top", "bottom", "front", "back"]
	for label in labels:
		for i in range(n_pts):
			my_column_names.append(f"disp_cyl_{label}_{i}_0")
			my_column_names.append(f"disp_cyl_{label}_{i}_1")
			my_column_names.append(f"disp_cyl_{label}_{i}_2")

	if Path(dat_file).exists():
		df = pd.read_csv(
			dat_file,
			sep=r"\s+",
			skiprows=1,
			names=my_column_names,
		)
	else:
		print(f"Erreur : Le fichier {dat_file} est introuvable.")
		return

	# --- 2. GÉOMÉTRIE ---
	x_ref = np.linspace(0, length, n_pts)
	refs = {
		"top": [y_c, z_c + radius],
		"bottom": [y_c, z_c - radius],
		"front": [y_c + radius, z_c],
		"back": [y_c - radius, z_c],
	}

	# Maillage du cylindre gris (référence)
	u_surf = np.linspace(0, 2 * np.pi, 30)
	x_surf = np.linspace(0, length, 15)
	u_grid, x_grid = np.meshgrid(u_surf, x_surf)
	ref_x_mesh = x_grid
	ref_y_mesh = y_c + radius * np.cos(u_grid)
	ref_z_mesh = z_c + radius * np.sin(u_grid)

	# --- 3. CALCUL AMPLITUDE & MAGNIFICATION ---
	t_final_idx = len(df) - 1
	last_step = df.iloc[t_final_idx]

	amplitudes = {}
	max_overall_disp = 0.0

	for label in labels:
		uy = np.array([last_step[f"disp_cyl_{label}_{i}_1"] for i in range(n_pts)])
		uz = np.array([last_step[f"disp_cyl_{label}_{i}_2"] for i in range(n_pts)])
		amp = np.sqrt(uy**2 + uz**2)
		amplitudes[label] = amp
		max_overall_disp = max(max_overall_disp, amp.max())

	if magnify_factor == "auto":
		print("--- Diagnostics Physiques ---")
		print(f"Max radial displacement: {max_overall_disp:.2e} m")
		if max_overall_disp > 1e-15:
			magnify_factor = (radius * 0.4) / max_overall_disp
			magnify_factor = np.clip(magnify_factor, 1.0, 1e6)
			print(f"Auto-magnification: x{magnify_factor:.2f}")
		else:
			magnify_factor = 1.0

	# --- 4. VISUALISATION ---
	norm = Normalize(vmin=0, vmax=max_overall_disp)
	cmap = cm.plasma
	rot_folder = output_folder / "final_state_rotation"
	rot_folder.mkdir(parents=True, exist_ok=True)

	angles = np.arange(0, 360, 15)
	for angle in angles:
		fig = plt.figure(figsize=(10, 8))
		ax = fig.add_subplot(111, projection="3d")

		# Cylindre gris (référence)
		ax.plot_wireframe(
			ref_x_mesh,
			ref_y_mesh,
			ref_z_mesh,
			color="black",
			alpha=0.3,
			linewidths=0.5,
			rstride=2,
			cstride=2,
		)

		for label in labels:
			ux = np.array([last_step[f"disp_cyl_{label}_{i}_0"] for i in range(n_pts)])
			uy = np.array([last_step[f"disp_cyl_{label}_{i}_1"] for i in range(n_pts)])
			uz = np.array([last_step[f"disp_cyl_{label}_{i}_2"] for i in range(n_pts)])
			amp = amplitudes[label]

			curr_x = x_ref + ux * magnify_factor
			curr_y = refs[label][0] + uy * magnify_factor
			curr_z = refs[label][1] + uz * magnify_factor

			for k in range(n_pts - 1):
				ax.plot(curr_x[k : k + 2], curr_y[k : k + 2], curr_z[k : k + 2], color=cmap(norm(amp[k])), lw=3)

		# Style et Colorbar
		mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
		cb = plt.colorbar(mappable, ax=ax, shrink=0.5, aspect=10, pad=0.1)
		cb.set_label("Displacement Magnitude [m]")

		ax.set_xlim(0, length)
		ax.set_ylim(y_c - 5 * radius, y_c + 5 * radius)
		ax.set_zlim(z_c - 5 * radius, z_c + 5 * radius)
		ax.view_init(elev=25, azim=angle)
		ax.set_title(f"Inflation (Magnification: x{magnify_factor:.1f})")

		plt.savefig(rot_folder / f"rot_{angle:03d}.png")
		plt.close()

	# --- 5. GÉNÉRATION GIF ---
	gif_path = rot_folder / "inflation_magnitude.gif"
	with imageio.get_writer(gif_path, mode="I", duration=0.1) as writer:
		for angle in angles:
			img_p = rot_folder / f"rot_{angle:03d}.png"
			writer.append_data(imageio.imread(img_p))
			if os.path.exists(img_p):
				os.remove(img_p)

	print(f"GIF généré avec succès : {gif_path}")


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
	"""Génère un GIF de 5s et conserve les frames PNG de l'évolution du hydrogel.

	La vue est orientée selon un angle léger sur le plan X-Z avec un affichage
	scientifique des axes et une comparaison avec l'état initial.

	Args:
		dat_file (str | Path): Chemin vers le fichier .dat contenant les déplacements.
		length (float): Longueur du cylindre.
		radius (float): Rayon initial du cylindre.
		y_c (float): Coordonnée Y du centre du cylindre.
		z_c (float): Coordonnée Z du centre du cylindre.
		n_pts (int, optional): Nombre de points discrétisés le long de l'axe X. Defaults to 20.
		n_ellipses (int, optional): Nombre d'anneaux transversaux à afficher. Defaults to 15.
		frame_step (int, optional): Pas d'échantillonnage des lignes du fichier .dat. Defaults to 1.
		magnify_factor (Any, optional): Facteur d'amplification des déplacements. Defaults to "auto".
		output_folder (Path, optional): Dossier de sortie. Defaults to Path("./coupled_plots").
	"""
	# --- 1. PARSING ---
	my_column_names = ["t"]
	labels = ["top", "bottom", "front", "back"]
	for label in labels:
		for i in range(n_pts):
			my_column_names.append(f"disp_cyl_{label}_{i}_0")
			my_column_names.append(f"disp_cyl_{label}_{i}_1")
			my_column_names.append(f"disp_cyl_{label}_{i}_2")

	df = pd.read_csv(dat_file, sep=r"\s+", skiprows=1, names=my_column_names)
	df_sampled = df.iloc[::frame_step].copy()

	# --- 2. GÉOMÉTRIE & MAGNIFICATION ---
	x_ref = np.linspace(0, length, n_pts)
	theta = np.linspace(0, 2 * np.pi, 100)
	refs_coords = {
		"top": [y_c, z_c + radius],
		"bottom": [y_c, z_c - radius],
		"front": [y_c + radius, z_c],
		"back": [y_c - radius, z_c],
	}

	last_step = df.iloc[-1]
	max_overall_disp = 0.0
	for label in labels:
		uy = np.array([last_step[f"disp_cyl_{label}_{i}_1"] for i in range(n_pts)])
		uz = np.array([last_step[f"disp_cyl_{label}_{i}_2"] for i in range(n_pts)])
		max_overall_disp = max(max_overall_disp, np.sqrt(uy**2 + uz**2).max())

	if magnify_factor == "auto":
		magnify_factor = (radius * 0.4) / max_overall_disp if max_overall_disp > 1e-15 else 1.0

	norm = Normalize(vmin=0, vmax=max_overall_disp)
	cmap = cm.plasma

	# Création d'un sous-dossier spécifique pour les frames PNG
	evo_folder = output_folder / "png_frames_xz_angled"
	evo_folder.mkdir(parents=True, exist_ok=True)

	# --- 3. TRACÉ ---
	def save_frame(row: pd.Series, t_idx: int, save_path: Path) -> None:
		fig = plt.figure(figsize=(14, 9))
		ax = fig.add_subplot(111, projection="3d")

		# A. RÉFÉRENCE INITIALE (Wireframe Gris)
		for label, coord in refs_coords.items():
			ax.plot(
				x_ref,
				np.full_like(x_ref, coord[0]),
				np.full_like(x_ref, coord[1]),
				color="gray",
				linestyle="--",
				lw=1.2,
				alpha=0.4,
				zorder=1,
			)

		# B. ÉTAT DÉFORMÉ
		for label in labels:
			ux = np.array([row[f"disp_cyl_{label}_{i}_0"] for i in range(n_pts)])
			uy = np.array([row[f"disp_cyl_{label}_{i}_1"] for i in range(n_pts)])
			uz = np.array([row[f"disp_cyl_{label}_{i}_2"] for i in range(n_pts)])
			amp = np.sqrt(uy**2 + uz**2)
			ax.plot(
				x_ref + ux * magnify_factor,
				refs_coords[label][0] + uy * magnify_factor,
				refs_coords[label][1] + uz * magnify_factor,
				color=cmap(norm(amp.max())),
				lw=3.5,
				zorder=3,
			)

		# C. ELLIPSES (INITIALE vs ACTUELLE)
		ellipse_indices = np.linspace(0, n_pts - 1, n_ellipses, dtype=int)
		for idx in ellipse_indices:
			# Ellipse initiale
			ax.plot(
				np.full_like(theta, x_ref[idx]),
				y_c + radius * np.cos(theta),
				z_c + radius * np.sin(theta),
				color="dimgray",
				alpha=0.3,
				lw=1.0,
				linestyle=":",
				zorder=2,
			)

			# Ellipse déformée
			uy_vals = [row[f"disp_cyl_{lbl}_{idx}_1"] for lbl in labels]
			uz_vals = [row[f"disp_cyl_{lbl}_{idx}_2"] for lbl in labels]
			c_y, c_z = y_c + (sum(uy_vals) / 4) * magnify_factor, z_c + (sum(uz_vals) / 4) * magnify_factor
			r_y = (
				radius + (abs(row[f"disp_cyl_front_{idx}_1"]) + abs(row[f"disp_cyl_back_{idx}_1"])) / 2 * magnify_factor
			)
			r_z = (
				radius + (abs(row[f"disp_cyl_top_{idx}_2"]) + abs(row[f"disp_cyl_bottom_{idx}_2"])) / 2 * magnify_factor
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

		# CONFIGURATION DES AXES
		ax.view_init(elev=15, azim=-75)
		ax.set_xlim(0, length)
		ax.set_ylim(y_c - 3 * radius, y_c + 3 * radius)
		ax.set_zlim(z_c - 3 * radius, z_c + 3 * radius)

		# Écriture Scientifique
		for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
			formatter = ScalarFormatter(useOffset=False, useMathText=True)
			formatter.set_scientific(True)
			formatter.set_powerlimits((-1, 1))
			axis.set_major_formatter(formatter)
			axis.get_offset_text().set_fontsize(12)

		ax.tick_params(axis="both", which="major", labelsize=12)
		ax.set_xlabel("X (Length)", fontsize=14, labelpad=15)
		ax.set_ylabel("Y", fontsize=14, labelpad=15)
		ax.set_zlabel("Z", fontsize=14, labelpad=15)

		mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
		cb = plt.colorbar(mappable, ax=ax, shrink=0.6, aspect=20, pad=0.1)
		cb.set_label("Displacement [m]", fontsize=13)

		plt.title(f"Time: {row['t']:.3f}s | Mag: x{magnify_factor:.1f}", fontsize=18, fontweight="bold", pad=25)
		plt.savefig(save_path, bbox_inches="tight")
		plt.close()

	# --- 4. GÉNÉRATION ---
	frames = []
	num_frames = len(df_sampled)
	duration_per_frame = 5.0 / num_frames

	print(f"Génération de {num_frames} frames dans : {evo_folder}")
	for i, (_idx, row) in enumerate(df_sampled.iterrows()):
		# Nom de fichier basé sur le temps réel pour faciliter le post-traitement manuel
		p = evo_folder / f"time_{row['t']:.3f}s_frame_{i:04d}.png"
		save_frame(row, i, p)
		frames.append(p)

	gif_path = output_folder / "hydrogel_final_5s.gif"
	with imageio.get_writer(gif_path, mode="I", duration=duration_per_frame) as writer:
		for p in frames:
			writer.append_data(imageio.imread(p))

	print(f"GIF généré : {gif_path}")
	print(f"Toutes les images individuelles ont été conservées dans : {evo_folder}")

	# --- CALCUL DES DÉPLACEMENTS AUX EXTRÉMITÉS (Dernier pas de temps) ---
	last_row = df.iloc[-1]

	def get_max_radial_at(node_idx: Any):
		radials = []
		for label in labels:
			uy = last_row[f"disp_cyl_{label}_{node_idx}_1"]
			uz = last_row[f"disp_cyl_{label}_{node_idx}_2"]
			radials.append(np.sqrt(uy**2 + uz**2))
		return max(radials)

	disp_x0 = get_max_radial_at(0)
	disp_xl = get_max_radial_at(n_pts - 1)

	print("-" * 30)
	print(f"Résultats finaux (t = {last_row['t']:.3f}s) :")
	print(f"  > Magnitude radiale max à x=0 : {disp_x0:.4e} m")
	print(f"  > Magnitude radiale max à x=L : {disp_xl:.4e} m")
	print("-" * 30)
