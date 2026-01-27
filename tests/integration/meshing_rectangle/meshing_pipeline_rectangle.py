# ------------------------------------#
# Author:        Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Fund:          ANR ROSALY           #
# Date:          18-12-2025           #
# ------------------------------------#

import logging
from pathlib import Path

from rosaly_hydrogels.io.mesh import (
	convert_msh_to_xdmf,
	get_element_size_stats_legacy,
	load_mesh_data,
)
from rosaly_hydrogels.mesh_geometries import (
	GmshKeys,
	MeshOptions,
	RectangleGeometry,
	RectangleMeshGenerator,
)

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_meshing_pipeline():
	geometry_config = RectangleGeometry(
		length=1e-4,
		width=1e-5,
	)

	lc = geometry_config.length / 50.0

	project_prefix = Path("tests/integration/meshing_rectangle")
	mesh_folder = project_prefix / "mesh"

	options = MeshOptions(
		min_size=lc,
		max_size=lc,
		generate_quads=False,  # it is hard to load the quads. try forcing a "Transfinite" (structured grid) algorithm in Gmsh but triangles are recommended
		extra_opts={
			GmshKeys.TERMINAL: 0,  # "General.Terminal"
			GmshKeys.OPTIMIZE_NETGEN: 1,  # "Mesh.OptimizeNetgen"
			GmshKeys.ALGORITHM_2D: 6,  # Frontal-Delaunay
			GmshKeys.MSH_VERSION: 2.2,  # Legacy format
		},
	)

	with RectangleMeshGenerator(geometry_config, options, mesh_folder) as generator:
		msh_file = generator.generate(filename=Path("rectangle_mesh"))

	try:
		convert_msh_to_xdmf(msh_file, prune_z=True)
	except ValueError as e:
		print(f"Configuration Error: {e}")
	except Exception as e:
		print(f"Meshio Error: {e}")

	xdmf_domain_path = str(msh_file.parent / f"{msh_file.stem}")

	mesh, domains, boundaries, points = load_mesh_data(xdmf_domain_path, geometry_config.markers)

	stats = get_element_size_stats_legacy(mesh)

	print("-" * 30)
	print(f"Mesh Statistics for: {msh_file.stem}")
	print(f"Mean Element Size:   {stats['mean_h']:.4e}")
	print(f"Std Dev Size:        {stats['std_dev_h']:.4e}")
	print("-" * 30)


if __name__ == "__main__":
	import time

	begin_t = time.time()
	run_meshing_pipeline()
	logger.info(f"Process completed in {time.time() - begin_t:.2f} seconds.")
