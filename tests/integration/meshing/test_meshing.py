"""Testing suite for the ROSALY hydrogel meshing pipeline.

This module provides automated testing functions to verify the generation,
conversion, and tagging sanity of various geometric primitives (Rectangle,
Box, Cylinder, CubeMinusCylinder) and complex anatomical structures (Cornea).

"""

import logging
import time
from pathlib import Path

from rosaly_hydrogels.debug.mesh import (
	get_mesh_object_size_stats,
	tagging_sanity_check,
)
from rosaly_hydrogels.io.mesh import (
	convert_msh_to_xdmf,
	load_mesh_data,
)
from rosaly_hydrogels.mesh_geometries import (
	Bicone,
	BoxGeometry,
	BoxMeshGenerator,
	CorneaGeometry,
	CorneaMeshGenerator,
	CubeMinusCylinderGeometry,
	CubeMinusCylinderMarker,
	CubeMinusCylinderMeshGenerator,
	CylinderGeometry,
	CylinderMeshGenerator,
	Geometry,
	GmshKeys,
	MeshOptions,
	RectangleGeometry,
	RectangleMeshGenerator,
	RefinementZone,
)

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def check_meshing(msh_file: Path, geometry: Geometry, options: MeshOptions) -> None:
	"""Perform a sanity check on a generated mesh file.

	Convert the .msh file to XDMF, load the resulting data, and verify that
	the physical markers match the geometry definition.

	Args:
	    msh_file (Path): Path to the generated Gmsh .msh file.
	    geometry (Geometry): The geometry object used to generate the mesh.
	    options (MeshOptions): The configuration options used for meshing.

	"""
	convert_msh_to_xdmf(msh_file)

	mesh, domains, boundaries, _points = load_mesh_data(msh_file.parent / f"{msh_file.stem}")

	tagging_sanity_check(domains, boundaries, geometry.markers)

	mean, std_dev = get_mesh_object_size_stats(mesh)

	print("-" * 30)
	print(f"Mesh Statistics for: {msh_file.stem}")
	print(f"Mean Element Size:   {mean:.4e}")
	print(f"Std Dev Size:        {std_dev:.4e}")
	print("-" * 30)

	return


def test_meshing_pipeline_rectangle() -> None:
	"""Test the generation and conversion pipeline for a 2D Rectangle."""
	logger.info("Beginning to generate and check the Rectangle meshing process")
	begin_t = time.time()

	geometry = RectangleGeometry(
		length=1e-4,
		width=1e-5,
	)
	options = MeshOptions(
		min_size=2.0e-6,
		max_size=3.0e-6,
		# it is hard to load the quads.
		# Try forcing a "Transfinite" (structured grid) algorithm in Gmsh but triangles are recommended
		generate_quads=False,
		extra_opts={
			GmshKeys.TERMINAL: 1,  # "General.Terminal"
			GmshKeys.OPTIMIZE_NETGEN: 1,  # "Mesh.OptimizeNetgen"
			GmshKeys.ALGORITHM_2D: 6,  # Frontal-Delaunay
			GmshKeys.MSH_VERSION: 2.2,  # Legacy format
		},
	)

	with RectangleMeshGenerator(geometry, options, Path("mesh")) as generator:
		msh_file = generator.generate(mesh_stem_name="rectangle_mesh")

	check_meshing(msh_file, geometry, options)

	logger.info(f"Rectangle Mesh checking completed in {time.time() - begin_t:.2f} seconds.")


def test_meshing_pipeline_box() -> None:
	"""Test the generation and conversion pipeline for a 3D Box."""
	logger.info("Beginning to generate and check the Box meshing process")
	begin_t = time.time()

	geometry = BoxGeometry(
		length=1.5,
		width=1,
		height=0.5,
	)
	options = MeshOptions(
		min_size=2.0e-2,
		max_size=3.0e-2,
		# it is hard to load the quads.
		# Try forcing a "Transfinite" (structured grid) algorithm in Gmsh but triangles are recommended
		generate_quads=False,
		extra_opts={
			GmshKeys.TERMINAL: 1,  # "General.Terminal"
			GmshKeys.OPTIMIZE_NETGEN: 1,  # "Mesh.OptimizeNetgen"
			GmshKeys.ALGORITHM_2D: 6,  # Frontal-Delaunay
			GmshKeys.MSH_VERSION: 2.2,  # Legacy format
		},
	)

	with BoxMeshGenerator(geometry, options, Path("mesh")) as generator:
		msh_file = generator.generate(mesh_stem_name="box_mesh")

	check_meshing(msh_file, geometry, options)

	logger.info(f"Box Mesh checking completed in {time.time() - begin_t:.2f} seconds.")


def test_meshing_pipeline_cylinder() -> None:
	"""Test the generation and conversion pipeline for a 3D Cylinder."""
	logger.info("Beginning to generate and check the Cylinder meshing process")
	begin_t = time.time()

	geometry = CylinderGeometry(
		radius=1.0,
		height=1.5,
	)
	options = MeshOptions(
		min_size=2.0e-2,
		max_size=3.0e-2,
		# it is hard to load the quads.
		# Try forcing a "Transfinite" (structured grid) algorithm in Gmsh but triangles are recommended
		generate_quads=False,
		extra_opts={
			GmshKeys.TERMINAL: 1,  # "General.Terminal"
			GmshKeys.OPTIMIZE_NETGEN: 1,  # "Mesh.OptimizeNetgen"
			GmshKeys.ALGORITHM_2D: 6,  # Frontal-Delaunay
			GmshKeys.MSH_VERSION: 2.2,  # Legacy format
		},
	)

	with CylinderMeshGenerator(geometry, options, Path("mesh")) as generator:
		msh_file = generator.generate(mesh_stem_name="cylinder_mesh")

	check_meshing(msh_file, geometry, options)

	logger.info(f"Cylinder Mesh checking completed in {time.time() - begin_t:.2f} seconds.")


def test_meshing_pipeline_cornea() -> None:
	"""Test the generation, deformation, and conversion pipeline for a Cornea.

	Note:
	    This pipeline is more complex than standard primitives as it involves
	    linear node interpolation based on biconic surface parameters.

	"""
	logger.info("Beginning to generate and check the Cylinder meshing process")
	begin_t = time.time()

	geometry = CorneaGeometry(
		bicone_bot=Bicone(6.5, 5.8, -0.85, -0.65),
		bicone_top=Bicone(7.5, 6.8, -0.7, -0.9),
		a0=5.5,
		b0=5,
		a1=11.85 / 2,
		b1=5.25,
		spacing=0.581,
	)
	options = MeshOptions(
		min_size=1.0e-1,
		max_size=2.0e-1,
		# it is hard to load the quads.
		# Try forcing a "Transfinite" (structured grid) algorithm in Gmsh but triangles are recommended
		generate_quads=False,
		extra_opts={
			GmshKeys.TERMINAL: 1,  # "General.Terminal"
			GmshKeys.OPTIMIZE_NETGEN: 1,  # "Mesh.OptimizeNetgen"
			GmshKeys.ALGORITHM_2D: 6,  # Frontal-Delaunay
			GmshKeys.MSH_VERSION: 2.2,  # Legacy format
		},
	)

	with CorneaMeshGenerator(geometry, options, Path("mesh")) as generator:
		msh_file = generator.generate(mesh_stem_name="cornea_mesh")

	check_meshing(msh_file, geometry, options)

	logger.info(f"Cornea Mesh checking completed in {time.time() - begin_t:.2f} seconds.")


def test_meshing_pipeline_cubeminuscylinder() -> None:
	"""Test the generation and conversion pipeline for a Cube with a cylindrical hole.

	This test verifies:
	    1. Boolean subtraction of a cylinder from a box primitive.
	    2. Application of multiple overlapping local refinement zones (CYL_WALL and TOP).
	    3. Accurate tagging of the internal cylindrical boundary using edge counts.
	    4. Conversion from Gmsh .msh to XDMF format for downstream simulation.
	"""
	logger.info("Beginning to generate and check the CubeMinusCylinder meshing process")
	logger.info("Beginning to generate and check the Cylinder meshing process")
	begin_t = time.time()
	# 1. Define the geometry: A 10x10x10 cube with a central hole
	geometry = CubeMinusCylinderGeometry(
		length=10.0,
		width=10.0,
		height=10.0,
		cyl_center=(5.0, 5.0, 0.0),  # Centered on bottom face
		cyl_vector=(0.0, 0.0, 10.0),  # Extends straight up to top face
		cyl_radius=1.5,
	)

	# 2. Configure multiple refinement zones
	# We want a very fine mesh inside the cylinder and a medium refinement on the top face
	refinements = [
		RefinementZone(
			marker=CubeMinusCylinderMarker.CYL_WALL,
			min_size=0.05,  # Highly refined hole
			dist_min=0.2,  # Constant fine mesh 0.2 units away from wall
			dist_max=2.0,  # Gradually transition to global max_size
		),
		RefinementZone(
			marker=CubeMinusCylinderMarker.TOP,
			min_size=0.3,  # Medium refinement on the top surface
			dist_min=0.1,
			dist_max=1.5,
		),
	]

	# 3. Setup Mesh Options
	options = MeshOptions(
		min_size=0.05,  # Global minimum (if no refinements apply)
		max_size=3.0,  # Global maximum
		refinements=refinements,
	)

	# 4. Generate the mesh
	with CubeMinusCylinderMeshGenerator(geometry=geometry, options=options, output_dir=Path("./output")) as generator:
		msh_file = generator.generate("refined_cube_hole")

	check_meshing(msh_file, geometry, options)

	logger.info(f"Cylinder Mesh checking completed in {time.time() - begin_t:.2f} seconds.")


if __name__ == "__main__":
	test_meshing_pipeline_rectangle()
	test_meshing_pipeline_box()
	test_meshing_pipeline_cylinder()
	test_meshing_pipeline_cornea()
	test_meshing_pipeline_cubeminuscylinder()
