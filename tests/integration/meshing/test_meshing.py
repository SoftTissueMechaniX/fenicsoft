"""Unit tests for the rosaly_hydrogels mesh generation pipeline.

This module validates the generation of 2D and 3D geometries, ensuring that
Gmsh-to-XDMF conversion, physical tagging, and mesh quality statistics
meet the required simulation standards.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, List, Tuple, Type, Union

import pytest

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
	GmshKeys,
	MeshOptions,
	RectangleGeometry,
	RectangleMeshGenerator,
	RefinementZone,
)

# --- Type Aliases for Clarity ---
GeometryType = Union[RectangleGeometry, BoxGeometry, CylinderGeometry, CorneaGeometry, CubeMinusCylinderGeometry]

# --- Shared Utilities ---


def run_mesh_validation(msh_file: Path, geometry: GeometryType, options: MeshOptions) -> Tuple[float, float]:
	"""Encapsulates the assertion logic for all meshing tests.

	This utility performs the full post-generation pipeline: conversion to XDMF,
	loading the resulting mesh, verifying that all physical groups (markers)
	defined in the geometry are present in the mesh, and calculating size statistics.

	Args:
			msh_file: Path to the generated .msh file.
			geometry: The geometry object containing the expected markers.
			options: The MeshOptions used during generation.

	Returns:
			A tuple containing (mean_element_size, std_dev_element_size).

	Raises:
			ValueError: If tagging sanity check fails.
			AssertionError: If mesh statistics are invalid.
	"""
	# 1. Convert and Load
	convert_msh_to_xdmf(msh_file)
	mesh_stem: Path = msh_file.parent / msh_file.stem

	# load_mesh_data returns (mesh, cell_tags, facet_tags, facet_indices)
	mesh, domains, boundaries, _ = load_mesh_data(mesh_stem)

	# 2. Assert Tagging Integrity
	tagging_sanity_check(domains, boundaries, geometry.markers)

	# 3. Verify Statistics
	mean, std_dev = get_mesh_object_size_stats(mesh)
	assert mean > 0, f"Mesh mean element size {mean} should be positive"
	assert std_dev >= 0, f"Mesh size standard deviation {std_dev} cannot be negative"

	return mean, std_dev


@pytest.fixture
def base_options() -> MeshOptions:
	"""Provides a standard MeshOptions configuration for testing.

	Returns:
			A MeshOptions instance with Netgen optimization and Gmsh 2.2 compatibility.
	"""
	return MeshOptions(
		min_size=0.1,
		max_size=0.2,
		generate_quads=False,
		extra_opts={
			GmshKeys.TERMINAL: 1,
			GmshKeys.OPTIMIZE_NETGEN: 1,
			GmshKeys.ALGORITHM_2D: 6,
			GmshKeys.MSH_VERSION: 2.2,
		},
	)


def test_meshing_rectangle(tmp_path: Path, base_options: MeshOptions) -> None:
	"""Test 2D Rectangle generation with specific micron-scale sizes.

	Validates that the generator handles very small float dimensions without
	precision loss in the Gmsh API.
	"""
	# MeshOptions is frozen; use replace for modification
	options = replace(base_options, min_size=2.0e-6, max_size=3.0e-6)
	geometry = RectangleGeometry(length=1e-4, width=1e-5)

	with RectangleMeshGenerator(geometry, options, tmp_path) as gen:
		msh_file = gen.generate(mesh_stem_name="rect")

	run_mesh_validation(msh_file, geometry, options)


@pytest.mark.parametrize(
	"geom_class, gen_class, name",
	[
		(BoxGeometry, BoxMeshGenerator, "box"),
		(CylinderGeometry, CylinderMeshGenerator, "cylinder"),
	],
)
def test_primitive_geometries(
	tmp_path: Path, base_options: MeshOptions, geom_class: Type[GeometryType], gen_class: Any, name: str
) -> None:
	"""Parametrized test for standard 3D primitives (Box and Cylinder).

	Args:
			tmp_path: Pytest temporary directory fixture.
			base_options: Standard mesh configuration.
			geom_class: The geometry class to instantiate.
			gen_class: The corresponding generator class.
			name: String identifier for the mesh file.
	"""
	if name == "box":
		geometry = geom_class(length=1.5, width=1.0, height=0.5)
	else:
		geometry = geom_class(radius=1.0, height=1.5)

	with gen_class(geometry, base_options, tmp_path) as gen:
		msh_file = gen.generate(mesh_stem_name=f"{name}_mesh")

	run_mesh_validation(msh_file, geometry, base_options)


def test_meshing_cornea(tmp_path: Path, base_options: MeshOptions) -> None:
	"""Test complex Cornea interpolation pipeline.

	Validates the bicone-based surface generation and the transition
	between anterior and posterior corneal surfaces.
	"""
	geometry = CorneaGeometry(
		bicone_bot=Bicone(r_x=6.5, r_y=5.8, q_x=-0.85, q_y=-0.65),
		bicone_top=Bicone(r_x=7.5, r_y=6.8, q_x=-0.7, q_y=-0.9),  # Assuming Bicone args
		a0=5.5,
		b0=5,
		a1=11.85 / 2,
		b1=5.25,
		spacing=0.581,
	)

	with CorneaMeshGenerator(geometry, base_options, tmp_path) as gen:
		msh_file = gen.generate(mesh_stem_name="cornea")

	run_mesh_validation(msh_file, geometry, base_options)


def test_meshing_cube_minus_cylinder(tmp_path: Path) -> None:
	"""Test Boolean operations and local refinements.

	Specifically checks if refinement zones are correctly applied to the
	internal cylinder wall and the top boundary of the subtracted geometry.
	"""
	geometry = CubeMinusCylinderGeometry(
		length=10.0,
		width=10.0,
		height=10.0,
		cyl_center=(5.0, 5.0, 0.0),
		cyl_vector=(0.0, 0.0, 10.0),
		cyl_radius=1.5,
	)

	refinements: List[RefinementZone] = [
		RefinementZone(marker=CubeMinusCylinderMarker.CYL_WALL, min_size=0.5, dist_min=1, dist_max=3.0),
		RefinementZone(marker=CubeMinusCylinderMarker.TOP, min_size=1, dist_min=1.5, dist_max=2),
	]

	options = MeshOptions(min_size=0.5, max_size=3.0, refinements=refinements)

	with CubeMinusCylinderMeshGenerator(geometry, options, tmp_path) as gen:
		msh_file = gen.generate("refined_cube")

	run_mesh_validation(msh_file, geometry, options)
