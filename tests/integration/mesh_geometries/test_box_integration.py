"""Integration tests for the Box mesh generation.

Validates the full pipeline from Gmsh box creation to physical group
tagging and .msh file export.
"""

from pathlib import Path

import gmsh

from rosaly_hydrogels.mesh_geometries.box import BoxGeometry, BoxMarker, BoxMeshGenerator
from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions


def test_box_mesh_generation_flow(tmp_path: Path) -> None:
	"""Test the complete generation and tagging of a 3D box mesh.

	This ensures that all 7 physical groups (6 faces + 1 volume) are
	correctly identified by Gmsh.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	geom = BoxGeometry(length=1.0, width=1.0, height=1.0)
	opts = MeshOptions(min_size=0.5, max_size=0.5)

	generator = BoxMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("unit_box")

		# Verify file creation
		assert msh_path.exists()

		# Verify tagging: We expect 6 surfaces (dim 2) and 1 volume (dim 3)
		# Note: Physical groups are (dim, tag)
		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		vol_groups = gmsh.model.getPhysicalGroups(dim=3)

		assert len(surf_groups) == 6
		assert len(vol_groups) == 1

		# Check specific tag: BoxMarker.TOP
		# The name in Gmsh should match the Enum member name
		top_tag = BoxMarker.TOP.value
		assert any(g[1] == top_tag for g in surf_groups)

		name = gmsh.model.getPhysicalName(2, top_tag)
		assert name == "TOP"


def test_box_deform_placeholder(tmp_path: Path) -> None:
	"""Ensure the deform method (defaulting to None) doesn't break the flow."""
	geom = BoxGeometry(1, 1, 1)
	opts = MeshOptions(0.5, 0.5)
	generator = BoxMeshGenerator(geom, opts, tmp_path)

	# This should execute without error
	generator.deform()
