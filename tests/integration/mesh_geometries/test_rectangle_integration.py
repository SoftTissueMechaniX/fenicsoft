"""Integration tests for the Rectangle mesh generation.

Validates the Gmsh 2D rectangle creation and the identification of
1D boundary edges versus the 2D domain surface.
"""

from pathlib import Path

import gmsh
import pytest

from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions
from rosaly_hydrogels.mesh_geometries.rectangle import RectangleGeometry, RectangleMarker, RectangleMeshGenerator


def test_rectangle_mesh_generation_and_tagging(tmp_path: Path) -> None:
	"""Verify the full pipeline for generating a 2D rectangle mesh.

	This confirms that the 4 edges and the 1 surface are correctly
	identified by Gmsh using BoundingBox logic.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	geom = RectangleGeometry(length=1.0, width=1.0)
	opts = MeshOptions(min_size=0.2, max_size=0.2)

	generator = RectangleMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("unit_rectangle")

		assert msh_path.exists()

		# Verify tagging: We expect 4 edges (dim 1) and 1 surface (dim 2)
		edge_groups = gmsh.model.getPhysicalGroups(dim=1)
		surf_groups = gmsh.model.getPhysicalGroups(dim=2)

		assert len(edge_groups) == 4
		assert len(surf_groups) == 1

		# Check specific tag name: RectangleMarker.LEFT
		left_tag = RectangleMarker.LEFT.value
		name = gmsh.model.getPhysicalName(1, left_tag)
		assert name == "LEFT"


def test_rectangle_area_calculation(tmp_path: Path) -> None:
	"""Verify that the generated surface area matches L * W."""
	len, wid = 2.0, 4.0
	geom = RectangleGeometry(length=len, width=wid)
	opts = MeshOptions(1.0, 1.0)
	generator = RectangleMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		# Area of surface (dim 2)
		surfaces = gmsh.model.getEntities(dim=2)
		actual_area = gmsh.model.occ.getMass(2, surfaces[0][1])

		assert actual_area == pytest.approx(len * wid)
