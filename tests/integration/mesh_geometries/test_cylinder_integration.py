"""Integration tests for the Cylinder mesh generation.

Validates the Gmsh cylinder primitive creation and the topological
identification of the lateral wall versus the circular caps.
"""

from pathlib import Path

import gmsh
import pytest

from rosaly_hydrogels.mesh_geometries.cylinder import CylinderGeometry, CylinderMarker, CylinderMeshGenerator
from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions


def test_cylinder_mesh_generation_and_tagging(tmp_path: Path) -> None:
	"""Verify the full pipeline for generating a cylinder mesh.

	This confirms that the NumberOfEdges(2) logic correctly identifies
	the lateral wall in the Gmsh model.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	geom = CylinderGeometry(radius=1.0, height=2.0)
	opts = MeshOptions(min_size=0.5, max_size=0.5)

	generator = CylinderMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("test_cylinder")

		assert msh_path.exists()

		# We expect 3 physical groups for surfaces (dim 2)
		# TOP, BOTTOM, WALL
		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		assert len(surf_groups) == 3

		# Verify specific identification of the WALL
		wall_tag = CylinderMarker.WALL.value
		assert any(g[1] == wall_tag for g in surf_groups)

		# Verify the name was assigned correctly in Gmsh
		name = gmsh.model.getPhysicalName(2, wall_tag)
		assert name == "WALL"


def test_cylinder_volume_consistency(tmp_path: Path) -> None:
	"""Check if the generated volume matches the analytical cylinder volume."""
	rad, hei = 1.0, 3.0
	geom = CylinderGeometry(radius=rad, height=hei)
	opts = MeshOptions(1.0, 1.0)
	generator = CylinderMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		# Mass of volume (dim 3, tag 1)
		vol_entities = gmsh.model.getEntities(dim=3)
		actual_vol = gmsh.model.occ.getMass(3, vol_entities[0][1])

		import numpy as np

		expected_vol = np.pi * rad**2 * hei
		assert actual_vol == pytest.approx(expected_vol, rel=1e-5)
