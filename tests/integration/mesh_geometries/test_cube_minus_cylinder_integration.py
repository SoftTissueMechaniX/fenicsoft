"""Integration tests for the CubeMinusCylinder Boolean mesh generation.

Validates the Gmsh OpenCASCADE pipeline involving intersection, cutting,
and fragmentation for complex internal boundary tagging.
"""

from pathlib import Path

import gmsh
import numpy
import pytest

from rosaly_hydrogels.mesh_geometries.cube_minus_cylinder import (
	CubeMinusCylinderGeometry,
	CubeMinusCylinderMeshGenerator,
)
from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions


def test_boolean_pipeline_and_tagging(tmp_path: Path) -> None:
	"""Verify that the Boolean operations produce the expected physical groups.

	This ensures that spatial tagging successfully finds the internal
	cylindrical surface created by the OCC cut.
	"""
	geom = CubeMinusCylinderGeometry(
		length=2.0,
		width=2.0,
		height=2.0,
		cyl_center=(1.0, 0.0, 1.0),
		cyl_vector=(0.0, 2.0, 0.0),  # Through the middle
		cyl_radius=0.4,
		sleeve_radius=0.6,
	)
	opts = MeshOptions(min_size=0.5, max_size=0.5)

	generator = CubeMinusCylinderMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("boolean_cube")

		assert msh_path.exists()

		# Verify the number of volumes after fragmentation
		# We expect 2 volumes: the main box (minus sleeve) and the sleeve itself
		volumes = gmsh.model.getEntities(dim=3)
		assert len(volumes) == 2

		# Verify tagging: CYL_WALL should exist
		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		group_names = [gmsh.model.getPhysicalName(2, g[1]) for g in surf_groups]

		assert "CYL_WALL" in group_names
		assert "LEFT" in group_names
		assert "TOP" in group_names


def test_conformal_fragmentation(tmp_path: Path) -> None:
	"""Verify that the fragment operation preserves total volume correctly."""
	geom = CubeMinusCylinderGeometry(2, 2, 2, (1, 0, 1), (0, 2, 0), 0.5, 0.8)
	opts = MeshOptions(0.5, 0.5)
	generator = CubeMinusCylinderMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		# Calculate volume of all entities in dim 3
		vols = gmsh.model.occ.getEntities(dim=3)
		total_vol = 0.0
		for v in vols:
			total_vol += gmsh.model.occ.getMass(v[0], v[1])

		# Box (8) - Inner Cylinder (pi * 0.5^2 * 2)
		expected_vol = 8.0 - (numpy.pi * 0.5)
		assert total_vol == pytest.approx(expected_vol, rel=1e-3)
