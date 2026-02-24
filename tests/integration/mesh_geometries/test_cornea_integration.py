"""Integration tests for Cornea mesh generation and deformation.

Validates the lofting of elliptical sections and the subsequent
nodal displacement using biconic functions.
"""

from pathlib import Path

import gmsh
import numpy as np

from rosaly_hydrogels.mesh_geometries.cornea import Bicone, CorneaGeometry, CorneaMeshGenerator
from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions


def test_cornea_generation_and_deformation(tmp_path: Path) -> None:
	"""Verify the full cornea generation pipeline.

	Checks that nodes are moved from their initial frustum positions
	during the deformation phase.
	"""
	# 1. Setup minimal cornea geometry
	b_bot = Bicone(r_x=8.0, r_y=8.0, q_x=0.0, q_y=0.0)
	b_top = Bicone(r_x=7.0, r_y=7.0, q_x=0.0, q_y=0.0)
	geom = CorneaGeometry(bicone_bot=b_bot, bicone_top=b_top, a0=4.0, b0=4.0, a1=4.0, b1=4.0, spacing=1.0)
	opts = MeshOptions(min_size=1.0, max_size=1.0)  # Coarse mesh for speed

	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		# We manually step through to capture coordinates before/after deformation
		gmsh.model.add("CorneaTest")
		generator.initialize()
		gmsh.model.occ.synchronize()
		gmsh.model.mesh.generate(3)

		_, coords_before, _ = gmsh.model.mesh.getNodes()
		coords_before = np.copy(coords_before)

		# Apply deformation
		generator.deform()

		_, coords_after, _ = gmsh.model.mesh.getNodes()

		# Verify that nodes have actually moved in the Z direction
		# (excluding those at the apex if they were already at 0)
		assert not np.array_equal(coords_before, coords_after)

		# Check that x and y coordinates remain unchanged (deformation is only in z)
		np.testing.assert_array_almost_equal(coords_before[0::3], coords_after[0::3])
		np.testing.assert_array_almost_equal(coords_before[1::3], coords_after[1::3])


def test_cornea_tagging_integration(tmp_path: Path) -> None:
	"""Verify that physical groups are correctly assigned to the cornea loft."""
	b = Bicone(8, 8, 0, 0)
	geom = CorneaGeometry(b, b, 5, 5, 5, 5, 0.5)
	opts = MeshOptions(1.0, 1.0)

	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.generate("cornea_test")

		# Check for the WALL (NumberOfEdges(2)) and DOMAIN
		# Lofting two ellipses creates a side surface with 2 boundary wires
		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		assert len(surf_groups) >= 3  # BOTTOM, TOP, WALL


def test_cornea_generation_with_swapped_radii(tmp_path: Path) -> None:
	"""Verify geometry initialization when r_x < r_y."""
	b = Bicone(r_x=8.0, r_y=8.0, q_x=0.0, q_y=0.0)
	# Define a geometry where r_y > r_x
	geom = CorneaGeometry(bicone_bot=b, bicone_top=b, a0=3.0, b0=5.0, a1=3.0, b1=5.0, spacing=1.0)
	opts = MeshOptions(min_size=1.0, max_size=1.0)

	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		# If this completes without GMSH errors, the axis swap was successful
		generator.initialize()
		gmsh.model.occ.synchronize()

		# Verify the volume exists
		vols = gmsh.model.getEntities(dim=3)
		assert len(vols) > 0
