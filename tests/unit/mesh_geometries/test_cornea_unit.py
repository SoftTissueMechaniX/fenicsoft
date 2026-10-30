r"""Unit tests for :mod:`fenicsoft.mesh_geometries.cornea`: bicone surface, frustum parameters, gmsh generation."""

from pathlib import Path

import gmsh
import numpy as np
import pytest

from fenicsoft.mesh_geometries.cornea import Bicone, CorneaGeometry, CorneaMarker, CorneaMeshGenerator
from fenicsoft.mesh_geometries.mesh_geometries import MeshOptions


@pytest.fixture
def standard_bicone() -> Bicone:
	r"""Bicone with :math:`r_x = 7.8`, :math:`r_y = 7.7`, :math:`q_x = q_y = -0.25`."""
	return Bicone(r_x=7.8, r_y=7.7, q_x=-0.25, q_y=-0.25)


def test_bicone_validation() -> None:
	r"""Non-positive radius or too large asphericity raises ``ValueError``."""
	with pytest.raises(ValueError, match="strictly positive"):
		Bicone(r_x=0, r_y=7.8, q_x=0, q_y=0)

	with pytest.raises(ValueError, match="negative"):
		Bicone(r_x=7.8, r_y=7.8, q_x=1.5, q_y=0)


@pytest.mark.parametrize("q_x, q_y", [(-1.0, -0.5), (-0.5, -1.0), (-1.5, 0.0)])
def test_bicone_rejects_asphericity_le_minus_one(q_x: float, q_y: float) -> None:
	r"""An asphericity :math:`q \le -1` (no finite vanishing ellipse) raises ``ValueError``."""
	with pytest.raises(ValueError, match="strictly greater than -1"):
		Bicone(r_x=7.8, r_y=7.8, q_x=q_x, q_y=q_y)


@pytest.mark.parametrize(
	"bicone",
	[
		Bicone(r_x=6.5, r_y=5.8, q_x=-0.85, q_y=-0.65),
		Bicone(r_x=7.8, r_y=7.7, q_x=-0.25, q_y=-0.25),
		Bicone(r_x=8.0, r_y=8.0, q_x=0.0, q_y=0.0),
	],
)
@pytest.mark.parametrize("x, y", [(0.0, 0.0), (1.3, 0.7), (-2.1, 1.5), (0.4, -3.0)])
def test_bicone_surface_normal_matches_gradient(bicone: Bicone, x: float, y: float) -> None:
	r"""``get_surface_normal`` is :math:`(\partial_x f, \partial_y f, 1)/\lVert\cdot\rVert` (central differences)."""
	h = 1e-6
	f_x = (bicone.get_z(x + h, y) - bicone.get_z(x - h, y)) / (2 * h)
	f_y = (bicone.get_z(x, y + h) - bicone.get_z(x, y - h)) / (2 * h)
	expected = np.array([f_x, f_y, 1.0]) / np.sqrt(f_x**2 + f_y**2 + 1.0)

	normal = np.array(bicone.get_surface_normal(x, y))

	np.testing.assert_allclose(normal, expected, rtol=1e-7, atol=1e-8)
	np.testing.assert_allclose(np.linalg.norm(normal), 1.0, rtol=1e-12, atol=0.0)


def test_bicone_get_z(standard_bicone: Bicone) -> None:
	r"""Bicone height is 0 at the apex and a positive float at (1, 1)."""
	assert standard_bicone.get_z(0.0, 0.0) == 0.0

	z_val = standard_bicone.get_z(1.0, 1.0)
	assert z_val > 0
	assert isinstance(z_val, float)


def test_cornea_geometry_ref_lengths() -> None:
	r"""``ref_lengths == (a0, b0, spacing)``."""
	b = Bicone(7.8, 7.8, 0, 0)
	geom = CorneaGeometry(bicone_bot=b, bicone_top=b, a0=5.0, b0=5.0, a1=6.0, b1=6.0, spacing=0.5)
	assert geom.ref_lengths == (5.0, 5.0, 0.5)


def test_cornea_identifiers_structure() -> None:
	r"""Identifiers contain BOTTOM, TOP, WALL and DOMAIN."""
	b = Bicone(7.8, 7.8, 0, 0)
	geom = CorneaGeometry(b, b, 5, 5, 5, 5, 0.5)

	markers = [tagger.marker for tagger in geom.identifiers]
	assert CorneaMarker.BOTTOM in markers
	assert CorneaMarker.TOP in markers
	assert CorneaMarker.WALL in markers
	assert CorneaMarker.DOMAIN in markers


def test_cornea_geometry_validation() -> None:
	r"""Non-positive semi-axis or spacing raises ``ValueError``."""
	b = Bicone(7.8, 7.8, 0, 0)

	with pytest.raises(ValueError, match="must be strictly positive"):
		CorneaGeometry(b, b, a0=0, b0=5, a1=5, b1=5, spacing=0.5)

	with pytest.raises(ValueError, match="spacing .* must be strictly positive"):
		CorneaGeometry(b, b, 5, 5, 5, 5, spacing=-1.0)


def test_cornea_generation_and_deformation(tmp_path: Path) -> None:
	r"""``deform`` moves nodes along z only (x, y unchanged)."""
	b_bot = Bicone(r_x=8.0, r_y=8.0, q_x=0.0, q_y=0.0)
	b_top = Bicone(r_x=7.0, r_y=7.0, q_x=0.0, q_y=0.0)
	geom = CorneaGeometry(bicone_bot=b_bot, bicone_top=b_top, a0=4.0, b0=4.0, a1=4.0, b1=4.0, spacing=1.0)
	opts = MeshOptions(min_size=1.0, max_size=1.0)
	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		gmsh.model.add("CorneaTest")
		generator.initialize()
		gmsh.model.occ.synchronize()
		gmsh.model.mesh.generate(3)

		_, coords_before, _ = gmsh.model.mesh.getNodes()
		coords_before = np.copy(coords_before)

		generator.deform()

		_, coords_after, _ = gmsh.model.mesh.getNodes()

		assert not np.array_equal(coords_before, coords_after)

		np.testing.assert_allclose(coords_after[0::3], coords_before[0::3], rtol=0.0, atol=1e-12)
		np.testing.assert_allclose(coords_after[1::3], coords_before[1::3], rtol=0.0, atol=1e-12)


def test_cornea_tagging_integration(tmp_path: Path) -> None:
	r"""The generated cornea has at least 3 surface physical groups."""
	b = Bicone(8, 8, 0, 0)
	geom = CorneaGeometry(b, b, 5, 5, 5, 5, 0.5)
	opts = MeshOptions(1.0, 1.0)

	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.generate("cornea_test")

		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		assert len(surf_groups) >= 3


def test_cornea_generation_with_swapped_radii(tmp_path: Path) -> None:
	r"""Initialization with :math:`a < b` creates a volume."""
	b = Bicone(r_x=8.0, r_y=8.0, q_x=0.0, q_y=0.0)
	geom = CorneaGeometry(bicone_bot=b, bicone_top=b, a0=3.0, b0=5.0, a1=3.0, b1=5.0, spacing=1.0)
	opts = MeshOptions(min_size=1.0, max_size=1.0)

	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		vols = gmsh.model.getEntities(dim=3)
		assert len(vols) > 0
