"""Geometric primitives and mesh generation infrastructure for ROSALY.

This sub-package provides a unified interface for defining geometries,
configuring Gmsh options, and generating meshes for various shapes including
rectangles, boxes, cylinders, and biconic cornea structures.

Author:
    Thomas Lavigne & Gaspard Deremble (LMS, Polytechnique)
Date:
    18-12-2025
"""

from .box import BoxGeometry, BoxMarker, BoxMeshGenerator
from .cornea import Bicone, CorneaGeometry, CorneaMarker, CorneaMeshGenerator
from .cube_minus_cylinder import CubeMinusCylinderGeometry, CubeMinusCylinderMarker, CubeMinusCylinderMeshGenerator
from .cylinder import CylinderGeometry, CylinderMarker, CylinderMeshGenerator
from .mesh_geometries import Geometry, GmshKeys, Marker, MeshOptions, RefinementZone
from .microtissue_pillars import (
	MicrotissuePillarsGeometry,
	MicrotissuePillarsMarker,
	MicrotissuePillarsMeshGenerator,
)
from .rectangle import RectangleGeometry, RectangleMarker, RectangleMeshGenerator

__all__ = [
	# mesh_geometries
	"GmshKeys",
	"MeshOptions",
	"Geometry",
	"Marker",
	"RefinementZone",
	# Rectangle
	"RectangleGeometry",
	"RectangleMarker",
	"RectangleMeshGenerator",
	# Box
	"BoxGeometry",
	"BoxMarker",
	"BoxMeshGenerator",
	# Cylinder
	"CylinderGeometry",
	"CylinderMarker",
	"CylinderMeshGenerator",
	# Cornea
	"Bicone",
	"CorneaGeometry",
	"CorneaMarker",
	"CorneaMeshGenerator",
	# CubeMinusCylinder
	"CubeMinusCylinderMeshGenerator",
	"CubeMinusCylinderGeometry",
	"CubeMinusCylinderMarker",
	# MicrotissuePillars
	"MicrotissuePillarsGeometry",
	"MicrotissuePillarsMarker",
	"MicrotissuePillarsMeshGenerator",
]
