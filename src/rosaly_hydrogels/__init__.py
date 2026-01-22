"""
Rosaly Hydrogels / Dolfin Mech To Be
====================================

A dolfin_mech-based wrapper for modeling collagen hydrogels populated 
with smooth muscle cells.
"""

import importlib.metadata

# Try to get the version from pyproject.toml metadata
try:
    __version__ = importlib.metadata.version("dolfin_mech_to_be")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

# Expose sub-packages
from . import materials
from . import mesh_geometries
from . import operators
from . import io

# Define what gets imported when someone uses `from rosaly_hydrogels import *`
__all__ = [
    "io",
    "materials",
    "mesh_geometries",
    "operators",
]