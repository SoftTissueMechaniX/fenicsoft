"""
Rosaly Hydrogels
================

A dolfin_mech-based wrapper for modeling collagen hydrogels populated 
with smooth muscle cells.
"""

import importlib.metadata

# Try to get the version from pyproject.toml metadata
# If that fails (e.g., during local dev without install), fallback to hardcoded string
# try:
#     __version__ = importlib.metadata.version("rosaly_hydrogels")
# except importlib.metadata.PackageNotFoundError:
#     __version__ = "0.10.0"

# Expose sub-packages
# This allows users to do: 
#   import rosaly_hydrogels
#   rosaly_hydrogels.Kinematics.some_function()
from . import materials
from . import mesh_tools
from . import operators
from . import io

# Define what gets imported when someone uses `from rosaly_hydrogels import *`
__all__ = [
    "io",
    "materials",
    "mesh_tools",
    "operators",
]