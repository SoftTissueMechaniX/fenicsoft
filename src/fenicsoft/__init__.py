"""Model biological soft tissues using dolfin_mech.

This package provides a high-level wrapper for  [dolfin_mech](https://github.com/mgenet/dolfin_mech)
([docs](https://th0maslavigne.github.io/dolfin_mech_doc/)) (FEniCS-based) simulations of
soft tissue mechanics, including specialized material models, mesh generation
for complex geometries, and poroelastic operators.

Author:
    Thomas Lavigne (École Polytechnique, Palaiseau, France)
Date:
    2026
"""

import importlib.metadata

# Try to get the version from pyproject.toml metadata
try:
	__version__ = importlib.metadata.version("fenicsoft")
except importlib.metadata.PackageNotFoundError:
	__version__ = "0.0.0"

# Expose sub-packages
from . import analytics, constraints, debug, io, materials, mesh_geometries, operators

# Define what gets imported when someone uses `from fenicsoft import *`
__all__ = ["analytics", "constraints", "io", "materials", "mesh_geometries", "operators", "debug"]
