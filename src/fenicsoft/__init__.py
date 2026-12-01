r"""Soft biological tissue mechanics on top of dolfin_mech.

High-level wrapper of `dolfin_mech <https://github.com/SoftTissueMechaniX/dolfin_mech>`_
(`docs <https://softtissuemechanix.github.io/dolfin_mech>`_, FEniCS-based): material laws, mesh generation for
complex geometries, poroelastic operators.

Author:
    Thomas Lavigne (École Polytechnique, Palaiseau, France)
Date:
    2026
License:
    GNU LGPL v3.0 (``LGPL-3.0-only``), as ``dolfin_mech``: see ``LICENSE``.
"""

import importlib.metadata

# Try to get the version from pyproject.toml metadata
try:
	__version__ = importlib.metadata.version("fenicsoft")
except importlib.metadata.PackageNotFoundError:
	__version__ = "0.0.0"

# Expose sub-packages
from . import (
	constraints,
	debug,
	integration,
	io,
	materials,
	mesh,
	mesh_geometries,
	operators,
	optimisation,
	scaling,
	ufl_functions,
)

# Define what gets imported when someone uses `from fenicsoft import *`
__all__ = [
	"constraints",
	"debug",
	"integration",
	"io",
	"materials",
	"mesh",
	"mesh_geometries",
	"operators",
	"optimisation",
	"scaling",
	"ufl_functions",
]
