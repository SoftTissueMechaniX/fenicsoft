r"""Soft biological tissue mechanics on top of dolfin_mech.

High-level wrapper of `dolfin_mech <https://github.com/mgenet/dolfin_mech>`_
(`docs <https://th0maslavigne.github.io/dolfin_mech_doc/>`_, FEniCS-based): material laws, mesh generation for
complex geometries, poroelastic operators.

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
