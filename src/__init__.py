"""
Rosaly Hydrogel Modeling Package
================================

A FEniCSx-based framework for modeling poroelastic collagen hydrogels.

Modules (will evole):


    - mesh: Meshing utilities and Gmsh wrappers.
    - analytics: Analytical solutions (Terzaghi) for verification.
    - utils: IO helpers and statistical tools.
    - solvers: (Proposed) Contains the main solvers.
"""

# Version of the rosaly_hydrogel package
__version__ = "0.1.0"

# Expose key functions to the top level for easier access
# Assuming you move meshing_functions.py to src/rosaly_hydrogel/Mesh/generator.py
# and utils.py to src/rosaly_hydrogel/utils.py

try:
    from .Mesh_tools import generator as mesh_gen
    # from .Material import constitutive as mat
    # Add other submodules here as you refactor
except ImportError:
    # This allows the package to be imported even if dependencies (like dolfinx) 
    # are missing during documentation building or light linting.
    pass