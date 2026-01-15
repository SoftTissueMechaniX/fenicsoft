import pytest
import importlib

def test_package_import():
    """Test that the main package can be imported."""
    try:
        import rosaly_hydrogels
    except ImportError as e:
        pytest.fail(f"Failed to import rosaly_hydrogels: {e}")

def test_version_exposed():
    """Test that the package version is available."""
    import rosaly_hydrogels
    assert hasattr(rosaly_hydrogels, "__version__"), "Package has no __version__ attribute"
    assert isinstance(rosaly_hydrogels.__version__, str), "__version__ should be a string"

def test_dolfinx_availability():
    """Test that FEniCSx (dolfinx) is installed and importable."""
    try:
        import dolfinx
        from dolfinx import mesh, fem
    except ImportError as e:
        pytest.fail(f"FEniCSx/dolfinx is not installed or not found: {e}")

@pytest.mark.parametrize("submodule", [
    "rosaly_hydrogels.Kinematics",
    "rosaly_hydrogels.Material",
    "rosaly_hydrogels.Mesh_tools",
    "rosaly_hydrogels.Operator",
])
def test_submodules_import(submodule):
    """Test that all specific sub-modules can be imported independently."""
    try:
        importlib.import_module(submodule)
    except ImportError as e:
        pytest.fail(f"Failed to import submodule {submodule}: {e}")