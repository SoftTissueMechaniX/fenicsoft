# conf.py — Sphinx configuration for hydrogels code base.
from importlib.metadata import version as get_version
from pathlib import Path

# -----------------------------------------------------------------------------
# Project information
# -----------------------------------------------------------------------------
project = "rosaly_hydrogels"
author = "Thomas Lavigne"
copyright = "2026, Thomas Lavigne"

# Automatically pull version from the installed package
try:
	release = get_version(project)
except Exception:
	release = "0.0.0" # Fallback if package isn't installed

# -----------------------------------------------------------------------------
# General configuration
# -----------------------------------------------------------------------------
extensions = [
	"sphinx.ext.napoleon",  # Google/NumPy style docstrings
	"sphinx_autodoc_typehints",  # Auto-links type hints
	"myst_parser",  # Markdown support
	"sphinx_copybutton",  # Copy button for code blocks
	"sphinx_design",  # Fancy UI elements
	"autoapi.extension",  # AutoAPI for automatic API docs
]

# MyST (Markdown) configuration
source_suffix = {
	".rst": "restructuredtext",
	".md": "markdown",
}
myst_enable_extensions = [
	"amsmath",
	"dollarmath",
	"colon_fence",
	"deflist",
	"fieldlist",
]
myst_heading_anchors = 3

# Napoleon (Google docstrings) configuration
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = False
napoleon_use_param = False
napoleon_use_ivar = False
napoleon_use_rtype = True
napoleon_preprocess_types = True

# Autodoc configuration
autodoc_default_options = {
	"members": True,
	"undoc-members": True,
	"private-members": False,
	"show-inheritance": True,
	"exclude-members": "__init__,__dataclass_fields__",
}
autodoc_typehints = "signature"
python_use_unqualified_type_names = True

# AutoAPI configuration — scan the installed package
autoapi_type = "python"
autoapi_dirs = [
	"../../src",	# Point directly to source
	"../../tests",  # Point to tests
	"../../demos"   # Point to demos
]  # Empty because we use the installed package
autoapi_ignore = [
	"*tests/integration/analytical_consolidation_1D/debug_ressources/*",
	"*conf.py*",
	"*setup.py*",
	"*/docs/*",
	"*/.pytest_cache/*",
	"*/__pycache__/*",
	"*/.ruff_cache/*",
]
autoapi_root = "api"  # AutoAPI output directory
autoapi_add_toctree_entry = False  # Include in TOC automatically
autoapi_keep_files = False  # Keep generated Markdown files for inspection
autoapi_generate_api_docs = True
autoapi_member_order = "bysource"  # or 'alphabetical' or 'bysource'
autoapi_python_use_implicit_namespaces = True

# Add this template option to control what gets individual pages
autoapi_template_dir = None # "../templates" # Relative to your docs/src folder
autoapi_own_page_level = "module"  # or "package" or "module"

autoapi_options = [
	"members",
	"undoc-members",
	"show-inheritance",
	"imported-members",
]

# HTML output
html_theme = "sphinx_rtd_theme"
html_title = project
html_static_path = ["_static"]
html_theme_options = {
	"navigation_with_keys": True,
	"titles_only": False,
	"includehidden": True,
	"navigation_depth": 4,
	"sticky_navigation": True,
	"collapse_navigation": False,
}

# Copy button configuration
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True

# Intersphinx
extensions.append("sphinx.ext.intersphinx")
intersphinx_mapping = {
	"python": ("https://docs.python.org/3", None),
	"numpy": ("https://numpy.org/doc/stable", None),
}


# Skip certain members in module pages
def autodoc_skip_member(app, what, name, obj, skip, options):
	# Skip class members when documenting the module
	if what == "module":
		try:
			if hasattr(obj, "__qualname__") and "." in obj.__qualname__:
				return True
		except Exception:
			pass
	return skip

def generate_simple_toc(app):
    src_dir = Path(app.srcdir)
    api_root = src_dir / "api"
    toc_file = src_dir / "api_toc.md"
    
    if not api_root.exists():
        return

    pillars = [
        ("src/rosaly_hydrogels", "Core Package"),
        ("demos", "Simulation Demos"),
        ("tests/integration", "Integration Tests"),
        ("tests/unit", "Unit Tests"),
    ]

    def ensure_index_exists(folder_path, title):
        idx_path = folder_path / "index.rst"
        
        children = []
        for item in folder_path.iterdir():
            if item.name == "index.rst": 
                continue
            
            if item.is_dir():
                # Recursive call for sub-folders
                # We clean the folder name for the sidebar as well
                folder_label = item.name.replace('_', ' ').title()
                ensure_index_exists(item, folder_label)
                children.append(f"{folder_label} <{item.name}/index>")
                
            elif item.suffix == ".rst":
                # 1. Extract the last part of the path (the 'leaf')
                # For 'src.rosaly_hydrogels.io.mesh.rst', stem is 'src.rosaly_hydrogels.io.mesh'
                raw_stem = item.stem
                leaf_name = raw_stem.split('.')[-1] 
                
                # 2. Format it nicely
                # Example: 'environment' -> 'Environment'
                clean_label = leaf_name.replace('_', ' ').title()
                
                # 3. Add to children list using the syntax: Label <Filename>
                # This forces Sphinx to use 'Environment' in the sidebar instead of the full path
                children.append(f"{clean_label} <{raw_stem}>")
        
        if children:
            with idx_path.open("w", encoding="utf-8") as f:
                f.write(f"{title}\n" + "=" * len(title) + "\n\n")
                # titlesonly ensures that internal class/function names don't 
                # clutter the sidebar under the module name
                f.write(".. toctree::\n   :maxdepth: 2\n   :titlesonly:\n\n")
                for child in sorted(set(children)):
                    f.write(f"   {child}\n")

    valid_sections = []
    for rel_path, title in pillars:
        full_path = api_root / rel_path
        if full_path.exists():
            ensure_index_exists(full_path, title)
            valid_sections.append(f"{title} <api/{rel_path}/index>")

    with toc_file.open("w", encoding="utf-8") as f:
        f.write("# API Documentation\n\n")
        f.write("```{toctree}\n:maxdepth: 6\n:titlesonly:\n\n")
        for section in valid_sections:
            f.write(f"{section}\n")
        f.write("```\n")

def setup(app):
	app.connect("builder-inited", generate_simple_toc)
	app.connect("autodoc-skip-member", autodoc_skip_member)
	if "custom.css" not in app.registry.css_files:
		app.add_css_file("custom.css")
