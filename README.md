# Rosaly Hydrogels
![Python](https://img.shields.io/badge/python-3.10+-blue)
![FEniCS](https://img.shields.io/badge/FEniCS-v2019.2.dev0-green)


> ![dolfin_mech](https://img.shields.io/badge/dolfin_mech-orange)
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8010870.svg?style=flat-square)](https://doi.org/10.5281/zenodo.8010870)
> [![PyPi Version](https://img.shields.io/pypi/v/dolfin-mech.svg?style=flat-square)](https://pypi.org/project/dolfin-mech)
> [![PyPI Downloads](https://static.pepy.tech/badge/dolfin-mech)](https://pepy.tech/projects/dolfin-mech)

This repository contains the computational framework developed for the **ANR Rosaly** project. It models **collagen hydrogels populated with smooth muscle cells** using the Finite Element Method (FEM).

The codebase is built on [**dolfin_mech**](https://github.com/mgenet/dolfin_mech) (wrapper of FEniCS. Temporary documentation is available here: [documentation](https://th0maslavigne.github.io/dolfin_mech_doc/)) and solves coupled **Porous Elastic** problems to analyze the consolidation and mechanics of biological tissues.

## Scientific Background

The core model is based on the theory of Poroelasticity (Biot's theory), describing the interaction between the solid collagen matrix and the interstitial fluid.

The governing equations solved include the total **Momentum Balance** and each phase **Mass Conservation**.

Where the material is modeled as a biphasic medium with specific permeability and viscoelastic properties suitable for collagen networks.

## Repository Structure

The project follows a standard Python package structure:

```text
.
├── docker/                 # Dockerfile for reproducible environments
├── src/
│   └── rosaly_hydrogels/    # Main source code
│       ├── materials/       # Constitutive laws (Hookean, etc.)
│       ├── mesh_tools/      # Gmsh wrappers and meshio converters
│       └── operators/       # FEM weak forms and solvers
│       └── io/      
├── tests/                   # Unit and integration tests
├── demos/                   # Simulation examples
└── pyproject.toml           # Package configuration

```

## Installation & Usage

### Option 1: Docker (Recommended)

FEniCS dependencies are complex. The easiest way to run the code is using the provided Docker image.

1. **Build the image:**
```bash
docker build -t dolfin:v2019.2.0.dev0 -f docker/dolfin/Dockerfile_dolfin .

```

Inside the environment, install [`dolfin_mech`](https://pypi.org/project/dolfin-mech/): `pip install dolfin_mech` for user-only usage or `git clone` the [repository](https://github.com/mgenet/dolfin_mech) and `pip install -e ./dolfinmech` for dolfin_mech developers.

2. **Run the container:**
Assuming the following folder organization:
```terminal
project
├── outputs
└── source
```
You can run the project image by mounting the `source` and the `outputs` as
```bash
docker run -ti --rm --mount type=bind,src=$(pwd)/source,dst=/hydrogels/source --mount type=bind,src=$(pwd)/outputs,dst=/hydrogels/outputs dolfin:v2019.2.0.dev0

```

3. **Install the package:**

You can install this package in editable mode:
```bash
pip install -e .

```

> If you use vscode, coupled with the `DevContainer` extension, the `.devcontainer/` folder can be used to dynamically couple your vscode environment and the docker environment. 

```json
{
  "name": "Rosaly hydrogels Dev",
  "image": "dolfin:v2019.2.0.dev0",
  
  "containerEnv": {
    "PIP_ROOT_USER_ACTION": "ignore"
  },

  "customizations": {
    "vscode": {
      "extensions": [
        "ms-python.python",
        "ms-toolsai.jupyter",
        "ms-python.vscode-pylance",
        "oderwat.indent-rainbow"
      ]
    }
  },

  "mounts": [
  // We explicitly mount the sibling folder to /workspaces/dolfin_mech
  "source=${localWorkspaceFolder}/../dolfin_mech,target=/workspaces/dolfin_mech,type=bind"
  ],
  
  // This guarantees pip finds it regardless of the current working directory.
  "postCreateCommand": "pip3 install -e . && pip3 install -e /workspaces/dolfin_mech"
}
```

### Option 2: Local Installation

If you have a working FEniCS + dolfin_mech installation (via Conda or Spack), you can install this package in editable mode:

```bash
pip install -e .

```

### Option 3: Conda installation
 In order to install both `dolfin_mech` and `hydrogels` libraries using `conda`, run:
```bash
conda create -y -c conda-forge -n hydrogels fenics=2019.1.0 matplotlib=3.5 meshio=5.3 mpi4py=3.1.3 numpy=1.23 pandas=1.3 pip python=3.10 vtk=9.2
conda activate hydrogels
pip install dolfin_mech
pip install -e .
```

To install the development dependencies (`pytest`, `ruff`) run:
```bash
pip install -e .[dev]
```

To install the documentation dependencies (`sphinx`) run:
```bash
pip install -e .[docs]
```

To install all:
```bash
pip install -e .[dev,docs]
```

### Developping
For developping consider using the `Makefile` for the install.

### Running a Simulation

To run the Terzaghi consolidation benchmark:

```bash
# Inside the container or environment
python3 demos/consolidation_terzaghi.py

```

# Documentation

Documentation is generated using `sphinx` (TODO add link). You can build it locally by running (from root folder):
```bash
sphinx-build -d html docs/src/ ../build_docs/
```

## Features 

**This section will be remodelled soon**

* **Meshing:** Automated generation of 2D/3D meshes using `gmsh` with physical tagging.
* **Analytics:** Built-in analytical solutions for Terzaghi consolidation for L2 error verification.
* **Post-Processing:**
* Automatic calculation of  error norms.
* Export to XDMF (Paraview) and CSV time-series.
* Mesh quality statistics (volume-weighted mean/std dev of element size).



## Authors & Funding

* **Authors:** Thomas Lavigne, Jean-Marc Allain, Jules Dichamp
* **Affiliation:** LMS, École Polytechnique
* **Funding:** ANR ROSALY

---

*Date: 14/01/2026*

*Note*: use of pipx for pre-commit with ruff added with the config.yaml:
```
sudo apt update
sudo apt install pipx
pipx ensurepath
pipx install pre-commit
pipx ensurepath
source ~/.bashrc
sudo chown -R $USER:$USER .
pre-commit install
```
