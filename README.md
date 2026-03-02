# Rosaly Hydrogels
![Python](https://img.shields.io/badge/python-3.10+-blue)
![FEniCS](https://img.shields.io/badge/FEniCS-v2019.2.dev0-green)


> ![dolfin_mech](https://img.shields.io/badge/dolfin_mech-orange)
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8010870.svg?style=flat-square)](https://doi.org/10.5281/zenodo.8010870)
> [![PyPi Version](https://img.shields.io/pypi/v/dolfin-mech.svg?style=flat-square)](https://pypi.org/project/dolfin-mech)
> [![PyPI Downloads](https://static.pepy.tech/badge/dolfin-mech)](https://pepy.tech/projects/dolfin-mech)
> [![Docs](https://img.shields.io/badge/docs-orange)](https://mgenet.github.io/dolfin_mech)
> [![Docs_restructure_lavigne](https://img.shields.io/badge/docs_restructure-orange)](https://th0maslavigne.github.io/dolfin_mech_devel_lavigne)

This repository contains the computational framework developed for the **ANR Rosaly** project. It models **collagen hydrogels populated with smooth muscle cells** using the Finite Element Method (FEM).

The codebase is built upon  [`dolfin_mech`](https://github.com/mgenet/dolfin_mech) ([docs](https://th0maslavigne.github.io/dolfin_mech_doc/), [temporary_accessible_docs](https://th0maslavigne.github.io/dolfin_mech_devel_lavigne), [`FEniCS 2019`](https://fenicsproject.org/)-based). this library provides specialized operators for porous media, automated mesh generation for complex biological geometries, and rigorous benchmark verification. It aims in solving **Porous Elastic** problems to analyze the consolidation and mechanics of biological tissues (and collagen fibres hydrogels) as well as **Material** identification for **cornea** description. 

> This project includes the following environment stack. The restructured version of `dolfin_mech` is mandatory for compatibility with the `rosaly_hydrogels` operators.

> Name | Module | Version | Source / Documentation |
>| --- | --- | --- | --- |
>| **Dolfin Mech** | `dolfin_mech` | `>=2026.2.17` (restructured) | [![Docs_restructure_lavigne](https://img.shields.io/badge/docs_restructure-orange)](https://th0maslavigne.github.io/dolfin_mech_devel_lavigne) |
>| **FEniCS** | `dolfin` | `2019.2.0.dev0` | [![`FEniCS 2019`](https://img.shields.io/badge/FEniCS-orange)](https://fenicsproject.org/) |
>| **NLopt** | `nlopt` | `2.7.1` | [![`nlopt v2.7.1`](https://img.shields.io/badge/nlopt_v2.7.1-green)](https://github.com/stevengj/nlopt/releases/tag/v2.7.1) |
>| **Trimesh** | `trimesh` | `4.11.2` | [![`trimesh`](https://img.shields.io/badge/trimesh-green)](https://trimesh.org/) |
>| **Scikit-Optimize** | `skopt` | `0.10.2` | [![`skopt`](https://img.shields.io/badge/skopt-green)](http://scikit-optimize.github.io/stable/) |
>| **Statsmodels** | `statsmodels` | `0.14.6` | [![`statsmodels`](https://img.shields.io/badge/statsmodels-green)](https://www.statsmodels.org/stable/index.html) |
>| **Rtree** | `rtree` | `1.4.1` | [![`rtree`](https://img.shields.io/badge/rtree-green)](https://pypi.org/project/rtree/) |
>| **Scipy** | `scipy` | `1.8.0` | [![`scipy`](https://img.shields.io/badge/scipy-orange)](https://scipy.org/) |
>| **Numpy** | `numpy` | `1.24.4` | [![`numpy`](https://img.shields.io/badge/numpy-orange)](https://pypi.org/project/numpy/) |
>| **ImageIO** | `imageio` | `2.37.2` | [![`imageio`](https://img.shields.io/badge/imageio-green)](https://pypi.org/project/ImageIO/) |
>| **Pytz** | `pytz` | `2022.1` | [![`pytz`](https://img.shields.io/badge/pytz-green)](https://pypi.org/project/pytz/) |

<div style="background-color: #fff3e0; border-left: 6px solid #ff9800; padding: 15px; margin: 10px 0;">
    <strong style="color: #e65100;">⚠️ MANDATORY DEPENDENCIES:</strong> 
    This code requires a working installation of <code>dolfin_mech</code> and <a href="https://fenicsproject.org/"><code>fenics</code></a>.
</div>

<div style="background-color: #fff3e0; border-left: 6px solid #ff9800; padding: 15px; margin: 10px 0;">
    <strong style="color: #e65100;">⚠️ REMARK DEPENDENCIES:</strong> 
    You might have to reinstall dolfin mech using <code>pip install "git+https://github.com/th0maslavigne/dolfin_mech_devel_lavigne.git@master"</code> after installation completed until we fix minimal version in dependencies of the project when it **might?** be accepted by M. Genet in <code>dolfin_mech</code> project. Currently it is in the Makfile, so we need to remember to fix it too at release.
</div>

---

## The Core Idea: Compositional Mechanics

The design philosophy of `rosaly_hydrogels` is to decouple the physics of a mechanical problem into independent, reusable components. Instead of monolithic solvers, simulations are "composed" by selecting specific modules from the framework:

### 0. Mesh & Geometries (`mesh_geometries/`)

The foundation of the simulation. The library provides automated wrappers for complex biological shapes.

* **Role:** Generates tagged meshes for **Cornea**, **Cylinders**, and **Boxes** using Gmsh, ensuring boundary conditions are correctly mapped to physical surfaces.

### 1. Kinematics (`kinematics/`)

Defines the **geometric transformation** and the measure of strain.

* **Role:** Computes the deformation gradient  or Green-Lagrange strain . This is critical for **Inverse Problems** where we identify the stress-free configuration from medical imaging.

### 2. Operators (`operators/`)

These represent **individual terms in the weak form** of the Partial Differential Equations (PDEs).

* **Role:** Specialized for hydrogels, including `fluid_stress`, `darcy_gradient`, and `change_rate`. Equilibrium is built by summing these "plug-and-play" operators.

### 3. Materials (`materials/`)

The **constitutive laws** relating kinematics to stresses.

* **Role:** Manages material parameters and constitutive behavior (Hyperelasticity, Poroelasticity) specifically tuned for collagen matrices and smooth muscle cell populations.

### 4. Problems (`problems/`)

The **orchestrator** that brings everything together.

* **Role:** Links the mesh, kinematics, and operators into a FEniCS `NonlinearVariationalProblem`.

### 5. Time Integrator (`core/`)

Manages the **evolution of the system** over time.

* **Role:** Handles incremental stepping and Newton-Raphson iterations, essential for capturing the **transient** nature of poroelastic consolidation.

---

## Repository Structure

The project follows a standard Python package structure:

```text
.
├── docker/                # Multi-stage Dockerfiles (Stable, Dev, FEniCSx)
├── docs/                  # Sphinx documentation & geometry resources
├── src/rosaly_hydrogels/  # MAIN PACKAGE
│   ├── materials/         # Constitutive laws & parameters
│   ├── mesh_geometries/   # Gmsh templates (Cornea, Box, Cylinder)
│   ├── operators/         # Fluid stress, Darcy, and rate operators
│   ├── io/                # XDMF, CSV, and logging utilities
│   └── debug/             # Mesh verification tools
├── tests/                 # VALIDATION SUITE
│   ├── integration/       # Integration tests
│   └── unit/              # Component-level tests
└── demos/                 # EXAMPLE APPLICATIONS

```

## Installation & Usage

<div style="background-color: #fff3e0; border-left: 6px solid #ff9800; padding: 15px; margin: 10px 0;">
    <strong style="color: #e65100;">⚠️ WARNING:</strong> 
    In recent python environment (python3) <code>pip</code> might not run, you should use <code>pip3</code>. <code>pip</code> has been kept in the following for its general referring.
</div>

<div style="background-color: #fff3e0; border-left: 6px solid #ff9800; padding: 15px; margin: 10px 0;">
    <strong style="color: #e65100;">⚠️ REMARK DEPENDENCIES:</strong> 
    You might have to reinstall dolfin mech using <code>pip install "git+https://github.com/th0maslavigne/dolfin_mech_devel_lavigne.git@master"</code> after installation completed until we fix minimal version in dependencies of the project when it **might?** be accepted by M. Genet in <code>dolfin_mech</code> project. Currently it is in the Makfile, so we need to remember to fix it too at release.
</div>


### Docker

FEniCS dependencies are complex. The easiest way to run the code is using the provided [Docker](https://docs.docker.com/) images (either `dolfin`, `dolfin_mech` or `rosaly_hydrogels` depending on your need for a specific `dolfin_mech`, or `rosaly_hydrogels` version and installing pipeline.).

1. **Build the image:**

A rosaly_hydrogels project image dircetly (from branch main) is provided. After cloning the repo and moving inside its root:
```bash
docker build  --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t rosaly_hydrogels:latest -f docker/rosaly_hydrogels/Dockerfile .
```


DockerFiles including a working installation of [`dolfin_mech`](https://pypi.org/project/dolfin-mech/) from pypi and [`dolfin_mech@devel`](https://pypi.org/project/dolfin-mech/) from the github devel branch are provided:
```bash
docker build  --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t dolfin_mech:latest -f docker/dolfin_mech/Dockerfile .
```

If you aim in modifying or targetting a specific version of [`dolfin_mech`](https://pypi.org/project/dolfin-mech/):
```bash
docker build  --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t dolfin:v2019.2.0.dev0 -f docker/dolfin/Dockerfile .

```

Inside the environment, install [`dolfin_mech`](https://pypi.org/project/dolfin-mech/): `pip install dolfin_mech` for user-only usage or `git clone https://github.com/mgenet/dolfin_mech && cd dolfin_mech && pip install -e .[dev,docs]` for dolfin_mech developers.


2. **Run the container:**
Assuming the following folder organization:
```bash
project
├── outputs
└── source
```
You can run the project image by mounting the `source` and the `outputs` as
```bash
docker run -ti --rm -u $(id -u):$(id -g) --mount type=bind,src=$(pwd)/source,dst=/hydrogels/source --mount type=bind,src=$(pwd)/outputs,dst=/hydrogels/outputs dolfin:v2019.2.0.dev0
```

3. **Install the package:**

You can install the package for use only from the `root` of the project:
```bash
pip install .
```

You can install this package in editable mode:
```bash
pip install -e .[dev,docs]
```

> [!NOTE]
> If you use `vscode`, coupled with the `DevContainer` extension, the `.devcontainer/` folder can be used to dynamically couple your vscode environment and the docker environment (see `.devcontainer/devcontainer.json`). 

> [!WARNING]
> **ARM64 (mac) force x86_64 Architecture (Rosetta 2):**
>
> `docker build --platform linux/amd64 --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t dolfin:v2019.2.0.dev0 -f docker/dolfin/Dockerfile .`



<!--

### Option 2: Local Installation

If you have a working `FEniCS + dolfin_mech` installation (via Conda or Spack or locally), you can install the package for use only from the `root` of the project:

```bash
pip install .

```

You can install this package in editable mode:

```bash
pip install -e .[dev,docs]

```

---

### Option 3: Conda installation

In order to install both `dolfin_mech` and `hydrogels` libraries using `conda`, run:

```bash
conda create -y -c conda-forge -n hydrogels fenics=2019.1.0 matplotlib=3.5 meshio=5.3 mpi4py=3.1.3 numpy=1.23 pandas=1.3 pip python=3.10 vtk=9.2
conda activate hydrogels
pip install dolfin_mech
pip install .

```

> [!WARNING]
> Currently, we use an unpushed version of `dolfin_mech`. Replace `pip install dolfin_mech` with `pip install "git+https://github.com/th0maslavigne/dolfin_mech_devel_lavigne.git@master"`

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

-->

--- 

## Developping
Development

The project includes a `Makefile` to streamline common tasks (accessible using `make help`):

* `make install`: Install the package and dependencies.
* `make test`: Run the full test suite (Integration + Unit).
* `make docs`: Build the Sphinx documentation.


## Running a Simulation

To run for example the Terzaghi consolidation benchmark:

```bash
cd demos/analytical_consolidation_1D/single_step/
python3 main.py
```

# Documentation

Documentation is generated using `sphinx` (TODO add link). You can build it locally by running (from root folder):
```bash
sphinx-build -d html docs/src/ ../build_docs/
```

## Authors & Funding

* **Authors:** Thomas Lavigne, Jean-Marc Allain, Jules Dichamp
* **Contributors:** Gaspard Deremble
* **Affiliation:** LMS, École Polytechnique
* **Funding:** ANR ROSALY

---

*Date: 14/01/2026*

<div style="background-color: #fff3e0; border-left: 6px solid #ff9800; padding: 15px; margin: 10px 0; border-radius: 4px;">
<strong style="color: #e65100;">⚠️ PRE-COMMIT REQUIRED FOR CONTRIBUTORS:</strong>

To maintain code quality and consistent formatting, <code>pre-commit</code> must be installed before submitting code.

<code>sudo apt update && sudo apt install pipx</code>

<code>pipx ensurepath</code>

<code>pipx install pre-commit</code>

<code>source ~/.bashrc</code>

<code>pre-commit install</code>

<em>Note: If you encounter permission issues with the .git directory, run: <code>sudo chown -R $USER:$USER .</code></em>
</div>
