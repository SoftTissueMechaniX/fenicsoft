# `fenicsoft`

![Python](https://img.shields.io/badge/python-3.10+-blue)
![FEniCS](https://img.shields.io/badge/FEniCS-2019-green)
[![License: LGPL v3](https://img.shields.io/badge/license-LGPL--3.0-blue)][license]
[![Docs](https://img.shields.io/badge/docs-online-orange)][docs]

`fenicsoft` is a finite element toolbox for the **mechanics of soft and active materials**: hyperelastic and
poro-elastic gels, cell-populated gels whose cells contract (Hill chain), migrate, proliferate and reorient, and the
**identification** of their parameters from experiments. It was started within the [ANR ROSALY][rosaly] project.

It complements [`dolfin_mech`][dolfin_mech] which already solves finite-strain mechanics with
[FEniCS 2019][fenics]: problem container, kinematics, Newton solver, time integrator. `fenicsoft` does not rewrite
them; it adds the physics blocks plugged into them (constitutive laws, weak-form operators) and the workflow around a
simulation (meshes, load steps, scaling, input/output, identification). It needs the restructured `dolfin_mech`
(release `v2026.12.1`), whose operator interface these blocks use; this release is not on PyPI yet, so the Docker
image and `make install` take it from GitHub.

## Showcase

| [Terzaghi consolidation][demo_terzaghi] | [Gel slab contracted by cells][demo_hill_box] |
| :---: | :---: |
| ![Poro-elastic column drained on one face, rollers on the lateral faces](docs/src/_static/resources/terzaghi_plane_strain.svg) | ![Gel slab clamped on its two x-faces, drained and traction-free elsewhere](docs/src/_static/resources/hill_box_bcs.svg) |
| Poro-elastic benchmark against the analytical solution; identification of $(E, k)$ from the settlement | Drained gel clamped on two faces, contracted by Hill-chain cells that migrate, proliferate and reorient |
| [**Microtissue on pillars**][demo_pillars] | [**Cornea indentation**][demo_cornea] |
| ![Gel microtissue held by twelve micropillars, coloured by sub-domain](docs/src/_static/resources/microtissue_pillars_geometry.png) | ![Cornea mesh coloured by boundary tag](docs/src/_static/resources/cornea_geometry.png) |
| Gel held by twelve micropillars, then cut to its core patch (Mostert et al. 2026) | Material identification, with constant or graded stiffness through the thickness |

All demos, with how to run and smoke-test them: [`demos/README.md`][demos].

## For users

> [!IMPORTANT]
> The provided Docker image is a way to run `fenicsoft`. FEniCS 2019 is a compiled C++/PETSc stack
> that `pip` cannot install, so neither `fenicsoft` nor `dolfin_mech` can bring it as a dependency. The image ships
> FEniCS 2019, `dolfin_mech` and `fenicsoft`.

From the root of a clone (Apple silicon: add `--platform linux/amd64` to `docker build`):

```bash
docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) \
    -t fenicsoft:latest -f docker/fenicsoft/Dockerfile .
docker run -ti --rm -v "$(pwd)":/home/fenicsoft_user/fenicsoft \
    -w /home/fenicsoft_user/fenicsoft fenicsoft:latest
```

Then, in the container, run a demo from its folder (results in `./outputs`):

```bash
cd demos/analytical_consolidation_1D/single_step && mpirun -n 4 python3 main.py
```

Each demo states its problem, weak form and boundary conditions in its module docstring; the [documentation][docs]
renders them next to the API.

## For developers

Work in the `dolfin` image (FEniCS 2019 only). It is possible to work through the VS Code dev container (`.devcontainer/`), or in any
container of it with the repository mounted, then:

```bash
make install   # dolfin_mech release, editable fenicsoft with [dev,docs], pre-commit hooks
make help      # all tasks: format, lint, tests, coverage, docs, demo smoke runs
```

Images and build options: [`docker/README.md`][docker]. Contribution process and code conventions:
[`CONTRIBUTING.md`][contributing].

## Repository structure

A simulation is composed: `dolfin_mech` holds the problem (unknowns, kinematics, solver, time integrator), `fenicsoft`
the blocks plugged into it. The weak form is a sum of operators, each one fed by a constitutive law.

```text
src/fenicsoft/
├── mesh_geometries/  tagged Gmsh geometries (box, cylinder, cornea, pillars, ...)
├── materials/        constitutive laws: elastic, volumetric, permeability, active cells
├── operators/        weak-form terms: hyper-elasticity, fluid stress, Darcy, cell evolution
├── constraints/      kinematic constraints on faces
├── integration/      load steps and time integration
├── scaling/          nondimensionalisation
├── io/ mesh/ debug/  files and logs, in-memory mesh operations, mesh checks
├── optimisation/     parameter identification (NLopt)
└── ufl_functions.py  Newton-safe UFL guards (floor, cap, Macaulay brackets)
demos/                elementary demos; applications/: real geometries and experiments
tests/                unit/, integration/, conventions/, environment/
```

Content of each sub-package: [`src/fenicsoft/README.md`][package]; equations and arguments: [API documentation][docs].

## Contributing

Contact the authors first (open an issue), then fork and open a merge request. One topic per merge request and at
most 500 changed lines: larger ones are closed without review. Details: [`CONTRIBUTING.md`][contributing].

## License

[LGPL-3.0-only][license], as `dolfin_mech` and FEniCS. The Docker images also bundle GPL packages (Gmsh, ...) and
therefore follow the GNU GPL v3.

## Authors and funding

**Authors:** Thomas Lavigne, Jean-Marc Allain, Jules Dichamp. **Contributors:** Gaspard Deremble, Parsa Namazian.
LMS, École Polytechnique. Funded by the [ANR ROSALY][rosaly] project (ANR-24-CE19-6123).

[docs]: https://softtissuemechanix.github.io/fenicsoft
[license]: https://github.com/SoftTissueMechaniX/fenicsoft/blob/main/LICENSE
[rosaly]: https://anr.fr/Projet-ANR-24-CE19-6123
[dolfin_mech]: https://github.com/SoftTissueMechaniX/dolfin_mech
[fenics]: https://fenicsproject.org/
[demos]: https://github.com/SoftTissueMechaniX/fenicsoft/blob/main/demos/README.md
[demo_terzaghi]: https://github.com/SoftTissueMechaniX/fenicsoft/tree/main/demos/analytical_consolidation_1D
[demo_hill_box]: https://github.com/SoftTissueMechaniX/fenicsoft/tree/main/demos/smooth_muscle_cells/porous_hydrogel/hill_box
[demo_pillars]: https://github.com/SoftTissueMechaniX/fenicsoft/tree/main/demos/applications/hill_microtissue_pillars
[demo_cornea]: https://github.com/SoftTissueMechaniX/fenicsoft/tree/main/demos/applications/push_cornea
[docker]: https://github.com/SoftTissueMechaniX/fenicsoft/blob/main/docker/README.md
[contributing]: https://github.com/SoftTissueMechaniX/fenicsoft/blob/main/CONTRIBUTING.md
[package]: https://github.com/SoftTissueMechaniX/fenicsoft/blob/main/src/fenicsoft/README.md
