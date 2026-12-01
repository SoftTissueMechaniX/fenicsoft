# `fenicsoft` 
![Python](https://img.shields.io/badge/python-3.10+-blue)
![FEniCS](https://img.shields.io/badge/FEniCS-v2019.2.dev0-green)
[![License: LGPL v3](https://img.shields.io/badge/license-LGPL--3.0-blue)](https://github.com/SoftTissueMechaniX/fenicsoft/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-gh--pages-orange)](https://softtissuemechanix.github.io/fenicsoft)


> [![dolfin_mech](https://img.shields.io/badge/dolfin_mech-orange)](https://github.com/SoftTissueMechaniX/dolfin_mech)
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8010870.svg?style=flat-square)](https://doi.org/10.5281/zenodo.8010870)
> [![Release](https://img.shields.io/badge/release-v2026.12.1-blue)](https://github.com/SoftTissueMechaniX/dolfin_mech/releases/tag/v2026.12.1)
> [![Docs](https://img.shields.io/badge/docs-orange)](https://softtissuemechanix.github.io/dolfin_mech)

`fenicsoft` is a finite element toolbox for the **mechanics of soft and active materials**: hyperelastic and
anisotropic solids, saturated poro-elastic mixtures, cell-populated gels whose cells contract (Hill chain), migrate,
proliferate and reorient, and the **identification** of their parameters from experiments.

It is built upon [`dolfin_mech`](https://github.com/SoftTissueMechaniX/dolfin_mech)
([docs](https://softtissuemechanix.github.io/dolfin_mech), [`FEniCS 2019`](https://fenicsproject.org/)-based) and adds
constitutive laws, weak-form operators, tagged Gmsh geometries, load steps and time integration, nondimensionalisation,
input/output utilities and an NLopt identification driver, verified against analytical benchmarks.

It was started within the **ANR ROSALY** project (collagen hydrogels populated with smooth muscle cells); its
applications include gel consolidation and inflation, microtissue contraction (free, in a well, on pillars) and cornea
indentation.

> Environment stack. The restructured version of `dolfin_mech` is mandatory for compatibility with the `fenicsoft`
> operators. Versions: pinned ones are given; the others are the latest compatible ones at image build time.

> Name | Module | Version | Needed by | Source / Documentation |
>| --- | --- | --- | --- | --- |
>| **Dolfin Mech** | `dolfin_mech` | `>=2026.12.1` (restructured, release [`v2026.12.1`](https://github.com/SoftTissueMechaniX/dolfin_mech/releases/tag/v2026.12.1)) | package | [![Docs](https://img.shields.io/badge/docs-orange)](https://softtissuemechanix.github.io/dolfin_mech) |
>| **FEniCS** | `dolfin` | `2019.2.0.dev0` | package | [![`FEniCS 2019`](https://img.shields.io/badge/FEniCS-orange)](https://fenicsproject.org/) |
>| **Gmsh** | `gmsh` | unpinned | package (`mesh_geometries`) | [![`gmsh`](https://img.shields.io/badge/gmsh-orange)](https://gmsh.info/) |
>| **meshio** | `meshio` | unpinned | package (`io.mesh`) | [![`meshio`](https://img.shields.io/badge/meshio-orange)](https://pypi.org/project/meshio/) |
>| **h5py** | `h5py` | unpinned | package (`io.xdmf_units`) | [![`h5py`](https://img.shields.io/badge/h5py-orange)](https://www.h5py.org/) |
>| **mpi4py** | `mpi4py` | unpinned | package | [![`mpi4py`](https://img.shields.io/badge/mpi4py-orange)](https://mpi4py.readthedocs.io/) |
>| **Numpy** | `numpy` | `>=1.21,<1.23` (pinned in the Docker images, FEniCS 2019) | package | [![`numpy`](https://img.shields.io/badge/numpy-orange)](https://pypi.org/project/numpy/) |
>| **NLopt** | `nlopt` | `<2.10` | `optimisation.run_nlopt` (imported on call) | [![`nlopt`](https://img.shields.io/badge/nlopt-green)](https://github.com/stevengj/nlopt) |
>| **SciPy, pandas, Matplotlib, PyVista, ImageIO** | | unpinned | demos, post-processing, tests | [![`scipy`](https://img.shields.io/badge/scipy-green)](https://scipy.org/) |

The Docker images also install `trimesh`, `rtree`, `statsmodels`, `scikit-optimize` and `pytz`, which `fenicsoft` does
not import.

> [!CAUTION]
> **MANDATORY DEPENDENCIES:**
> This code requires a working installation of `dolfin_mech` (restructured version) and [`fenics`](https://fenicsproject.org/) 2019.
> Install the release `v2026.12.1` of [`SoftTissueMechaniX/dolfin_mech`](https://github.com/SoftTissueMechaniX/dolfin_mech) from GitHub (PyPI may lag behind) with
> `pip install "git+https://github.com/SoftTissueMechaniX/dolfin_mech.git@v2026.12.1"` (done by `make install`).

---

## The Core Idea: Compositional Mechanics

A simulation is *composed*: `dolfin_mech` provides the problem container (`Problem`), the kinematics
(`Kinematics`), the nonlinear solver and the time integrator; `fenicsoft` provides the physics blocks plugged into it.
The weak form is the sum of independent operators, each one fed by a constitutive law.

| Sub-package | Role | Main content |
| --- | --- | --- |
| `mesh_geometries` | Tagged Gmsh meshes (domains, boundaries, refinement zones) | `Box`, `Rectangle`, `Cylinder`, `CubeMinusCylinder`, `Cornea`, `MicrotissuePillars` geometries and generators |
| `materials` | Constitutive laws $\Psi \to \mathbf S, \mathbf P, \boldsymbol\sigma$ and parameters | `iso` (Neo-Hooke, Kirchhoff, exponential), `volumetric` (penalties; `CompactionVolumetricPenalty`: barrier at $J_{\min} = \Phi_{s,0} + \Phi_c$), `permeability` ($k(\phi_\ell)/\eta$: `constant`, `kozeny_carman`, `holmes_mow`, `compaction_power`; $\mathbf K_L = (k/\eta) J\mathbf C^{-1}$), `saturated_mixture` ($J_{\min}$, $\Phi_\ell$, $\phi_\ell$, $\phi_s$), `cell.active` (`activation.ActivationSchedule` $\alpha(t)$ from `ActivePowerConfig`, `ActivatedStep` + `configs_from_steps`: $\alpha$ carried by its step, `iso` cell prestress, `hill` chain SEE–(CE ∥ PEE): $\mathbf S_h = \Phi_c T_e/I_4\,\mathbf f_0\otimes\mathbf f_0$, `check_uniqueness`), `orientation` (fibre direction $\mathbf f_0$, `fiber_reorientation_angle`; `display`: current fibre, tilt, order parameter), `cell_fraction` (prescribed $\phi_c$), `domain_fields` (cell / interior-vertex indicators of a sub-domain), incompressible Neo-Hooke, parameter conversions |
| `operators` | One term of the weak form each | `hyper_elasticity` (PK1/PK2/energy), `fluid_stress` (PK1/PK2, optional $\Phi_c$: bi- or triphasic), `DarcyGradient`, `ChangeRate`, `InterfaceResistance`, `cell` (diffusion, haptotaxis, clipped proliferation, `OrientationChange`, `ContractileEvolution` $R_a$ of the Hill chain), incompressibility constraint; `ResidualRows`: per residual row, quadrature degree $q_r$ (`measure`) and `scale_factor` $s_r v/\mathcal N_r$ |
| `constraints` | Kinematic constraints built from expressions on faces | `ExpressionFaceConstraint`, `add_expression_constraint` (e.g. rigid rotation of a face) |
| `integration` | Load steps and time integration on top of `dolfin_mech` | `Step` (duration, time increments, plateau floor, XDMF `write_period`: substeps or `TimeInterval`), `add_step` / `add_steps` (register on the `dolfin_mech` problem, `min_simu_seconds` and `write_period` included), `DecimatedTimeIntegrator` (XDMF output throttled by each step's `write_period`, plateau exit, selected XDMF fields, logs on rank 0 only) |
| `io` | File input/output: workspace, mesh files, checkpoints, CSV, logs, results back in SI | `configure_environment`, `convert_msh_to_xdmf`, `load_mesh_data`, `write_submesh_to_xdmf`, `write_function_checkpoint`, `read_function_checkpoint`, `redimensionalize_results` ($\mathbf X \leftarrow L_0\hat{\mathbf X}$, $t \leftarrow t_0\hat t$), `is_redimensionalized`, `read_time_stamps`, `read_qois`, CSV (`export_to_csv`, `read_csv_columns`, `transpose_csv`), `configure_logging`, `exit_now` |
| `mesh` | Operations on `dolfin` meshes in memory (serial) | `extract_submesh_by_tags`, `project_facet_tags`, P1/DG0 field gather, interpolation onto a submesh, `closest_vertex` |
| `scaling` | Characteristic scales of a dimensionless solve | `CharacteristicScales` ($L_0, \mu_0, \rho_0$, $t_0 = L_0^2\eta/(k\kappa)$; $\hat x = x/X_0$ on floats and UFL), `nondimensionalize_step` (steps, write period included, in $\hat t = t/t_0$) |
| `debug` | Mesh verification | `check_mesh_quality`, `tagging_sanity_check`, `get_mesh_object_size_stats` |
| `optimisation` | Parameter identification: serial NLopt driver, one simulation per evaluation | `Worker` (`simulate(p) -> {name: array}`, user model), `SerialRunner` / `MpiRunner` (execute a worker in-process or in an `mpirun` subprocess: time-out, logs, readable run folder `worker.json` / `parameters.json` / `outputs.json` / `status.json`), `BoundedParameter` (unit-box scaling), `curve_rmse` / `combined_rmse` (reference interpolated at the simulated times), `EvaluationLog` (`evaluations.csv`, failures included), `Identification` (`cost(outputs)`, failure penalty, extra runs), `run_nlopt`, `report` (run settings and summary); `python -m fenicsoft.optimisation <run_dir>`: MPI entry point |
| `ufl_functions` | Newton-safe UFL guards shared by laws and operators | `piecewise`, `floored` $\max(x, x_f)$, `capped` $\min(x, x_c)$, `macaulay` $\langle x\rangle_+$, `macaulay_negative` $\langle x\rangle_-$ |

Docstrings (Sphinx, Google style) give for each object its objective and its equation: start from the API documentation.

---

## Repository Structure

```text
.
├── src/fenicsoft/          # MAIN PACKAGE (sub-packages above)
├── demos/                  # ELEMENTARY DEMOS (simple geometries, one physics each; table below)
│   ├── applications/       # Complex demos (real geometries, reproduced experiments)
│   ├── run_demos.sh        # Smoke run of every demo (`make demos`)
│   └── smoke.py            # One converged increment per time step (used by run_demos.sh)
├── tests/
│   ├── unit/               # Component-level tests (one folder per sub-package)
│   ├── integration/        # Full solves: Terzaghi (incl. nondimensionalisation, plateau exit), materials
│   │                       # (Hill one element vs 0D), meshing, optimisation (polynomial worker, demo identifications)
│   ├── environment/        # Installation checks
│   ├── conventions/        # Code rules (explicit tolerances, load steps via integration.add_step)
│   └── conftest.py         # Shared test helpers
├── docs/src/               # Sphinx documentation (conf.py, index.md, extensions in _ext/); TikZ schematics in _static/resources
├── archives/               # Superseded code kept for reference (not installed, tested nor linted; in the docs)
├── docker/                 # Dockerfiles: dolfin, dolfin_mech, fenicsoft (+ CI "env" stage), fenicsx (FEniCSx 0.10, standalone)
├── .devcontainer/          # VS Code dev container
├── .github/workflows/      # GitHub Actions (docs, tests and demos) on the mirror
├── .gitlab-ci.yml          # GitLab CI on the Koda runners
├── .kodalabo/              # Artifactory repositories of the Koda project (PyPI proxy, CI image)
├── asimov/                 # How to connect to and run jobs on the LMS server asimov
├── Makefile                # Development tasks (`make help`)
└── pyproject.toml          # Package metadata, ruff, pytest and coverage settings
```

### Demos

Elementary demos (`demos/`):

| Demo | Physics |
| --- | --- |
| `analytical_consolidation_1D` | Terzaghi consolidation (plane strain), compared with the analytical solution; single step or with an initialising step, in SI or nondimensionalised (by the parameters or by the operators' `scale_factor`), see its `README.md` |
| `analytical_consolidation_1D/terzaghi_identification` | Identification of $(E, k)$ of the Terzaghi column from its settlement and impermeable-face pressure: serial NLopt, each solve on MPI (`terzaghi_worker.py`), $k$ on a logarithmic unit scale; tests in its `test/` folder |
| `transient_thermic` | Transient heat diffusion in a rectangle, single step or with an initialising step |
| `cube_hgo` | Cube with an isotropic exponential (HGO-type) matrix, clamped and pressed |
| `beam_flexion` | Neo-Hookean beam clamped at one end, bent by a rigid rotation of the other end imposed with `constraints.add_expression_constraint` (one step) |
| `cylinder_bending_identification` | Identification of $(E, \nu)$ of a neo-Hookean cantilever cylinder (end force from a CSV) against the analytical tip deflection and anticlastic $u_y$: NLopt in a serial driver (`main.py`), each solve on `--np` MPI ranks (worker `cylinder_worker.py`), log of every evaluation, failed solves penalised; Docker batch for asimov (`batch_cylinder_bending_identification.sh`); tests in its `test/` folder |
| `smooth_muscle_cells/cell_continuity_equation` | Cell diffusion, haptotaxis and proliferation alone (no mechanics) |
| `smooth_muscle_cells/monophasic_environment/rectangle_iso_contracted` | Isotropic cell contraction of a gel block, free or clamped on two faces |
| `smooth_muscle_cells/porous_hydrogel/cube_iso_contraction` | Triphasic gel (solid, liquid, cells) contracting in a well |
| `smooth_muscle_cells/porous_hydrogel/hill_box` | Gel slab clamped on two faces, contracted by Hill-chain cells (CE evolution $R_a$, optional cell transport and reorientation); nondimensionalised by the parameters, quadrature degree per residual row (`ResidualRows`), SI outputs and orientation post-processing; tests in its `test/` folder, see its `README.md` |
| `smooth_muscle_cells/porous_hydrogel/hill_cylinder_free` | Free-floating gel cylinder (drained and traction-free on its whole boundary, isostatic 3-2-1 support), same Hill-chain model as `hill_box`; height change, radius change and $V/V_0$, see its `README.md` |

Applications (`demos/applications/`):

| Demo | Physics |
| --- | --- |
| `hydrogel_inflation` | Inflation of a channel in a poroelastic hydrogel (full and reduced meshes) |
| `cylinder_jellyfish_contraction` | Cell-seeded collagen cylinder contraction (Manzano et al. 2015), three variants |
| `push_cornea` | Cornea indentation: material identification (SVK / HGO-type, constant, linear or exponential through-thickness gradient), see its `README.md` |
| `gradient` | Through-thickness gradient fields on the cornea |
| `hill_microtissue_pillars` | Hill-chain gel held by twelve mushroom micropillars (Mostert et al. 2026): stage A biaxial, cut to the core patch, stage B uniaxial release; gel/pillar split by `fenicsoft.materials.domain_fields`, nondimensionalised by the parameters, SI checkpoints and Docker batch; supersedes the archived `microtissue_pillar_spherical`, see its `README.md` |
| `mostert2026_constraints` | Supplementary codes of the Mostert et al. 2026 comparison: one Hill-chain gel model under three constraints (free-floating disc, disc in a rigid well, twelve pillars cut to four), sweep over the maximal isometric tension $f_{max}$ (`launch_sweep.sh`, `sweep_case.py`, `collect_sweep.py`), pillar case calibrated on static deflections; TikZ schematics and article figures in `figures/`, see its `README.md`; `make demos-all` / `demos-asimov` run one case per constraint ($f_{max}$ = 100 kPa) as `launch_sweep.sh` does |

Each demo module docstring states the geometry, the boundary conditions (with a figure), the residuals and the validation.
A demo may carry its own tests in a `test/` sub-folder (they import the demo); `make test` does not collect them: run
`pytest <demo>/test`.

---

## Installation

> [!WARNING]
> **Python 3 Pip Usage:** in recent Python environments, use `pip3` if `pip` is not available.

### Docker images

FEniCS dependencies are complex: use the provided [Docker](https://docs.docker.com/) images. From the root of the repository:

| Image | Content | Build |
| --- | --- | --- |
| `fenicsoft:latest` | FEniCS 2019 + `dolfin_mech` `v2026.12.1` + `fenicsoft` (installed from the current source) | `docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t fenicsoft:latest -f docker/fenicsoft/Dockerfile .` |
| `dolfin_mech:latest` | FEniCS 2019 + `dolfin_mech` `v2026.12.1` | `docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t dolfin_mech:latest -f docker/dolfin_mech/Dockerfile .` |
| `dolfin:v2019.2.0.dev0` | FEniCS 2019 only (used by the dev container) | `docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t dolfin:v2019.2.0.dev0 -f docker/dolfin/Dockerfile .` |
| `fenicsx:0.10.0` | FEniCSx 0.10 and post-processing packages (standalone, `fenicsoft` does not run on it) | `docker build -t fenicsx:0.10.0 -f docker/fenicsx/Dockerfile .` |

`dolfin_mech` is the GitHub release named by `ARG DOLFIN_MECH_REF` in the Dockerfiles (default `v2026.12.1`, same as
`DOLFIN_MECH_REF` in the `Makefile`); another release: `--build-arg DOLFIN_MECH_REF=<tag>`.

> [!WARNING]
> **ARM64 (Apple silicon):** add `--platform linux/amd64` to `docker build` (x86_64 emulation with Rosetta 2).

Run a container with the repository mounted (example with the `dolfin` image, user `fenics_user`):

```bash
docker run -ti --rm -u $(id -u):$(id -g) \
    --mount type=bind,src=$(pwd),dst=/home/fenics_user/fenicsoft \
    -w /home/fenics_user/fenicsoft dolfin:v2019.2.0.dev0
```

then install the package (next section). In the `fenicsoft` image, the package is already installed and the user is `fenicsoft_user`.

### Package

From the root of the repository, inside an environment with FEniCS 2019:

```bash
make install            # dolfin_mech v2026.12.1, editable install with [dev,docs], pre-commit hooks
# or, by hand (dolfin_mech first: its release is not on PyPI):
pip install "git+https://github.com/SoftTissueMechaniX/dolfin_mech.git@v2026.12.1"
pip install -e .[dev,docs]
```

`pip install .` installs the package for use only.

### VS Code dev container

`.devcontainer/devcontainer.json` opens the repository in the `dolfin:v2019.2.0.dev0` image (build it first, see above),
runs `make install` and configures Python, Pylance and Ruff (tabs, Google docstrings, format on save).
The documentation built by `make docs` is written to `/home/fenics_user/docs_output`, bound to
`../../local/build_docs` on the host.

---

## Usage

### Running a demo

```bash
cd demos/analytical_consolidation_1D/single_step/
python3 main.py              # writes ./outputs (relative to the current folder)
mpirun -n 4 python3 main.py  # parallel run
```

### Checking all demos

`make demos` runs every demo and application listed in `demos/run_demos.sh` in smoke mode (`demos/smoke.py`): each time
step stops at its first converged increment, then the script goes on as usual (writes, checkpoints, next stage,
post-processing). It checks in minutes that a change did not break a demo (issue #86, first step towards CI/CD).
The runs happen in a copy of `demos/` (`build/demos_smoke/`, one log per entry in `logs/`): your outputs are not
touched. Exit code 1 if an entry fails.

```bash
make demos                                        # light demos (laptop); heavy ones are SKIPped
make demos DEMOS_ARGS="--only hill --np 2"        # entries matching a regex (and the stages they need), on 2 ranks
make demos-all                                    # heavy applications included (out of memory on a laptop: asimov)
bash demos/run_demos.sh --list                    # entries and flags
```

On asimov, `make demos-asimov` runs the same, heavy applications included, in the `fenicsoft:latest` image (clone
mounted on `/app` with its sources first on `PYTHONPATH`, no image rebuild; JIT cache in the volume
`fenicsoft-dijitso-cache-<user>`), with `DEMOS_NP` ranks (default 16) and `DEMOS_MEM` memory (default `128g`):

```bash
nohup make demos-asimov > demos_asimov.log 2>&1 &                       # from the clone on asimov
make demos-asimov DEMOS_NP=30 DEMOS_ARGS="--only pillars --timeout 7200"  # other ranks, subset, longer limit
```

A new demo is added to `ENTRIES` in `demos/run_demos.sh`: a script (smoke mode), a `-c <code>` post-processing call of a
batch or a `-m pytest ... test` folder of a demo (run unchanged), with the flags `heavy`, `mpi`, `after=<entry>`, `max=<N>`.

### Development tasks

The `Makefile` gathers the common tasks (`make help`):

| Target | Action |
| --- | --- |
| `make install` | `dolfin_mech` release `DOLFIN_MECH_REF` (default `v2026.12.1`), editable install with `[dev,docs]`, `pre-commit install` |
| `make linter` / `make format` | `ruff check` / `ruff format` |
| `make test` / `make test-fast` | Full test suite (`pytest`) / without the slow Terzaghi and demo-identification tests |
| `make cov` / `make cov-fast` / `make cov-ci` | Tests with coverage report (fails under 90 %) / without the slow tests (no threshold) / also without the `mpirun` tests (marker `mpi`) |
| `make docs` | Sphinx HTML documentation (warnings are errors), in `~/docs_output` |
| `make demos` / `make demos-all` / `make demos-asimov` | Smoke run of every demo: one converged increment per time step, progress and summary; `demos-all` adds the heavy applications, `demos-asimov` runs them in the Docker image with more ranks and memory |
| `make ci-image` | Build the CI image (`env` stage of `docker/fenicsoft/Dockerfile`) and upload its file system to Artifactory for GitLab CI (`ARTIFACTORY_TOKEN=<token>`, `CI_IMAGE_TAG=<tag>`) |
| `make clean` | Remove build artefacts, caches and every `outputs/` folder |

### Documentation

`make docs` builds the documentation (this README, then the API generated by `sphinx-autoapi`): core package, demos,
applications, tests and archives. Online: <https://softtissuemechanix.github.io/fenicsoft> (built from `main`).

### Continuous integration

The same sources are checked by GitLab CI on the Koda runners (`.gitlab-ci.yml`, merge requests and `main`: ruff check and format, package build, unit tests with coverage in the CI image uploaded by `make ci-image`, documentation published with GitLab Pages) and by GitHub Actions on the mirror [`SoftTissueMechaniX/fenicsoft`](https://github.com/SoftTissueMechaniX/fenicsoft) (`.github/workflows/`):

| Workflow | When | What |
| --- | --- | --- |
| `docs.yml` | each push on `main` (mirror); manual | `make docs` (warnings are errors), deployed to GitHub Pages by GitHub Actions (no `gh-pages` branch) |
| `tests.yml` | each push on `main` (mirror); every Monday; manual, any branch | `make cov-ci` and `make demos DEMOS_ARGS="--np 2"` (two parallel jobs) in the `env` stage of `docker/fenicsoft/Dockerfile`; the Monday run rebuilds the image without cache. `cov-ci` does **not** run the slow integration tests (Terzaghi consolidation solves, demo identifications) nor the `mpirun` tests (marker `mpi`) and has no coverage threshold: run `make cov` before a release |

Each push checks the change; the weekly run checks that the image still builds with the current upstream packages
(unpinned in the Dockerfile). The coverage HTML report and the demo logs are attached to each run (artifacts).

Once, on GitHub: Settings > Pages > Build and deployment > Source "GitHub Actions" (no branch: the GitLab push mirror
deletes the refs that GitLab does not have, a `gh-pages` branch would vanish at each mirror). The token
that pushes the mirror needs the `workflow` scope: GitHub refuses a push that changes `.github/workflows/` otherwise.

---

## Contributing

> [!WARNING]
> **PRE-COMMIT REQUIRED FOR CONTRIBUTORS:**
> `pre-commit` (ruff check and format) must be installed before submitting code (`make install` does it).
>
> ```bash
> sudo apt update && sudo apt install pipx
> pipx ensurepath
> pipx install pre-commit
> source ~/.bashrc
> pre-commit install
> ```
> *Note: if you encounter permission issues with the .git directory, run `sudo chown -R $USER:$USER .`*

Conventions:

* **Docstrings:** Sphinx autodoc, Google style, short. First line = objective; then the equation (`.. math::`);
  `Args`/`Returns` without types (the type hints carry them); no history. Tests: one line stating what is verified.
* **Demos:** elementary cases on simple geometries in `demos/`, complex cases in `demos/applications/`. The module
  docstring gives the problem, the boundary conditions (figure), the residuals and the validation.
* **Schematics:** TikZ sources in `docs/src/_static/resources/<name>.tex`, committed with their `.svg`
  (build command in the header of each `.tex`: `pdflatex <name>.tex && pdftocairo -svg <name>.pdf <name>.svg`).
* **Archives:** superseded code goes to `archives/` (see `archives/README.md`), out of the package and tests; it stays
  in the documentation under "Archives (not maintained)".
* **Line length:** 120 columns, tabs for indentation (`ruff`).
* **Tests:** every float comparison states its tolerance (`pytest.approx(rel=, abs=)`, `math.isclose(rel_tol=, abs_tol=)`,
  `np.isclose` / `np.allclose` / `assert_allclose(rtol=, atol=)`): the defaults are hidden and scale dependent.
  Exact arithmetic: `rel=1e-12, abs=0.0`; a zero target: `rel=0.0, abs=...`. Guard:
  `tests/conventions/test_explicit_tolerances.py`.
* **Load steps:** a demo describes its steps as `fenicsoft.integration.Step` (or `ActivatedStep` when an activation
  $\alpha(t)$ goes with each step, read back by `configs_from_steps`) in its `UserInputs` and registers them with
  `integration.add_steps(problem, steps)` (one step: `integration.add_step`), never `problem.add_step(Deltat=...)`,
  which drops `min_simu_seconds`. Guard: `tests/conventions/test_load_steps.py`.
* **UFL guards:** floors, caps and positive/negative parts go through `fenicsoft.ufl_functions` (`floored`, `capped`,
  `macaulay`, `macaulay_negative`, all built on `piecewise`), not an inline `dolfin.conditional`.

---

## License

`fenicsoft` is distributed under the GNU Lesser General Public License v3.0 (`LGPL-3.0-only`, text in
[`LICENSE`](https://github.com/SoftTissueMechaniX/fenicsoft/blob/main/LICENSE)), the license of `dolfin_mech` and of
FEniCS (`dolfin`). It imports GPL packages: `gmsh` (GPL-2.0-or-later) and, through `dolfin_mech`, `myPythonLibrary`,
`myVTKPythonLibrary` and `vtkpython_cbl` (GPL-3.0): a distribution that bundles them, such as the Docker images, also
follows the GNU GPL v3.

---

## Authors & Funding

* **Authors:** Thomas Lavigne, Jean-Marc Allain, Jules Dichamp
* **Contributors:** Gaspard Deremble, Parsa Namazian
* **Affiliation:** LMS, École Polytechnique
* **Funding:** ANR ROSALY

*Date: 01/12/2026*
