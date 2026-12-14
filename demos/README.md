# Demos

Elementary demos (one physics, simple geometry) sit in this folder; applications (real geometries, reproduced
experiments) in `applications/`. The module docstring of each demo, and its `README.md` when it has one, gives the
problem, the unknowns, the weak form, the boundary conditions (figure) and the outputs.

## Run a demo

In the `fenicsoft` container (see the root `README.md`), from the demo folder:

```bash
cd demos/analytical_consolidation_1D/single_step
python3 main.py                # results in ./outputs
mpirun -n 4 python3 main.py    # parallel run
```

A demo may carry its own tests in a `test/` sub-folder (they import the demo): `pytest <demo>/test`. `make test` does
not collect them.

## Catalogue

Elementary demos (`demos/`):

| Folder | Physics |
| --- | --- |
| `analytical_consolidation_1D/` | Terzaghi consolidation against the analytical solution: single step, initialising step, nondimensionalised by the parameters or by the operators' scale factors |
| `analytical_consolidation_1D/terzaghi_identification/` | Identification of $(E, k)$ from the settlement and the pressure (NLopt, one MPI solve per evaluation) |
| `transient_thermic/` | Transient heat diffusion in a rectangle |
| `cube_hgo/` | Clamped cube with an isotropic exponential (HGO-type) matrix, pressed |
| `beam_flexion/` | Neo-Hookean beam bent by a rigid rotation of its end (`constraints.add_expression_constraint`) |
| `cylinder_bending_identification/` | Identification of $(E, \nu)$ of a cantilever cylinder against the analytical tip deflection |
| `smooth_muscle_cells/cell_continuity_equation/` | Cell diffusion, haptotaxis and proliferation, without mechanics |
| `smooth_muscle_cells/monophasic_environment/rectangle_iso_contracted/` | Isotropic cell contraction of a gel block, free or clamped on two faces |
| `smooth_muscle_cells/porous_hydrogel/cube_iso_contraction/` | Triphasic gel (solid, liquid, cells) contracting in a well |
| `smooth_muscle_cells/porous_hydrogel/hill_box/` | Gel slab clamped on two faces, contracted by Hill-chain cells (optional transport and reorientation) |
| `smooth_muscle_cells/porous_hydrogel/hill_cylinder_free/` | Free-floating gel cylinder, same Hill-chain model: height, radius and volume changes |

Applications (`demos/applications/`):

| Folder | Physics |
| --- | --- |
| `hydrogel_inflation/` | Inflation of a channel in a poro-elastic hydrogel (full and reduced meshes) |
| `cylinder_jellyfish_contraction/` | Contraction of a cell-seeded collagen cylinder (Manzano et al. 2015), three variants |
| `push_cornea/` | Cornea indentation: material identification (SVK or HGO-type; constant, linear or exponential through-thickness gradient) |
| `gradient/` | Through-thickness gradient fields on the cornea |
| `hill_microtissue_pillars/` | Hill-chain gel held by twelve micropillars, then cut to its core patch (Mostert et al. 2026) |
| `mostert2026_constraints/` | Supplementary codes of Mostert et al. 2026: one gel model under three constraints (free disc, disc in a well, pillars), sweep over $f_{max}$ |

## Smoke run of every demo

`make demos` runs every entry of `run_demos.sh` in smoke mode (`smoke.py`): each time step stops at its first converged
increment, then the script goes on as usual (outputs, checkpoints, next stage, post-processing). It checks in minutes
that a change did not break a demo. The runs happen in a copy of `demos/` (`build/demos_smoke/`, one log per entry):
your outputs are not touched. The exit code is 1 if an entry fails.

```bash
make demos                                   # light demos (laptop); heavy ones are skipped
make demos DEMOS_ARGS="--only hill --np 2"   # entries matching a regex, on 2 MPI ranks
make demos-all                               # heavy applications included (needs a server)
```

Options and entry flags (`heavy`, `mpi`, `after=<entry>`, `max=<N>`): header of `run_demos.sh`. On the LMS server
asimov, `make demos-asimov` runs `demos-all` in the `fenicsoft` image (ranks and memory: `Makefile`; access:
`asimov/README.md`).
