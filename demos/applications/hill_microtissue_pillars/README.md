# Microtissue between pillars (biaxial, then uniaxial)

Active poro-elastic gel slab ($875 \times 875 \times 50\ \mu\text{m}$, three patches) seeded with contractile cells
(Hill chain) of random isotropic orientation, held by twelve mushroom-shaped micropillars clamped at their bases
(Mostert et al. 2026, `fenicsoft.mesh_geometries.microtissue_pillars`). Each pillar crosses the gel (shaft of
radius $r_p$) and carries a lid of radius $r_l$ **on top of the gel**, $z \in [T, T + t_l]$. Stage A: all twelve
pillars hold the gel (biaxial). Stage B: the side patches are released, the core patch stays on its four pillars
(uniaxial). The demo is self-contained (it imports no other demo); the cut and stage B reuse stage A. It supersedes the
archived `microtissue_pillar_spherical` (anisotropic active law, SI solve).

![Top view of the three gel patches and twelve pillars, and section of one pillar with its lid on the gel](/_static/resources/hill_microtissue_pillars_bcs.svg)

Gel: unknowns $\mathbf u, p, \varepsilon_a$, optionally $\Phi_c, \tilde\phi_s$ (`cell_transport`) and
$\theta, \varphi$ (`remodelling`), Hill chain, poromechanics and cell transport. Pillars
($\Omega_0^{pil}$): stiff Neo-Hooke + quadratic volumetric, permeability $r_k k_0$ (constant), cell-free:
$\Phi_c$ and $\varepsilon_a$ frozen by their rate term, $\int_{\Omega^{pil}} (x - x^n)/\Delta t\,\delta x$, so
$\lambda_a = 1$, $\Phi_c = 0$ (up to the $P_1$ interface vertices) and no cell flux crosses the interface;
$R_s$ takes the gel $\Phi_{s,0}$ in the pillars too (no substrate jump,
hence no haptotactic pull towards the pillars).
Residuals and options: module docstring of `pillars_biaxial.py`.

The solve is dimensionless (by the parameters) with $L_0 = T$ (gel thickness): $t_0 = T^2\eta/(k\,\kappa_{gel})
\approx 1$ s; the pillar moduli are divided by $\mu_0$. Inputs, outputs and checkpoints are SI.

| Demo file | Content |
| --- | --- |
| `pillars_biaxial.py` | stage A, shared by the cut and stage B: configuration (`UserInputs`, regions `PillarRegion`, `STAGE_A`), mesh (`build_geometry`, `build_mesh`), gel/pillar split (`build_pillar_fields`), unknowns (`initialise_problem`), gel laws (`build_permeability`, `build_materials`, `build_step_operators`), pillar laws (`build_pillar_material`, `build_pillar_operators`), rows (`build_residual_rows`), BCs (`set_weak_form_and_bcs`, `apply_initial_bcs`), solve (`solve_problem`, `run`, `main`), SI checkpoints (`HANDOVER`, `write_handover`, `read_handover`) |
| `pillars_scaling.py` | SI inputs → dimensionless coefficients (`Coefficients`, pillar moduli included) |
| `pillars_outputs.py` | SI fields (XDMF) and QOIs (`.dat`) (`add_outputs`) |
| `pillars_cut_to_core.py` | serial: core submesh, tags of the cut faces, transfer of the checkpoints (`tag_cut_faces`, `cut`) |
| `pillars_uniaxial_release.py` | stage B: core patch from the stage A state, cut faces drained (`STAGE_B`, `UserInputs`, `main`) |
| `pillars_post_processing.py` | orientation, $\Phi_c$ and $p$ in a central ROI or the whole gel (`ResultsSeries`, `order_measures`, `roi_cells`, `scalar_history`, `plot_*`) |
| `batch_hill_microtissue_pillars.sh` | the four steps in Docker (asimov) |

| Library object | Use |
| --- | --- |
| `fenicsoft.materials.domain_fields` | $\chi_{gel}$ (DG0) and $\chi^{int}_{pil}$ (CG1: initial $\Phi_c = 0$ strictly inside the pillars) |
| `fenicsoft.materials.permeability`, `fenicsoft.materials.volumetric.CompactionVolumetricPenalty`, `fenicsoft.materials.cell.active.hill` | gel laws |
| `fenicsoft.materials.cell.active.activation` (`ActivatedStep`, `configs_from_steps`), `fenicsoft.integration.add_steps` | steps with their $\alpha(t)$, `min_simu_seconds` set on the `dolfin_mech` steps |
| `fenicsoft.operators.ChangeRate` | frozen $\Phi_c$, $\varepsilon_a$ in the pillars |
| `fenicsoft.mesh` (`extract_submesh_by_tags`, `project_facet_tags`, `build_dg0_gather_map`, `transfer_*`) | cut |
| `fenicsoft.io` (`write_function_checkpoint`, `read_function_checkpoint`, `write_submesh_to_xdmf`) | hand-over |
| `fenicsoft.mesh_geometries.microtissue_pillars` | geometry, mesh and tags |

## Run

```bash
cd demos/applications/hill_microtissue_pillars
mpirun -np 8 python3 pillars_biaxial.py            # stage A
python3 pillars_cut_to_core.py                     # serial
mpirun -np 8 python3 pillars_uniaxial_release.py   # stage B
python3 pillars_post_processing.py --stage a       # [--stage b] [--whole-domain] [--roi-side-um 130]
```

or the whole pipeline in Docker (logs in `logs/pipeline_pillars/`):

```bash
nohup ./batch_hill_microtissue_pillars.sh > pipeline_pillars.log 2>&1 &
```

The batch runs the image `fenicsoft:latest` (`docker/fenicsoft/Dockerfile`, fenicsoft and `dolfin_mech` installed)
with only this folder mounted, on `/app/demos/applications/hill_microtissue_pillars`: the modules import each other as
`demos.applications.hill_microtissue_pillars.*` (`demos`, `demos.applications` are namespace packages), so this
folder can be run in place or from a copy anywhere, and outputs and logs are written here. `FENICSOFT_DIR=<clone>`
(optional) mounts the `src/` of that clone first on `PYTHONPATH`, to run a branch without rebuilding the image. The
JIT cache is the named volume `fenicsoft-dijitso-cache-<user>`, shared by the four containers. The `fenicsoft` and
`dolfin_mech` versions actually imported are written to `logs/pipeline_pillars/image.txt` at each run.

## Outputs (SI)

`outputs_pillars_biaxial/` (stage A) and `outputs_pillars_uniaxial_release/` (stage B; its `mesh/` folder holds the
cut):

- `results/` (`pillars_outputs.py`): `displacement_si`, `pressure_si`, and with `cell_transport` the CG subsols
  `cell_fraction`, `substrate_smoothed` (point data); `jacobian`, `fluid_fraction` (0 in the pillars), `permeability_ratio` (gel law),
  `theta`, `phi`, `eps_a`, orientation angles, `lambda_*`, `tension_*`, `fibre*`, `cell_cauchy`,
  `total_cauchy` (gel or pillar law), `gel_indicator` (cell data); QOIs on the core patch (centre, top-face centre,
  front face) and averages over the gel. Hill fields are meaningful in the gel only.
- `results/<field>.xdmf`: SI checkpoints $\mathbf u, p, \Phi_c, \theta, \varphi, \varepsilon_a$ (stage A → cut →
  stage B).
- `post_processing_roi/`, `post_processing_gel/`: orientation histograms, equal-area projection and time history
  restricted to the region, and `phi_pressure_time.png` (mean, min–max of $\Phi_c$ and $p$).
