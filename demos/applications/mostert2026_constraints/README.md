# Mostert et al. 2026 comparison: free, pillar-held and well-held microtissues (supplementary material)

Codes of the article's simulations and figures. One active poro-elastic gel model (fenicsoft Hill chain, Neo-Hooke +
compaction gel, cell transport and remodelling) under three constraints, with the same cell law; only the maximal
isometric tension $f_{max}$ changes across the sweep (40–160 kPa). The pillar case is calibrated on the static
deflections of non-beating cFB microtissues (Mostert et al. 2026, *Commun. Biol.* 9:1029,
doi:10.1038/s42003-026-10121-2, Fig. S5A); the two discs bracket it.

| Constraint | Folder | Duration | Schematic |
| --- | --- | --- | --- |
| free-floating disc (zero stress, maximal contraction) | `cylinder/` (`held = False`) | 96 h | `figures/tikz/bcs_free_disc.tex` |
| twelve pillars (stage A), then four after the cut (stage B) | `pillars/` | 48 h + 48 h | `figures/tikz/bcs_pillars.tex` |
| disc in a rigid impermeable well (no radial contraction, maximal stress) | `cylinder/` (`held = True`) | 96 h | `figures/tikz/bcs_held_disc.tex` |

![Boundary conditions of the three constraints: free-floating disc with a 3-2-1 support, disc in a rigid impermeable well, microtissue on twelve pillars cut to its core patch; top views and xz sections](/_static/resources/mostert2026_constraints_bcs_all.svg)

`figures/tikz/bcs_all.tex` gathers the three schematics; `figures/make_all.sh` compiles them to PDF (`pdflatex`) and
exports the SVG copies shown in the documentation (`docs/src/_static/resources/mostert2026_constraints_*.svg`).

## Problem

Unknowns (dimensionless solve, SI inputs and outputs): displacement $\mathbf u$ (CG2), pore pressure $p$ (CG1),
CE strain $\varepsilon_a = \ln\lambda_a$ (DG0), cell fraction $\Phi_c$ and smoothed substrate $\tilde\phi_s$ (CG1),
cell orientation angles $\theta, \varphi$ (DG0), $\mathbf f_0 = \mathbf f_0(\theta, \varphi)$.

Weak form (all $\mathrm dV$ on the reference gel; full form, pillar terms and options in the module docstrings of
`pillars/pillars_biaxial.py` and `cylinder/hill_cylinder.py`):

$$
\begin{aligned}
R_u &= \int (\mathbf P_S + \mathbf P_h - J p\,\mathbf F^{-T}) : \nabla\delta\mathbf u, &
\mathbf P_h &= \mathbf F\,\frac{\Phi_c T_e}{I_4}\,\mathbf f_0\otimes\mathbf f_0, \\
R_p &= \int \frac{J - J^n}{\Delta t}\delta p + \mathbf K_L\nabla p\cdot\nabla\delta p - \mathbf Q_c\cdot\nabla\delta p, &
\mathbf K_L &= \frac{k(\phi_\ell)}{\eta} J\mathbf C^{-1}, \\
R_a &= \int \big[\alpha f_{max} f_{FL}(\lambda_a) h(D_a) + T_p(\lambda_a) - T_e(\lambda_e)\big]\delta\varepsilon, &
\lambda_e &= \sqrt{I_4}/\lambda_a,
\end{aligned}
$$

plus the cell continuity $R_c$ (diffusion, haptotaxis, logistic proliferation), the remodelling rows
$R_\theta, R_\varphi$ and the substrate row $R_s$. Cell law of the article (`sweep_case.py`, `UserInputs` defaults):

* CE: Gaussian force–length $f_{FL} = e^{-((\lambda_a - \lambda_{opt})/W)^2}$, $\lambda_{opt} = 1$, $W = 0.15$
  (maximum at zero strain, as Mostert et al.), Hill force–velocity $h$;
* SEE (Mooney): $T_e = \tfrac{k_e}{4}(\lambda_e^2 - \lambda_e^{-2})$, $k_e = 1$ MPa (close to the rigid link of
  Mostert et al.: $\lambda_e = 1.08$ at $T_e = 80$ kPa);
* PEE, tension only (`pee_variant = "tension_only"`): $T_p = \tfrac{k_p}{2}\lambda_a^2\langle\lambda_a^2 - 1\rangle_+$,
  $k_p = 1$ MPa. Zero in contraction, it stiffens the CE past the descending limb of $f_{FL}$ (no strain localisation
  on the cut faces after the release);
* activation $\alpha$ ramped 0 → 1 over 10 s, then held; reference level $f_{max} = 80$ kPa.

## Boundary conditions

* **Pillars**, stage A (`pillars/pillars_biaxial.py`): $\mathbf u = \mathbf 0$ on the twelve pillar bases; $p = 0$
  on the free gel faces; pillars stiff (Neo-Hooke), permeability $r_k k_0$, cell free. Stage B
  (`pillars/pillars_uniaxial_release.py`): core patch and its four pillars from the stage A state
  (`pillars/pillars_cut_to_core.py`); cut faces drained, their stage A reaction released over 5 s,
  $R_u(\mathbf s) - \bar\beta(t)\,R_u(\mathbf s_A) = 0$, $\bar\beta = 1 - t/t_{rel}$, then traction-free.
* **Free disc** (`held = False`): drained ($p = 0$) and traction-free on its whole boundary; rigid modes removed by an
  isostatic 3-2-1 support at three bottom vertices (zero reactions at equilibrium).
* **Held disc** (`held = True`): $\mathbf u = \mathbf 0$ and impermeable (no $p$ condition) on the lateral wall and
  the bottom; top drained ($p = 0$) and traction-free.

No cell flux anywhere. Disc: $R = 875/\sqrt\pi \approx 494$ µm, $H = 50$ µm (volume and thickness of the pillar gel).

## Outputs

Per case folder `$SWEEP_DIR/<geometry>/fmax_<NNN>kPa/` (`geometry` = `pillars`, `cylinder_free`, `cylinder_held`):

* `outputs_pillars_biaxial/`, `outputs_pillars_uniaxial_release/`, `outputs_hill_cylinder_free/` or
  `outputs_hill_cylinder_held/`: `results/<stem>.xdmf|h5` (SI fields: $\mathbf u$, $p$, $J$, $\Phi_c$, $\phi_\ell$,
  stretches $\lambda_a, \lambda_e$, tensions, fibre directions, Cauchy stresses), `results/<stem>.dat` (QOIs:
  pillar lid deflections `pillar_*_ux|uy`, `deflection_corner|center`; `mean_jacobian` $= V/V_0$, `wall_disp_y`
  $= -\Delta R$, `top_center_disp_z`; well reactions `wall_force_r` (N), `wall_traction_r` (Pa), `bottom_force_z` (N);
  orientation order), `.sta`/`.out` (time steps, Newton), `images/` (post-processing, `cell_law.png`);
* `case.json` (parameters), `code/` (snapshot of this folder used for the run), `STATUS`, `logs/sweep/`.

`collect_sweep.py` writes `sweep_summary.csv|png` (responses at 48/96 h, $f_{max}$ interpolated on each target);
`figures/make_all.sh` writes the article figures `figures/out/*.pdf|png` and `out/table_mesh.tex`.

## Files

| File | Content |
| --- | --- |
| `sweep_case.py` | `case.json` reading, cell-law inputs, MUMPS options (shared) |
| `cell_law_plot.py` | cell law of a case (`images/cell_law.png`, serial, numpy/matplotlib) |
| `launch_sweep.sh` | the 21 cases in Docker: case folders, code snapshot, queues, resume (`logs/sweep/<step>.done`) |
| `collect_sweep.py` | summary table and figure, calibration estimate |
| `pillars/pillars_biaxial.py` | stage A: model, mesh, BCs, solve, SI hand-over (shared by the cut and stage B) |
| `pillars/pillars_scaling.py`, `pillars/pillars_outputs.py` | dimensionless coefficients; SI fields and QOIs (lid deflections) |
| `pillars/pillars_cut_to_core.py` | serial cut to the core patch, transfer of the state |
| `pillars/pillars_uniaxial_release.py` | stage B with the progressive release (`ResidualRelease`) |
| `pillars/pillars_post_processing.py` | orientation, $\Phi_c$, $p$, lid deflections vs Mostert et al. |
| `pillars/sweep_pillars.py` | one pillar case: `stage_a`, `cut`, `stage_b` |
| `cylinder/hill_cylinder.py` | disc, free or `held` (outputs `outputs_hill_cylinder_free|held`) |
| `cylinder/hill_cylinder_scaling.py`, `cylinder/hill_cylinder_outputs.py` | dimensionless coefficients; SI fields, QOIs, well reactions |
| `cylinder/cylinder_post_processing.py` | orientation figures of a disc case |
| `cylinder/sweep_cylinder.py` | one disc case (`held` from `case.json`) |
| `figures/common.py`, `figures/fig_*.py`, `figures/table_mesh.py` | article figures (one script per figure, cached HDF5 extracts) |
| `figures/tikz/*.tex` | boundary-condition schematics |
| `figures/make_all.sh`, `figures/make_post_proc_env.sh` | all figures and schematics; the same in a virtual environment |
| `figures/resources/*.xlsx` | source data of Mostert et al. 2026 (Supplementary Data 4) |

Article figures: `fig_cell_law` (cell law vs Mostert et al.), `fig_fmax_sweep` (deflections vs Fig. S5A, $V/V_0$,
wall traction), `fig_three_cases` (histories at 80 kPa), `fig_orientation_sphere`, `fig_fibre_maps`,
`fig_ai_mostert` and `fig_anisotropy_sweep` (anisotropy index vs Mostert et al.), `fig_pressure_profiles`,
`fig_free_equilibrium`, `fig_pillar_fields`, `fig_disc_profiles`, `fig_appendix_fields`, `table_mesh`.

## Run

The folder is a self-contained package, `mostert2026_constraints`: its modules import each other as
`mostert2026_constraints.<pillars|cylinder>.*` and put the folder holding it on `sys.path`. It runs in place in
fenicsoft or from a copy anywhere (e.g. a repository of the article), with any image providing fenicsoft and
`dolfin_mech` (`IMAGE_NAME`).

Sweep (Docker image `fenicsoft:latest` by default, `docker/fenicsoft/Dockerfile`; each case mounts its `code/` snapshot
at `/app/mostert2026_constraints`, read only, and runs in its case folder):

```bash
cd mostert2026_constraints                   # demos/applications/mostert2026_constraints in fenicsoft
nohup ./launch_sweep.sh all > sweep.log 2>&1 < /dev/null &   # or: pillars | cylinders | cylinder_free | cylinder_held
SWEEP_DIR=outputs_sweep python3 collect_sweep.py
```

Options (environment, see the header of `launch_sweep.sh`): `SWEEP_DIR`, `FMAX_KPA_LIST`, `K_E`, `K_P`,
`PEE_VARIANT`, `K_2P`, `LMBDA_OPT`, `WIDTH_FL`, `RELEASE_DURATION`, `MAX_JOBS_PILLARS`, `MAX_JOBS_CYLINDER`,
`N_RANKS_PILLARS` (30), `N_RANKS_CYLINDER` (16), `FENICSOFT_DIR`, `FORCE=1`. Cost: pillars ≈ 8–14 h per case on
30 cores, disc ≈ 5 h on 16 cores.

One case by hand (from the case folder holding `case.json`, `<demo>` = this folder, wherever it is):

```bash
mpirun -np 30 python3 <demo>/pillars/sweep_pillars.py stage_a
python3 <demo>/pillars/sweep_pillars.py cut
mpirun -np 30 python3 <demo>/pillars/sweep_pillars.py stage_b
mpirun -np 16 python3 <demo>/cylinder/sweep_cylinder.py
```

Without `case.json`, `python3 pillars/pillars_biaxial.py` (then the cut and stage B) and
`python3 cylinder/hill_cylinder.py` run the reference case (80 kPa) in the current folder.

Post-processing and figures, in a dedicated virtual environment (no FEniCS): `figures/make_post_proc_env.sh`
creates `figures/.venv` if missing, activates it, installs numpy, matplotlib, h5py, scipy, openpyxl and pyvista, runs
`collect_sweep.py` and `figures/make_all.sh`, then deactivates it (`pdflatex` for the schematics; `xvfb-run` for the
off-screen PyVista views on a machine without display):

```bash
SWEEP_DIR=/path/to/sweep ./figures/make_post_proc_env.sh      # REFRESH=1: rebuild the cached HDF5 extracts
```

Figures are written to `figures/out/` and schematics to `figures/tikz/*.pdf` (not copied into the article).
`figures/resources/42003_2026_10121_MOESM4_ESM.xlsx`: Supplementary Data 4 of Mostert et al. 2026 (orientation
histograms of the cells and collagen, read by `fig_ai_mostert.py` and `fig_anisotropy_sweep.py`; `MOSTERT_XLSX`
overrides the path).

| Launcher | Steps |
| --- | --- |
| `launch_sweep.sh` | per case: solves (stage A, cut, stage B; or disc) then case post-processing (`pillars_post_processing.py` stages a/b, ROI and whole gel; `cylinder_post_processing.py`; `cell_law_plot.py`) |
| `figures/make_post_proc_env.sh` | virtual environment + `collect_sweep.py` + `figures/make_all.sh` |
| `figures/make_all.sh` | the 13 figure scripts and the 4 TikZ schematics |
