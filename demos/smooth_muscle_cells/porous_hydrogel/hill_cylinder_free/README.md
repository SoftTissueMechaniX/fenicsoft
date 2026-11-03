# Free-floating cylinder

Active poro-elastic gel cylinder ($R = 3$ mm, $H = 1.5$ mm) seeded with contractile cells (Hill chain) of random
isotropic orientation, floating in the medium: no clamp, drained ($p = 0$) and traction-free on its whole boundary.
Under the activation $\alpha(t)$ (ramp 0 → 1, then hold) the cells contract, the gel shrinks in every direction and
expels liquid; the cells may also migrate, proliferate and reorient. Same model as the Hill box demo
(`../hill_box/`), on a cylinder and without clamp; the demo is self-contained (it imports no other demo).

![Cylinder drained and traction-free on its whole boundary, held at three bottom points](/_static/resources/hill_cylinder_free_bcs.svg)

Unknowns $\mathbf u, p, \varepsilon_a$, and optionally $\Phi_c, \tilde\phi_s$ (`cell_transport`) and $\theta, \varphi$
(`remodelling`); residuals and options: module docstring of `hill_cylinder_free.py`.

Rigid-body modes are removed by an isostatic (3-2-1) support at the mesh vertices nearest to three bottom points:

| Point | Location | Blocked |
| --- | --- | --- |
| $A$ | $(0, 0, 0)$ | $u_x, u_y, u_z$ |
| $B$ | $(R, 0, 0)$ | $u_y, u_z$ |
| $C$ | $(0, R, 0)$ | $u_z$ |

Six components for six rigid modes, none redundant: with no load the internal stress is self-equilibrated, the
reactions vanish and the solution is the free one (displacements relative to $A$).

| Item | Where |
| --- | --- |
| Hill law ($R_u$), activation $\alpha(t)$ | `fenicsoft.materials.cell.active.hill`, `fenicsoft.materials.cell.active.activation` |
| Load steps with their $\alpha(t)$, registration (`min_simu_seconds` included) | `fenicsoft.materials.cell.active.activation.ActivatedStep`, `configs_from_steps`; `fenicsoft.integration.add_steps` |
| CE evolution ($R_a$) | `fenicsoft.operators.cell.ContractileEvolution` |
| Clipped proliferation | `fenicsoft.operators.cell.SaturatedProliferation` |
| Scales ($L_0, \mu_0, t_0$), conversions | `fenicsoft.scaling.CharacteristicScales` |
| $k(\phi_\ell)$, $\mathbf K_L = (k/\eta) J \mathbf C^{-1}$ | `fenicsoft.materials.permeability` |
| Compaction volumetric energy | `fenicsoft.materials.volumetric.CompactionVolumetricPenalty` |
| Orientation diagnostics | `fenicsoft.materials.orientation.display`, `generic.fiber_reorientation_angle` (angle to an axis) |
| Supports | `dolfin_mech.core.PinpointSubDomain` (pointwise BCs) |

| Demo file | Content |
| --- | --- |
| `hill_cylinder_free.py` | configuration (`UserInputs`), mesh (`build_mesh`), unknowns (`initialise_problem`), laws (`build_permeability`, `build_materials`), residuals and rows (`build_step_operators`, `build_residual_rows`), 3-2-1 support (`nearest_vertex`, `add_isostatic_supports`), BCs (`set_weak_form_and_bcs`, `apply_initial_bcs`), solve (`solve_problem`, `main`) |
| `hill_cylinder_scaling.py` | SI inputs → dimensionless coefficients (`Coefficients`) |
| `hill_cylinder_outputs.py` | SI fields (XDMF) and QOIs (`.dat`) (`add_outputs`) |
| `cylinder_post_processing.py` | orientation figures from the results (`ResultsSeries`, `order_tensor`, `order_measures`, `lambert_upper_hemisphere`, `plot_histograms`, `plot_sphere`, `plot_time`) |

The solve is dimensionless (by the parameters): $\hat{\mathbf X} = \mathbf X/L_0$ with the height
$L_0 = H$, $\hat p = p/\mu_0$, $\hat t = t/t_0$, $t_0 = H^2\eta/(k\,\kappa_{gel}) \approx 880$ s with the default
parameters. Inputs and outputs are SI; the XDMF geometry and time stamps are put back in m and s after the run
(`fenicsoft.io.xdmf_units`). Method explained on Terzaghi in `demos/analytical_consolidation_1D/`.

## Run

```bash
cd demos/smooth_muscle_cells/porous_hydrogel/hill_cylinder_free
python3 hill_cylinder_free.py             # or: mpirun -np 4 python3 hill_cylinder_free.py
python3 cylinder_post_processing.py       # [--results <xdmf>] [--output-dir <dir>] [--bins 36] [--sphere-bins 30]
```

## Outputs (`outputs_hill_cylinder_free/`, SI)

`results/` (`hill_cylinder_outputs.py`):

- point data: `displacement_si`, `pressure_si`; with `cell_transport`, the CG subsols `cell_fraction` and
  `substrate_smoothed`;
- cell data: `jacobian`, `fluid_fraction`, `permeability_ratio`, `theta`, `phi` (DG0 subsols with `remodelling`,
  else FOIs), `cell_fraction` (FOI without `cell_transport`), `eps_a` (subsol), orientation
  angles (`theta_deg`, `phi_deg`, `theta_wrapped_deg`, `tilt_xy_deg`, `angle_x_deg` and `_current` variants),
  `lambda_*`, `tension_*`, `fibre`, `fibre_initial`, `fibre_current`, `cell_cauchy`, `total_cauchy`;
- QOIs: `time_si`, `cellular_activation`, `top_center_disp_z` at $(0, 0, H)$ (height change), `wall_disp_y` on
  the wall at mid-height, $(0, -R, H/2)$ inset by $h_{max}^2/(4R)$ (the polyhedral mesh lies inside the circle):
  $-\Delta R$ there, `center_pressure`, averages `mean_*` (`mean_jacobian` $= V/V_0$), `order_x`, `order_z`
  ($z$: axis of the cylinder), `mean_tilt_xy_deg`.

`post_processing/` (`cylinder_post_processing.py`, numpy, h5py, matplotlib): `orientation_histograms.png`,
`orientation_sphere.png` (seen from $+z$, along the axis), `orientation_time.png`.
