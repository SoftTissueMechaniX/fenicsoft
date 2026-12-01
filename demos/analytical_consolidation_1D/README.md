# Terzaghi consolidation

Terzaghi's 1D consolidation solved in SI (`single_step/`, `initialising_step/`) and in dimensionless variables,
by two methods (`nondim_parameters/`, `nondim_operator/`). Case of the nondimensionalised demos: rectangle
$100 \times 10\ \mu\text{m}$, St Venant–Kirchhoff skeleton $E = 5$ kPa, $\nu = 0.4$, $k = 1.8\cdot10^{-13}$ m²/(Pa·s),
load $p_0 = 1$ Pa. In their `main.py`, every line that differs from the SI demo is tagged `# NONDIM`. Darcy uses the pulled-back conductivity $\mathbf K_L = k\,J\mathbf C^{-1}$
(`fenicsoft.materials.permeability.constant`).

![Plane-strain gel rectangle loaded by p0 at x = 0 (drained), u_x = 0 at x = L, rollers on y = 0 and y = W](/_static/resources/terzaghi_plane_strain.svg)

| Folder | Method | Steps |
| --- | --- | --- |
| `single_step/` | SI | one step |
| `initialising_step/` | SI | initialising step + consolidation |
| `nondim_parameters/` | coefficients divided by their scales, weak form unchanged, time $\hat t = t/t_0$ | one step |
| `nondim_operator/` | coefficients and time in SI, each term multiplied by a `scale_factor` | initialising step ($10^{-6}$ s, drained face $p_0 \to 0$) + consolidation |
| `terzaghi_identification/` | `nondim_parameters` model inside an NLopt identification of $(E, k)$ | one step per measurement interval |

Shared files: `terzaghi_analytics.py` (exact solution: `TerzaghiExpression` for the SI demos, `TerzaghiCase` for the
nondimensionalised ones) and `post_process.py` (plots and errors of both).

## Run (nondimensionalised demos)

```bash
cd demos/analytical_consolidation_1D/nondim_parameters   # or nondim_operator
python3 main.py
```

Outputs in `outputs/` next to `main.py`: mesh, results (`results/*.xdmf`, `*-qois.dat`) and `images/`:

- `terzaghi.png`: pressure profiles at $T = 0.02 \dots 1$ (lines Terzaghi, markers FE), settlement, errors vs time;
- `errors.csv`: $e_p(t)$ (RMS pressure error on 21 probes, relative to $p_0$) and $e_u(t)$ (settlement error,
  relative to $u_\infty = p_0 L/M$).

`main()` returns the errors; the console prints their maximum over $T \ge 0.05$.

## The recipe, in short

Scales: $L_0 = L$, $\mu_0 = M$ (oedometric modulus), $t_0 = L^2/c_v$ with $c_v = kM$, so that $\hat t$ is
Terzaghi's time factor $T$.

| Step | `nondim_parameters` | `nondim_operator` |
| --- | --- | --- |
| mesh | $\hat{\mathbf X} = \mathbf X/L_0$ | same |
| unknowns | $\hat{\mathbf u} = \mathbf u/L_0$ (automatic), $\hat p = p/\mu_0$ | same |
| coefficients | $\hat E = E/\mu_0$, $\hat k = k\mu_0 t_0/L_0^2$, $\hat p_0 = p_0/\mu_0$ | SI |
| time | $\hat t = t/t_0$ | SI |
| weak form | unchanged, every `scale_factor` = 1 | `scale_factor` per term: skeleton $1/\mu_0$, fluid stress 1, load $1/\mu_0$, $\dot J$ $t_0$, Darcy $\mu_0 t_0/L_0^2$ |
| outputs | QOIs × scales, XDMF geometry and time back to SI | QOIs × scales, XDMF geometry back to SI |

Both give the same dimensionless system, hence the same solution. Use the parameters when you own the whole
model; use the operators when coefficients or time must stay in SI (shared laws, loads or activations given
in seconds). The `scale_factor` of a term follows from three numbers per row (`fenicsoft.operators.ResidualRows`): see
the docstring of `nondim_operator/main.py`.

## Expected errors

Defaults, $T \ge 0.05$, both demos: pressure $3.9\cdot10^{-3}\,p_0$, settlement $3.0\cdot10^{-3}\,u_\infty$.

## To adapt to your own model

1. Choose $L_0$, $\mu_0$, $t_0$ (`CharacteristicScales`): a length of the geometry, the stiffness that
   carries the load, the time of the slowest process you want to resolve.
2. Divide the mesh coordinates by $L_0$ right after loading the mesh; give probe points in mesh coordinates.
3. Give each unknown its scale ($\hat p = p/\mu_0$, initial values and Dirichlet values included).
4. Either convert every coefficient (`CharacteristicScales.nondimensionalize_*`) or give every operator its
   `scale_factor` (`ResidualRows`).
5. Redimensionalise what you export (`redimensionalize_*` in the QOI expressions, `fenicsoft.io.xdmf_units` for the XDMF).
6. Check against an SI run, or against an exact solution as here.

## Identification of $(E, k)$ (`terzaghi_identification/`)

Same model as `nondim_parameters/` (its functions are imported), inside the NLopt pipeline of
`fenicsoft.optimisation` (as `demos/cylinder_bending_identification/`). Data: Terzaghi's settlement $u(t)$ and
pressure at the impermeable face $p_b(t)$ at $E^\star = 5$ kPa, $k^\star = 1.8\cdot10^{-13}$ m²/(Pa·s).

```bash
cd demos/analytical_consolidation_1D/terzaghi_identification
python3 main.py                  # LN_BOBYQA, ~30 evaluations of a few s each
python3 main.py --serial         # same, solves in this process (SerialRunner)
python3 main.py --linear-scale   # same, k mapped linearly: less accurate (xtol of 1e-14 on k)
pytest test                      # helpers (no solve)
```

Everything the user writes or reads is SI. Two internal scalings bring $E \sim 10^4$ and $k \sim 10^{-13}$ to
$\mathcal O(1)$:

| Where | What | How |
| --- | --- | --- |
| optimiser | $\hat p \in [0, 1]$ | `BoundedParameter(name, initial, lower, upper)`; `log_scale=True` for bounds spanning decades ($k$) |
| solver | $\hat E = E/M$, $\hat k = 1$, $\hat t = t/t_0$ | scales of each evaluated $(E, k)$: $\mu_0 = M$, $t_0 = L^2/(kM)$ (`terzaghi_worker.py`) |

The worker (`TerzaghiWorker`) returns its measurements in SI (time $t = t_0\hat t$; `outputs.json` of each run
folder), so the driver and the misfit never see the dimensionless variables.

