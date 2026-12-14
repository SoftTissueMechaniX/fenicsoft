# Package structure

A simulation is composed: `dolfin_mech` provides the problem container (`Problem`), the kinematics (`Kinematics`), the
nonlinear solver and the time integrator; `fenicsoft` provides the physics blocks plugged into it. The weak form is the
sum of independent operators, each one fed by a constitutive law. The docstrings give, for each object, its objective
and its equation.

| Sub-package | Role | Main content |
| --- | --- | --- |
| `mesh_geometries` | Tagged Gmsh meshes (domains, boundaries, refinement zones) | `Box`, `Rectangle`, `Cylinder`, `CubeMinusCylinder`, `Cornea`, `MicrotissuePillars` geometries and generators |
| `materials` | Constitutive laws $\Psi \to \mathbf S, \mathbf P, \boldsymbol\sigma$ and their parameters | `iso` (Neo-Hooke, Kirchhoff, exponential); `volumetric` (penalties; `CompactionVolumetricPenalty`: barrier at $J_{\min} = \Phi_{s,0} + \Phi_c$); `permeability` ($k(\phi_\ell)/\eta$: `constant`, `kozeny_carman`, `holmes_mow`, `compaction_power`; $\mathbf K_L = (k/\eta) J\mathbf C^{-1}$); `saturated_mixture` ($J_{\min}$, $\Phi_\ell$, $\phi_\ell$, $\phi_s$); `cell.active` (activation $\alpha(t)$, `ActivatedStep`, `iso` cell prestress, `hill` chain SEE–(CE ∥ PEE): $\mathbf S_h = \Phi_c T_e/I_4\,\mathbf f_0\otimes\mathbf f_0$, `check_uniqueness`); `orientation` (fibre direction $\mathbf f_0$, reorientation angle, `display`); `cell_fraction`; `domain_fields` (indicators of a sub-domain); incompressible Neo-Hooke; parameter conversions |
| `operators` | One term of the weak form each | `hyper_elasticity` (PK1, PK2, energy); `fluid_stress` (PK1, PK2, optional $\Phi_c$: bi- or triphasic); `DarcyGradient`; `ChangeRate`; `InterfaceResistance`; `cell` (diffusion, haptotaxis, clipped proliferation, `OrientationChange`, `ContractileEvolution` $R_a$ of the Hill chain); incompressibility constraint; `ResidualRows` (quadrature degree $q_r$ and scale factor $s_r$ per residual row) |
| `constraints` | Kinematic constraints built from expressions on faces | `ExpressionFaceConstraint`, `add_expression_constraint` (e.g. rigid rotation of a face) |
| `integration` | Load steps and time integration on top of `dolfin_mech` | `Step` (duration, time increments, plateau floor, XDMF `write_period`), `add_step` / `add_steps`, `DecimatedTimeIntegrator` (throttled XDMF output, plateau exit, logs on rank 0) |
| `io` | Files: workspace, meshes, checkpoints, CSV, logs, results back in SI | `configure_environment`, `convert_msh_to_xdmf`, `load_mesh_data`, `write_submesh_to_xdmf`, `write_function_checkpoint` / `read_function_checkpoint`, `redimensionalize_results` ($\mathbf X \leftarrow L_0\hat{\mathbf X}$, $t \leftarrow t_0\hat t$), `read_time_stamps`, `read_qois`, CSV helpers, `configure_logging` |
| `mesh` | Operations on `dolfin` meshes in memory (serial) | `extract_submesh_by_tags`, `project_facet_tags`, P1/DG0 field gather, interpolation onto a submesh, `closest_vertex` |
| `scaling` | Characteristic scales of a dimensionless solve | `CharacteristicScales` ($L_0, \mu_0, \rho_0$, $t_0 = L_0^2\eta/(k\kappa)$; $\hat x = x/X_0$ on floats and UFL), `nondimensionalize_step` ($\hat t = t/t_0$) |
| `debug` | Mesh verification | `check_mesh_quality`, `tagging_sanity_check`, `get_mesh_object_size_stats` |
| `optimisation` | Parameter identification: serial NLopt driver, one simulation per evaluation | `Worker` (user model, `simulate(p) -> {name: array}`), `SerialRunner` / `MpiRunner` (in-process or `mpirun` subprocess, time-out, readable run folder), `BoundedParameter` (unit-box scaling), `curve_rmse` / `combined_rmse`, `EvaluationLog`, `Identification` (cost, failure penalty), `run_nlopt`, `report`; `python -m fenicsoft.optimisation <run_dir>`: MPI entry point |
| `ufl_functions` | Newton-safe UFL guards shared by laws and operators | `piecewise`, `floored` $\max(x, x_f)$, `capped` $\min(x, x_c)$, `macaulay` $\langle x\rangle_+$, `macaulay_negative` $\langle x\rangle_-$ |
