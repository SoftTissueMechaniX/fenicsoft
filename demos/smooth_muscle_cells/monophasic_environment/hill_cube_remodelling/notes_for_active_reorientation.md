# Notes on active fiber reorientation
>Not yet assessed. Here is a quick suggestion from Gemini. Should be considered in next work item. @Parsa internship? Should be introduced in another folder like here hill_cube_remodelling/.

With your current implementation, true biological remodeling (where fibers actively seek a new preferential direction) is not feasible.
Right now, you will see the fibers reorient if you look at the current_fibers output in ParaView, but this is purely passive kinematic reorientation. Because your FOI calculates $f_{current} = \mathbf{F} \mathbf{f}_0$, the fibers are simply being carried and rotated by the macroscopic deformation of the hydrogel. If you stretch the cube, the random fibers will passively align toward the stretch axis, just like strings embedded in a stretched rubber band.
For true active remodeling—where the reference orientation $\mathbf{f}_0$ itself evolves over time based on mechanical cues—we need to fundamentally change how $\mathbf{f}_0$ is handled.
Here is why it doesn't work currently, and what we need to change:
1. $\mathbf{f}_0$ is Currently Static
Right now, your factory methods generate $\mathbf{f}_0$ as a fixed UFL expression (or a static dolfin.Function in the random case) at time $t=0$. It acts as a constant parameter in the reference configuration for the duration of the simulation.
2. The Required Architecture for Remodeling
To make the fibers actively reorient, $\mathbf{f}_0$ must become a history/state variable. We would need to implement the following architecture:
* State Variable Initialization: $\mathbf{f}_0$ must be defined as a dolfin.Function on a Discontinuous Galerkin (DG0) or Quadrature function space so its value can change independently at every point in the mesh.
* The Target Direction: We need to calculate a "target" vector $\mathbf{v}_{target}$ that the fibers want to align with. This is usually the direction of maximal principal strain, maximal principal stress, or an activation gradient.
* The Evolution Law (ODE): We need a kinetic equation defining how fast the fibers align. A common approach is a simple relaxation ODE:$$ \dot{\mathbf{f}}_0 = \frac{1}{\tau} (\mathbf{v}_{target} - \mathbf{f}_0) $$(where $\tau$ is the characteristic remodeling time).
* The Update Step: At the end of every simulation step (or Newton iteration), we would need a custom Python function to locally integrate this ODE and update the underlying degrees of freedom of the $\mathbf{f}_0$ function.
To guide how we write the code for this, what mechanical cue do you want to drive the reorientation: should the fibers align with the principal stretch direction, the principal stress direction, or something else?


Aligning fibers with the principal stretch direction is a fantastic, biologically relevant choice! This mimics how load-bearing tissues (like tendons, ligaments, and certain muscle fibers) adapt their internal architecture to resist the dominant directions of deformation.
To make this work in your model, we have to fundamentally shift how $\mathbf{f}_0$ is treated. Right now, your $\mathbf{f}_0$ is a static mathematical expression generated at time $t=0$. To achieve remodeling, $\mathbf{f}_0$must become a state variable (a spatially varying field that is numerically updated and overwritten at every time step).
Here is the mathematical and programmatic strategy to achieve this in FEniCS 2019.
1. The Mathematical Strategy
We want the fibers to align with the maximum principal stretch.
1. Measure Deformation: We use the Right Cauchy-Green deformation tensor, $\mathbf{C} = \mathbf{F}^T \mathbf{F}$.
2. Find the Target: The principal stretch directions are simply the eigenvectors of $\mathbf{C}$. The target vector $\mathbf{v}_{target}$ is the eigenvector associated with the largest eigenvalue.
3. The Evolution Law: We use a first-order relaxation ODE to smoothly rotate the fiber over a characteristic remodeling time $\tau$:
$$ \dot{\mathbf{f}}_0 = \frac{1}{\tau} (\mathbf{v}_{target} - \mathbf{f}_0) $$
2. The FEniCS Implementation Workaround
Symbolically calculating the eigenvectors of a 3x3 tensor purely inside UFL is a nightmare that will likely crash the FEniCS JIT compiler.
Instead, the standard FEniCS 2019 approach is to project $\mathbf{C}$ to a Discontinuous Galerkin (DG0) space, extract the underlying Numpy arrays, compute the eigenvectors instantly using numpy.linalg.eigh, update the fibers, and write the array back to the FEniCS function.
Here is the Python updater function you can add to your script:
```Python

import numpy as np
import dolfin

def remodel_fibers(
    f0_function: dolfin.Function,
    kinematics: Kinematics,
    dt: float,
    tau: float = 1.0
) -> None:
    """Updates the fiber orientation field toward the principal stretch direction.
    
    Args:
        f0_function: The DG0 VectorFunctionSpace representing the current fibers.
        kinematics: The dolfin_mech Kinematics object containing F.
        dt: The current time step size.
        tau: The characteristic remodeling time constant.
    """
    mesh = f0_function.function_space().mesh()
    
    # 1. Compute C = F^T F in UFL
    F = kinematics.F
    C = F.T * F
    
    # 2. Project C to a DG0 Tensor space to evaluate it per-element
    V_tensor = dolfin.TensorFunctionSpace(mesh, "DG", 0)
    C_proj = dolfin.project(C, V_tensor, solver_type="cg", preconditioner_type="jacobi")
    
    # 3. Extract underlying numerical arrays
    # DG0 Tensor space flattens to (N_elements * 9)
    C_array = C_proj.vector().get_local().reshape(-1, 3, 3)
    # DG0 Vector space flattens to (N_elements * 3)
    f0_array = f0_function.vector().get_local().reshape(-1, 3)
    
    new_f0_array = np.zeros_like(f0_array)
    
    # 4. Element-wise eigenvalue problem and ODE update
    for i in range(len(C_array)):
        C_tensor = C_array[i]
        f0_vec = f0_array[i]
        
        # np.linalg.eigh is highly optimized for symmetric matrices like C
        # It returns eigenvalues in ascending order, so the last column is the max stretch
        eigenvalues, eigenvectors = np.linalg.eigh(C_tensor)
        v_target = eigenvectors[:, -1]
        
        # Prevent 180-degree flipping artifacts: ensure target aligns with current fiber
        if np.dot(v_target, f0_vec) < 0:
            v_target = -v_target
            
        # First-order explicit Euler update for the ODE
        f_new = f0_vec + (dt / tau) * (v_target - f0_vec)
        
        # Normalize to maintain unit vector constraint
        new_f0_array[i] = f_new / np.linalg.norm(f_new)
        
    # 5. Write the updated values back to the FEniCS state variable
    f0_function.vector().set_local(new_f0_array.flatten())
    f0_function.vector().apply("insert")
```

3. How to wire this into your main script
To use this, you must stop relying entirely on the fiber_orientation module to hold your expression, and instead define f0explicitly as a dolfin.Function in your main() setup block:
```Python

    # 1. Create the state variable
    V_fibers = dolfin.VectorFunctionSpace(mesh, "DG", 0)
    f0_state = dolfin.Function(V_fibers, name="fiber_direction")
    
    # 2. Initialize it with random noise using your existing logic
    local_size = f0_state.vector().local_size()
    np.random.seed(42)
    random_values = np.random.uniform(-1.0, 1.0, local_size)
    f0_state.vector().set_local(random_values)
    f0_state.vector().apply("insert")
    
    # Normalize the initial state
    f0_expr = f0_state / dolfin.sqrt(dolfin.inner(f0_state, f0_state))
    f0_state.assign(dolfin.project(f0_expr, V_fibers))

    # 3. Pass f0_state directly to the parameters (the Material Law will read it dynamically)
    active_params = ActiveParams(
        phi_c=phi_c,
        f0=f0_state, # <--- Pass the Function itself
        # ... other params
    )
```
Finally, because dolfin_mech hides the time loop inside integrator.integrate(), the easiest way to trigger the remodeling is to register a custom Python callback that executes at the end of each time step, or carefully subclass their Step logic. If dolfin_mech lacks a pre-built post-step hook, you can manually run the integration loop step-by-step and call remodel_fibers(f0_state, problem.kinematics, dt=0.05, tau=1.0) right after the solver succeeds.
Visualizing the Remodeling Dynamics
To help you build intuition for how the characteristic remodeling time ($\tau$) interacts with a target stretch direction over time, I've generated an interactive simulation below. You can adjust the direction of the principal stretch and the remodeling speed to see how an initially random fiber dynamically realigns itself using the exact ODE we just implemented!



To implement the `remodel_fibers` function effectively within your project structure, it should ideally live alongside the fiber orientation tools, as it directly manipulates the fiber state. However, because it requires `dolfin_mech.kinematics.Kinematics`, placing it directly inside `orientation_factory_methods.py` might introduce a circular dependency or tight coupling if `dolfin_mech` isn't meant to be a core dependency of your materials module.

A cleaner architectural choice is to place `remodel_fibers` inside your active constitutive law module (the second file you provided), or in a dedicated "remodeling" sub-module. Since the active law already imports `Kinematics`, it's a safe place for it.

Here is how you can integrate the `remodel_fibers` function into the `rosaly_hydrogels.materials.cell.active.aniso.law` module, allowing you to import it directly alongside the constitutive law.

### Modifications to `law.py` (Active Material Law File)

Add the `remodel_fibers` function to the end of the file. You will also need to add `import numpy as np` at the top.

```python
# ... (existing imports)
import numpy as np
import dolfin
import dolfin_mech as dmech
from dolfin_mech.kinematics import Kinematics
from ufl_legacy.core.expr import Expr as UflExpr
# ... (rest of the file remains the same until the end)


def remodel_fibers(
    f0_function: dolfin.Function,
    kinematics: Kinematics,
    dt: float,
    tau: float = 1.0,
) -> None:
    """Updates the fiber orientation field toward the principal stretch direction.

    This function applies a first-order relaxation ODE to align the local
    fiber orientation field (`f0_function`) with the direction of maximum
    principal stretch (the dominant eigenvector of the right Cauchy-Green
    tensor, C). The update is computed element-wise by projecting C to a
    DG0 space and using numpy for the eigenvalue problem.

    Maths:
        The evolution law is defined as:
        .. math::
            \dot{\mathbf{f}}_0 = \frac{1}{\tau} (\mathbf{v}_{target} - \mathbf{f}_0)

        Where :math:`\mathbf{v}_{target}` is the eigenvector associated with
        the largest eigenvalue of :math:`\mathbf{C} = \mathbf{F}^T \mathbf{F}`.

    Args:
        f0_function: The DG0 VectorFunctionSpace representing the current fibers.
            This MUST be a `dolfin.Function`, not a raw UFL expression.
        kinematics: The dolfin_mech Kinematics object containing the deformation gradient F.
        dt: The time step size for explicit Euler integration.
        tau: The characteristic remodeling time constant. Defaults to 1.0.

    Raises:
        TypeError: If `f0_function` is not a `dolfin.Function`.
    """
    if not isinstance(f0_function, dolfin.Function):
        raise TypeError("f0_function must be a dolfin.Function to allow state updates.")

    mesh = f0_function.function_space().mesh()

    # 1. Compute C = F^T F in UFL
    F = kinematics.F
    C = F.T * F

    # 2. Project C to a DG0 Tensor space to evaluate it per-element
    V_tensor = dolfin.TensorFunctionSpace(mesh, "DG", 0)
    C_proj = dolfin.project(C, V_tensor, solver_type="cg", preconditioner_type="jacobi")

    # 3. Extract underlying numerical arrays
    # DG0 Tensor space flattens to (N_elements * 9)
    C_array = C_proj.vector().get_local().reshape(-1, 3, 3)
    # DG0 Vector space flattens to (N_elements * 3)
    f0_array = f0_function.vector().get_local().reshape(-1, 3)

    new_f0_array = np.zeros_like(f0_array)

    # 4. Element-wise eigenvalue problem and ODE update
    for i in range(len(C_array)):
        C_tensor = C_array[i]
        f0_vec = f0_array[i]

        # np.linalg.eigh is highly optimized for symmetric matrices like C
        # It returns eigenvalues in ascending order, so the last column is the max stretch
        _, eigenvectors = np.linalg.eigh(C_tensor)
        v_target = eigenvectors[:, -1]

        # Prevent 180-degree flipping artifacts: ensure target aligns with current fiber
        if np.dot(v_target, f0_vec) < 0:
            v_target = -v_target

        # First-order explicit Euler update for the ODE
        f_new = f0_vec + (dt / tau) * (v_target - f0_vec)

        # Normalize to maintain unit vector constraint
        new_f0_array[i] = f_new / np.linalg.norm(f_new)

    # 5. Write the updated values back to the FEniCS state variable
    f0_function.vector().set_local(new_f0_array.flatten())
    f0_function.vector().apply("insert")
```

### How to Use It in Your Playground

To test this in your `playground.py`, you will need to modify your script to explicitly define `f0` as a state variable (`dolfin.Function`) and hook the remodeling function into the time integration loop.

You can import it like this:
```python
from rosaly_hydrogels.materials.cell.active.aniso.law import remodel_fibers
```

Here is the fully adapted playground script. 

To make this work seamlessly with `dolfin_mech`'s internal time integration loop, I introduced an `--enable-remodeling` command-line flag. When this flag is passed:
1. The script takes the UFL expression generated by your factory methods and **projects it into a DG0 state variable** (`dolfin.Function`).
2. This state variable is passed to the active material law instead of the raw expression.
3. I used `dolfin_mech`'s **Quantity of Interest (QoI)** system as a clever "hack" to inject the `remodel_fibers` callback at the end of every time step without having to rewrite the time integrator. 
4. I also added a specific FOI for the `reference_fibers` so you can visually watch the reference field $\mathbf{f}_0$ rotate in ParaView independently from the macroscopic deformation.

### The Refactored Playground Script

```python
"""Playground to test the Hill-type Anisotropic Active Stress model.

This script simulates a 1x1x1 cube clamped on one side.
Muscle fibers are oriented at a specific angle. As the active tension
increases from 0 to 1, the cube will deform anisotropically (shearing/twisting).
If remodeling is enabled, the reference fibers will dynamically align with the
principal stretch direction over time.

Examples:
        .. code-block:: python

            mpirun -n 6 python3 playground_hill_type.py --orientation random
            mpirun -n 6 python3 playground_hill_type.py --orientation dispersed --enable-remodeling
"""

import argparse
import math
import time
from pathlib import Path
from typing import Any

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

# Import the new functional module and the remodeling tool
from rosaly_hydrogels.materials import fiber_orientation
from rosaly_hydrogels.materials.cell.active.aniso.law import ActivePowerConfig
from rosaly_hydrogels.materials.cell.active.aniso.law import Constitutive as ActiveMaterial
from rosaly_hydrogels.materials.cell.active.aniso.law import Parameters as ActiveParams
from rosaly_hydrogels.materials.cell.active.aniso.law import remodel_fibers
from rosaly_hydrogels.materials.iso.neo_hooke import Constitutive as NeoHookeMaterial
from rosaly_hydrogels.materials.iso.neo_hooke import Parameters as NeoHookeParams
from rosaly_hydrogels.materials.volumetric import QuadraticVolumetricPenalty, VolumetricPenaltyParameters
from rosaly_hydrogels.operators.hyper_elasticity.pk1 import HyperElasticity


def main():
    """Main script of a playground to test Hill type active branch."""
    # --- 1. Command Line Arguments for Testing ---
    parser = argparse.ArgumentParser(description="Test Anisotropic Active Stress with various fiber orientations.")
    parser.add_argument(
        "--orientation",
        type=str,
        choices=["spherical", "direction", "random", "dispersed", "vector"],
        default="spherical",
        help="Choose the fiber orientation generation method to test.",
    )
    parser.add_argument(
        "--enable-remodeling",
        action="store_true",
        help="Enable dynamic remodeling of fibers toward principal stretch.",
    )
    args = parser.parse_args()

    remodel_status = "ENABLED" if args.enable_remodeling else "DISABLED"
    print(f"Initializing simulation...")
    print(f"  -> Orientation : {args.orientation}")
    print(f"  -> Remodeling  : {remodel_status}")

    mesh = dolfin.UnitCubeMesh(20, 20, 20)

    left_boundary = dolfin.CompiledSubDomain("near(x[0], 0.0)")
    right_boundary = dolfin.CompiledSubDomain("near(x[0], 1.0)")
    boundaries_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
    left_boundary.mark(boundaries_mf, 1)
    right_boundary.mark(boundaries_mf, 2)

    problem = dolfin_mech.problems.Problem()
    problem.set_mesh(mesh, define_facet_normals=True)
    problem.set_measures(boundaries=boundaries_mf)

    problem.displacement_subsol = problem.add_vector_subsol(name="displacement", family="CG", degree=1)

    problem.set_solution_finite_element()
    problem.set_solution_function_space()
    problem.set_solution_functions()

    problem.kinematics = Kinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)
    problem.set_quadrature_degree(quadrature_degree=2)

    problem.add_step(Deltat=0.3, dt_ini=0.1, dt_min=0.01)
    problem.add_step(Deltat=12.0, dt_ini=0.05, dt_min=0.01)
    sim_step = problem.steps

    young = 10.0
    nu = 0.3
    mu = young / (2.0 * (1.0 + nu))

    passive_params = NeoHookeParams.from_shear_modulus(mu=mu)
    vol_params = VolumetricPenaltyParameters.from_young_poisson(young=young, poisson=nu)

    passive_mat = NeoHookeMaterial(problem.kinematics, passive_params, name="matrix") + QuadraticVolumetricPenalty(
        kinematics=problem.kinematics, parameters=vol_params, name="hydrogel_volumetric"
    )

    # ----------------------------------------------------------------- #
    # Active Material (Cells / Fibers) - ORIENTATION TESTING
    # ----------------------------------------------------------------- #
    # 1. Generate the base UFL expression
    if args.orientation == "spherical":
        f0_expr = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0)
    elif args.orientation == "direction":
        f0_expr = fiber_orientation.from_direction_angles(alpha=45.0, beta=45.0, gamma=90.0)
    elif args.orientation == "random":
        f0_expr = fiber_orientation.from_random_field(mesh, seed=42)
    elif args.orientation == "dispersed":
        base_f0 = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0)
        f0_expr = fiber_orientation.from_dispersed_direction(mean_direction=base_f0, mesh=mesh, max_angle=30.0, seed=42)
    elif args.orientation == "vector":
        f0_expr = fiber_orientation.from_vector((1.0, 1.0, 0.0))
    else:
        raise ValueError(f"Unknown orientation method: {args.orientation}")

    # 2. State Variable Upgrade (Required for Remodeling)
    if args.enable_remodeling:
        # Project the expression into a DG0 state variable so it can be overwritten
        V_fibers = dolfin.VectorFunctionSpace(mesh, "DG", 0)
        f0_target = dolfin.project(f0_expr, V_fibers, solver_type="cg", preconditioner_type="jacobi")
        f0_target.rename("reference_fiber", "reference_fiber")
    else:
        # Keep it as a pure static UFL expression
        f0_target = f0_expr

    phi_c = dolfin.Constant(0.2)  # 20% cell volume fraction

    def variation(t: float) -> float:
        freq = 1.0
        return 0.75 + 0.25 * math.sin(2.0 * math.pi * freq * (t - problem.steps[1].t_ini))

    alpha_t = [
        ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=0.75),
        ActivePowerConfig.function(k_step=1, func=variation),
    ]

    active_params = ActiveParams(
        phi_c=phi_c,
        f0=f0_target,  # Pass the state variable (or expression) here
        f_max=50.0,
        activation_configs=alpha_t,
        simulation_steps=sim_step,
        use_force_length=True,
        lmbda_opt=1.05,
        W=0.3,
    )
    active_mat = ActiveMaterial(problem.kinematics, active_params, name="fibers")

    material = active_mat + passive_mat

    for step in [0, 1]:
        op_hyper_el = HyperElasticity(
            disp=problem.displacement_subsol.subfunc,
            disp_test=problem.displacement_subsol.dsubtest,
            material=material,
            measure=problem.dV,
            k_step=step,
        )

        problem.add_operator(op_hyper_el, k_step=step)

        problem.add_constraint(
            V=problem.displacement_subsol.fs,
            sub_domains=boundaries_mf,
            sub_domain_id=1,
            val=[0.0, 0.0, 0.0],
            k_step=step,
        )

        problem.add_constraint(
            V=problem.displacement_subsol.fs,
            sub_domains=boundaries_mf,
            sub_domain_id=2,
            val=[0.0, 0.0, 0.0],
            k_step=step,
        )

    # ----------------------------------------------------------------- #
    # QoI Callbacks & Remodeling Injection
    # ----------------------------------------------------------------- #
    def get_p_active(_: Any) -> float:
        return active_mat.current_activation

    problem.add_qoi(
        name="active_power",
        expr=get_p_active,
        point=[0.5, 0.5, 0.5],
        update_type="direct",
    )

    problem.add_qoi(
        name="disp_y_top_face",
        expr=problem.displacement_subsol.subfunc[1],
        point=[0.5, 1.0, 0.5],
        update_type="direct",
    )

    # Hack: Use a direct QoI to trigger remodeling at every step evaluation
    if args.enable_remodeling:
        def trigger_remodel(_: Any) -> float:
            # We use a nominal dt. If dolfin_mech gives access to the real current dt, use that.
            remodel_fibers(f0_function=f0_target, kinematics=problem.kinematics, dt=0.05, tau=1.0)
            return 0.0

        problem.add_qoi(
            name="remodel_trigger",
            expr=trigger_remodel,
            point=[0.0, 0.0, 0.0],
            update_type="direct",
        )

    set_fois_active_fibers(problem, 0, material, f0_target)

    solver = dolfin_mech.core.NonlinearSolver(
        problem=problem, parameters={"sol_tol": [1e-6, 1e-6], "n_iter_max": 15}, write_iter=False
    )

    # Dynamic output directory
    suffix = "_remodel" if args.enable_remodeling else ""
    output_dir = Path(f"active_cube_results_{args.orientation}{suffix}")
    output_dir.mkdir(exist_ok=True)

    integrator = dolfin_mech.core.TimeIntegrator(
        problem=problem,
        solver=solver,
        parameters={
            "n_iter_for_accel": 4,
            "n_iter_for_decel": 16,
            "accel_coeff": 2,
            "decel_coeff": 2,
        },
        print_out=str(output_dir / "cube"),  # type: ignore
        print_sta=str(output_dir / "cube"),  # type: ignore
        write_qois=str(output_dir / "cube") + "-qois",  # type: ignore
        write_sol=str(output_dir / "cube"),  # type: ignore
    )

    start_time = time.perf_counter()
    integrator.integrate()
    integrator.close()
    end_time = time.perf_counter()
    
    print("\nSimulation finished!")
    print(f"--> Total integration time: {end_time - start_time:.3f} seconds")
    print(f"--> Open {output_dir}/cube.xdmf in ParaView.")


def set_fois_active_fibers(
    problem: dolfin_mech.problems.Problem,
    foi_degree: int,
    material: Any,
    f0_target: Any,
) -> dolfin_mech.problems.Problem:
    """FOIs for Anisotropic Active Stress analysis."""
    problem.set_foi_finite_elements_DG(degree=foi_degree)
    problem.set_foi_function_spaces()

    # Passive + Active Stress
    problem.add_foi(name="cauchy_stress_total", expr=material.cauchy, fs=problem.mfoi_fs, update_type="project")
    problem.add_foi(name="green_lagrange_strain", expr=problem.kinematics.E, fs=problem.mfoi_fs, update_type="project")

    # Save the reference fiber so we can watch it remodel in ParaView
    problem.add_foi(name="reference_fibers", expr=f0_target, fs=problem.vfoi_fs, update_type="project")

    active_mat = next((m for m in material.components if "fibers" in m.name), None)

    if active_mat:
        # Current Fiber Direction (Push-forward of f0)
        f_current = problem.kinematics.F * active_mat._parameters.f0
        f_current_norm = f_current / dolfin.sqrt(dolfin.inner(f_current, f_current))

        problem.add_foi(
            name="current_fibers",
            expr=f_current_norm,
            fs=problem.vfoi_fs,
            update_type="project",
        )

    return problem


if __name__ == "__main__":
    main()
```

### Running the tests:
You can run your base orientation test like before:
```bash
mpirun -n 6 python3 playground_hill_type.py --orientation random
```

And then run it again with remodeling enabled to watch the state variables adapt:
```bash
mpirun -n 6 python3 playground_hill_type.py --orientation random --enable-remodeling
```

When you open the two different output directories in ParaView, look at the `reference_fibers` field. In the normal run, it will remain static. In the `--enable-remodeling` run, you will see the $\mathbf{f}_0$ vectors progressively steering themselves into the principal stretch direction as the cube twists!
