#----------------------------#
# Author: Thomas Lavigne
# Affiliation: Laboratoire de 
#       Mécanique des solides
# Date: 14/01/2026
#----------------------------#



# agaparse
# pour info fonction type que j'utilisais avant. Pour l'instant hardcodé dans le main
# def evaluate_point(mesh, function, contributing_cells, point, output_list, index):
#     """
#     Suitable Evaluations functions for Parallel computation
#     Inputs: mesh, function to evaluate, contributing cells to the point, point, output list to store the value, index in the list
#     Outputs: the evaluated function value is added at the index location in output list
#     """
#     from mpi4py            import MPI
#     function_eval = None
#     if len(contributing_cells) > 0:
#         function_eval = function.eval(point, contributing_cells[:1])
#     function_eval = mesh.comm.gather(function_eval, root=0)
#     # Choose first pressure that is found from the different processors
#     if mpi4py.MPI.COMM_WORLD.rank == 0:
#         for element in function_eval:
#             if element is not None:
#                 output_list[index]=element[0]
#                 break
#    pass



#----------------------------#
#         Libraries
#----------------------------#

import dataclasses

# Core FEniCSx
import dolfinx
from dolfinx.fem.petsc import NonlinearProblem, NewtonSolverNonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
import ufl
import basix
import mpi4py
import petsc4py
if mpi4py.MPI.COMM_WORLD.rank == 0:
    print("dolfinx version is ", dolfinx.__version__)

# 
import meshing_functions
import terzaghi_analytics
import utils



import time
import os 
import csv
import numpy


#----------------------------#
@dataclasses.dataclass
class Geometry:
    """
    Docstring for Geometry
    """
    folder: str
    filename: str
    gdim: int = 0
    markers: dict = dataclasses.field(default_factory=dict) # "name", (dimension, identificator(centerofmass), tag)

@dataclasses.dataclass
class SimulationMeasures:
    """
    Docstring for SimulationMeasures
    """
    dx: ufl.Measure
    ds: ufl.Measure
    normal: ufl.FacetNormal

def set_measures(domain, metadata):
    """
    Docstring for set_measures
    
    :param domain: Description
    :param metadata: Description
    """
    ds = ufl.Measure("ds", domain=domain.mesh, subdomain_data=domain.facet_tags, metadata=metadata)
    dx = ufl.Measure("dx", domain=domain.mesh, subdomain_data=domain.cell_tags, metadata=metadata)
    normal = ufl.FacetNormal(domain.mesh)
    return SimulationMeasures(dx=dx, ds=ds, normal=normal)

def L2_error(mesh, solution,load,time,material,dimensions,kmax,measures):
    """
    Docstring for L2_error
    
    :param mesh: Description
    :param solution: Description
    :param load: Description
    :param time: Description
    :param material: Description
    :param dimensions: Description
    :param kmax: Description
    :param measures: Description
    """
    p_subspace, subspace_to_parent = solution.function_space.sub(0).collapse()
    p_theo  = dolfinx.fem.Function(p_subspace)
    p_theo.interpolate(lambda x: terzaghi_analytics.analytical_pressure_terzaghi(x, load, time, material, dimensions, kmax))
    L2_error = dolfinx.fem.form(ufl.inner(solution.sub(0) - p_theo, solution.sub(0) - p_theo) * measures.dx)
    error_local = dolfinx.fem.assemble_scalar(L2_error)
    error = mesh.comm.allreduce(error_local, op=mpi4py.MPI.SUM)
    return error

if __name__=="__main__":
    # 
    begin_t = time.time()
    #----------------------------#
    #         User inputs
    #----------------------------#
    # 
    #--------      Time     --------#

    t_init = 0.0
    T_end = 15.0 # Total simulation time
    dt    = 15/300

    #--------    Geometry   --------#

    geometry   = Geometry(folder="./mesh/", filename="rectangle_mesh.msh", gdim=2)

    dimensions = {"Length": 1e-4, "Height": 1e-5}    
    lc         = dimensions["Length"]/50
    markers    = {"Left": 1, "Top": 2, "Right": 3, "Bottom": 4, "Domain": 10}
    export     = {"folder": "mesh", "filename": "rectangle_mesh"}
    options    = {"General.Terminal": 1, "Mesh.MeshSizeMin": lc, "Mesh.MeshSizeMax": lc}

    # --------   bcs & CIs  --------#

    # Initial porosity
    porosity_0 = 0.2

    # Initial pressure
    p_left = 100
    p_init = p_left


    #--------    Material   --------#

    permeability = 1.8e-15 # [m^2]
    interstitial_fluid_viscosity = 1e-2 # [Pa.s]
    young = 5000 # [Pa]
    poisson = 0.4 # [-]

    lambda_lame = (young*poisson)/((1+poisson)*(1-2*poisson))
    mu_lame     = young/(2*(1+poisson))

    #--------  Computation  --------#
    metadata = {"quadrature_degree": 4}

    #----------------------------#
    #         Start FEM
    #----------------------------#
    # 
    t = t_init
    if mpi4py.MPI.COMM_WORLD.rank == 0:
        try:
            print("Generating mesh on rank 0...")
            success = meshing_functions.gmsh_rectangle(dimensions, markers, export, options)
        except:
            print(f"Failed to generate the mesh: {e}")
            exit(1)
    #
    # ensure waiting the mesh process
    mpi4py.MPI.COMM_WORLD.Barrier()

    try:
        domain = dolfinx.io.gmsh.read_from_msh(geometry.folder+geometry.filename, comm=mpi4py.MPI.COMM_WORLD, gdim=geometry.gdim)
    except OSError:
        print(f"Error: '{geometry.filename}' not found. Please ensure the mesh file is generated.")
        exit(1)

    measures = set_measures(domain,metadata)

    mesh_stats = utils.get_element_size_stats(domain.mesh)
    volume  = dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * measures.dx))
    volume_ = domain.mesh.comm.allreduce(volume, op=mpi4py.MPI.SUM)
    if mpi4py.MPI.COMM_WORLD.rank == 0:
        print("--- Loaded Mesh Stats ---")
        print(f"Total Volume: {volume_}")
        print(f"Mean Element Size (h_bar): {mesh_stats['mean_h']:.6e}")
        print(f"Standard Deviation (sigma_h): {mesh_stats['std_dev_h']:.6e}")


    # To evaluate at any physical point
    bb_tree = dolfinx.geometry.bb_tree(domain.mesh, domain.mesh.topology.dim)

    ##################################################################################
    points = numpy.zeros((3, 11))
    x = numpy.linspace(0, dimensions["Length"], 11)
    points[0] = x

    cells = []
    points_on_proc = []
    # Find cells whose bounding-box collide with the the points
    cell_candidates = dolfinx.geometry.compute_collisions_points(bb_tree, points.T)
    # Choose one of the cells that contains the point
    colliding_cells = dolfinx.geometry.compute_colliding_cells(domain.mesh, cell_candidates, points.T)
    for i, point in enumerate(points.T):
        if len(colliding_cells.links(i)) > 0:
            points_on_proc.append(point)
            cells.append(colliding_cells.links(i)[0])
    points_on_proc = numpy.array(points_on_proc, dtype=numpy.float64)
    ##################################################################################
    ##################################################################################
    coordinate = numpy.zeros((3,1))
    coordinate[1] = dimensions["Height"]/2

    cells_coordinate = []
    points_on_proc_coordinate = []
    # Find cells whose bounding-box collide with the the points
    cell_candidates_coordinate = dolfinx.geometry.compute_collisions_points(bb_tree, coordinate.T)
    # Choose one of the cells that contains the point
    colliding_cells_coordinate = dolfinx.geometry.compute_colliding_cells(domain.mesh, cell_candidates_coordinate, coordinate.T)
    for i, point in enumerate(coordinate.T):
        if len(colliding_cells_coordinate.links(i)) > 0:
            points_on_proc_coordinate.append(point)
            cells_coordinate.append(colliding_cells_coordinate.links(i)[0])
    points_on_proc_coordinate = numpy.array(points_on_proc_coordinate, dtype=numpy.float64)
    ##################################################################################

    # Elements & Function Spaces
    P1_scalar = basix.ufl.element("P", domain.mesh.topology.cell_name(), degree=1)
    P1_vector = basix.ufl.element("P", domain.mesh.topology.cell_name(), degree=1, shape=(domain.mesh.topology.dim,))
    P2_vector = basix.ufl.element("P", domain.mesh.topology.cell_name(), degree=2, shape=(domain.mesh.topology.dim,))

    P1_space    = dolfinx.fem.functionspace(domain.mesh, P1_scalar)
    P1_v_space  = dolfinx.fem.functionspace(domain.mesh, P1_vector)
    mixed_space = dolfinx.fem.functionspace(domain.mesh, basix.ufl.mixed_element([P1_scalar, P2_vector]))

    # Unknowns and trial and tests
    solution          = dolfinx.fem.Function(mixed_space, name="Solution_0_pressure_1_displacement")
    previous_solution = dolfinx.fem.Function(mixed_space, name="Previous_Solution")
    q_p, q_u          = ufl.TestFunctions(mixed_space)
    dsolution         = ufl.TrialFunction(mixed_space)

    # Mapping sub-spaces for easy access
    pressure_fspace    , pressure_to_ms     = mixed_space.sub(0).collapse()
    displacement_fspace, displacement_to_ms = mixed_space.sub(1).collapse()

    # Post-processing functions (and internal)
    u_export  = dolfinx.fem.Function(P1_v_space     , name="Displacement")
    p_export  = dolfinx.fem.Function(pressure_fspace, name="Fluid pressure")
    #
    porosity          = dolfinx.fem.Function(P1_space, name="Porosity")
    previous_porosity = dolfinx.fem.Function(P1_space)

    # Expressions
    # Beware this expression has not been pulled back yet
    vol_strain_inc = ufl.nabla_div(solution.sub(1) - previous_solution.sub(1))
    expr_body = (previous_porosity + vol_strain_inc) / (1 + vol_strain_inc)
    porosity_expr = dolfinx.fem.Expression(expr_body , P1_space.element.interpolation_points)

    #  CI
    # Instant load we assume previous and current pressure to be the pressure mag applied
    solution.x.array[pressure_to_ms]          = p_init
    solution.x.scatter_forward()
    previous_solution.x.array[pressure_to_ms] = p_init
    previous_solution.x.scatter_forward()
    # Alternative
    # solution.sub(0).interpolate(lambda x: np.full(x.shape[1], p_left))
    # solution.x.scatter_forward()
    # previous_solution.x.array[:] = solution.x.array[:]
    # previous_solution.x.scatter_forward()

    # 
    porosity.x.array[:]=porosity_0
    porosity.x.scatter_forward()
    previous_porosity.x.array[:]=porosity_0
    previous_porosity.x.scatter_forward()

    #  BCs 
    bcs    = []
        # Helper to find facets
    def locate_dofs(subspace, tag_name):
        return dolfinx.fem.locate_dofs_topological(
            subspace, 
            domain.facet_tags.dim, 
            domain.facet_tags.find(domain.physical_groups[tag_name].tag)
        )
    
    # u_y = 0: Using a constant allows dynamic change. This serves as an example. 
    bcs.append(dolfinx.fem.dirichletbc(dolfinx.fem.Constant(domain.mesh,dolfinx.default_scalar_type(0)), 
                                        locate_dofs(mixed_space.sub(1).sub(1), "Bottom"), 
                                        mixed_space.sub(1).sub(1)))
    # u = (0,0): In a mixed_space, adding a vector dirichletbc to the subspace is not possible directly.
    bcs.append(dolfinx.fem.dirichletbc(dolfinx.default_scalar_type(0), 
                                        locate_dofs(mixed_space.sub(1).sub(0), "Right"), 
                                        mixed_space.sub(1).sub(0)))
    bcs.append(dolfinx.fem.dirichletbc(dolfinx.default_scalar_type(0), 
                                        locate_dofs(mixed_space.sub(1).sub(1), "Right"), 
                                        mixed_space.sub(1).sub(1)))
    # u_y = 0: If no dynamic change is required we can just use a scalar
    bcs.append(dolfinx.fem.dirichletbc(dolfinx.default_scalar_type(0), 
                                        locate_dofs(mixed_space.sub(1).sub(1), "Top"), 
                                        mixed_space.sub(1).sub(1)))
    # p_l = 0
    bcs.append(dolfinx.fem.dirichletbc(dolfinx.default_scalar_type(0), 
                                        locate_dofs(mixed_space.sub(0), "Left"),
                                        mixed_space.sub(0)))

    # Weak form
    def Hookean(u):
        """
        Fixed Hookean Law.
        Error in original code: ufl.sym(ufl.nabla_div(u)) expects a tensor, but nabla_div is scalar.
        Corrected to: ufl.sym(ufl.grad(u))
        """
        epsilon = ufl.sym(ufl.grad(u))
        return lambda_lame * ufl.nabla_div(u) * ufl.Identity(domain.mesh.geometry.dim) + 2 * mu_lame * epsilon
    
    # Hard_split (solution.split is shallow I think)
    fluid_pressure, displacement      = ufl.split(solution)
    fluid_pressure_n,  displacement_n = ufl.split(previous_solution)

    # Mass Conservation
    residual  = (
        (1/dt)*ufl.nabla_div(displacement-displacement_n)*q_p*measures.dx 
        + (permeability/interstitial_fluid_viscosity)*ufl.dot(ufl.grad(fluid_pressure),ufl.grad(q_p))*measures.dx  
        )
    # Momentum balance
    residual += (
        ufl.inner(ufl.grad(q_u),Hookean(displacement))*measures.dx 
        - fluid_pressure * ufl.nabla_div(q_u)*measures.dx 
        + p_left*ufl.inner(q_u,measures.normal)*measures.ds(domain.physical_groups["Left"].tag)
        )

    # Solver Setup
    petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none", #"bt", "basic"
    "snes_monitor": None,
    "snes_atol": 1e-14,
    "snes_rtol": 1e-14,
    "snes_stol": 1e-14,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    # "ksp_view": None # <--- Adds the verification output to your terminal
    }

    problem = NonlinearProblem(residual, solution, bcs=bcs,
        petsc_options=petsc_options, 
        petsc_options_prefix="porous_consolidation",
        J = ufl.derivative(residual,solution,dsolution))
    
    dolfinx.log.set_log_level(dolfinx.log.LogLevel.INFO)

    # Output vtk ou xdmf for export 
    os.makedirs("outputs/VTK", exist_ok=True)

    xdmf = dolfinx.io.XDMFFile(domain.mesh.comm, "outputs/results.xdmf", "w")
    xdmf.write_mesh(domain.mesh)
    # Extract displacement part for export
    u_export.interpolate(solution.sub(1))
    p_export.interpolate(solution.sub(0))
    xdmf.write_function(p_export, t) # Pressure
    xdmf.write_function(u_export, t)        # Displacement
    xdmf.write_function(porosity, t)        # Porosity

    pressure_vtk       = dolfinx.io.VTKFile(domain.mesh.comm, "outputs/VTK/pressure.pvd", "w")
    pressure_vtk.write_mesh(domain.mesh)

    displacement_vtk   = dolfinx.io.VTKFile(domain.mesh.comm, "outputs/VTK/u_export.pvd", "w")
    displacement_vtk.write_mesh(domain.mesh)

    porosity_vtk       = dolfinx.io.VTKFile(domain.mesh.comm, "outputs/VTK/velocity.pvd", "w")
    porosity_vtk.write_mesh(domain.mesh)

    # Define QoIs (Quantities of Interest) for CSV
    # Example: Average Pressure on Left boundary
    # We compile the form once for efficiency
    p_right_integ_form = dolfinx.fem.form(fluid_pressure * measures.ds(domain.physical_groups["Right"].tag))
    area_right_form    = dolfinx.fem.form(1.0 * measures.ds(domain.physical_groups["Right"].tag))
    area_right_local   = dolfinx.fem.assemble_scalar(area_right_form)
    area_right         = domain.mesh.comm.allreduce(area_right_local, op=mpi4py.MPI.SUM)

    csv_file = open("outputs/qoi_history.csv", "w", newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["time", "avg_pressure_right", "max_displacement_x", "evaluated displacement", "L2_Error"])


    # Loop and export <= try except the solve as usual with break to not corrupt files
    step = 0
    print(f"{'Step':<5} | {'Time':<10} | {'Newton Iter':<12} | {'Residual':<15}")
    print("-" * 50)

    frequency = 50

    while t < T_end:
        t += dt
        step += 1
        
        try:
            # Solve
            problem.solve()
            converged = problem.solver.getConvergedReason() > 0
            iter = problem.solver.getIterationNumber()
            
            # Check convergence
            if not converged:
                raise RuntimeError("Newton Solver did not converge")
            
            # Update Porosity
            porosity.interpolate(porosity_expr)
            
            # Update Previous State
            previous_solution.x.array[:] = solution.x.array[:]
            previous_solution.x.scatter_forward()
            previous_porosity.x.array[:] = porosity.x.array[:]
            previous_porosity.x.scatter_forward()
            
            # Post-Processing: Project/Interpolate for IO
            # Extract displacement part for export
            u_export.interpolate(solution.sub(1))
            p_export.interpolate(solution.sub(0))
            
            # Write to XDMF
            if step % frequency == 0:
                xdmf.write_function(p_export, t) # Pressure
                xdmf.write_function(u_export, t) # Displacement
                xdmf.write_function(porosity, t) # Porosity
                pressure_vtk.write_function(p_export,t)
                displacement_vtk.write_function(u_export,t)
                porosity_vtk.write_function(porosity,t)

            # Calculate QoIs
            p_val = dolfinx.fem.assemble_scalar(p_right_integ_form)
            p_val = domain.mesh.comm.allreduce(p_val, op=mpi4py.MPI.SUM)
            avg_p_right = p_val / area_right if area_right > 0 else 0
            
            max_disp = numpy.max(numpy.abs(u_export.x.array)) # Simplified local max

            L2_error_value = L2_error(domain.mesh, solution, load=p_left, time=[t, t_init], material=[young, poisson, permeability, interstitial_fluid_viscosity], dimensions=dimensions, kmax=1000, measures=measures)
            
            u_value = solution.sub(1).sub(0).eval(points_on_proc_coordinate, cells_coordinate)
            u_value = domain.mesh.comm.gather(u_value, root=0)

            if step % frequency == 0:
                u_values = solution.sub(1).eval(points_on_proc, cells)
                p_values = solution.sub(0).eval(points_on_proc, cells)
                u_values = domain.mesh.comm.gather(u_values, root=0)
                p_values = domain.mesh.comm.gather(p_values, root=0)
                # 
                if domain.mesh.comm.rank == 0:
                    # Choose first value that is found from the different processors
                    for val_arr in p_values:
                        if len(val_arr) > 0:
                            p_values = val_arr
                            break
                    for val_arr in u_values:
                        if len(val_arr) > 0:
                            u_values = val_arr
                            break
                    u_x = u_values[:,0]
                    u_y = u_values[:,1]
                    x_coords = points_on_proc[:, 0]
                    y_coords = points_on_proc[:, 1]
                    data_to_save = numpy.column_stack(([t]*len(x_coords), x_coords, y_coords, u_x, u_y, p_values))
                    #Create a dynamic filename using an f-string
                    filename = f"outputs/simulation_data_step_{step}.csv"
                    # Save to CSV
                    # header argument adds column names; comments='' removes the default '#' prefix
                    numpy.savetxt(filename, data_to_save, delimiter=",", header="t, x,y,u_x,u_y,p", comments="")
                    print(f"Exported data to {filename}")
            
            # Write CSV
            if domain.mesh.comm.rank == 0 and step % frequency == 0:
                # Récupère la première valeur d'un processeur non vide
                for val_arr in u_value:
                    if len(val_arr) > 0:
                        u_value = val_arr.item()
                        break
                csv_writer.writerow([t, avg_p_right, max_disp, u_value, L2_error_value])
                print(f"step: {step:<5} | time: {t:<10.4f}s | iterations: {iter:<12} | L2_norm: {L2_error_value:<10.4e} Pa^2 | {'Converged':<15}")
            
            # sometimes you want to deform the mesh by a displacement or 
            # an increment of displacement you can use this command see 
            # https://th0maslavigne.github.io/FEniCSx_GMSH_tutorials/Tutoriels/Elastic_Incremental_Beam/README.html
            # domain.geometry.x[:, :domain.geometry.dim] += du_update.x.array.reshape((-1, domain.geometry.dim))


        except Exception as e:
            print(f"Simulation failed at time t={t} with error: {e}")
            break
    
    pressure_vtk.close()
    displacement_vtk.close()
    porosity_vtk.close()
    xdmf.close()
    csv_file.close()
    #####remarks
    # Should add export csvs of qois and fois and L2 error for this cas analytics ? 
    # example of foi is mean disp on top, mean pressure and porosity bottom using integrals
    #  add time evaluation of simulation

    end_t = time.time()
    t_hours = int((end_t-begin_t)//3600)
    tmin = int(((end_t-begin_t)%3600)//60)
    tsec = int(((end_t-begin_t)%3600)%60)
    if mpi4py.MPI.COMM_WORLD.rank == 0:
        print(f"FEM operated in {t_hours} h {tmin} min {tsec} sec")