#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#
#
#------------------------------------#
#              Modules               #
#------------------------------------#
# 
import meshing_functions
import terzaghi_analytics
import utils
#
#------------------------------------#
#              Packages              #
#------------------------------------#
#
import numpy 
import pandas
import matplotlib
matplotlib.use('Agg')
import os, sys
#
import dolfin
print("dolfin version: ",dolfin.__version__)
# 
import fenics
import dolfin_mech
# 
#
#------------------------------------#
#           Specific functions       #
#------------------------------------#
#



# 
#
#------------------------------------#
#              Main Script           #
#------------------------------------#
#
if __name__=="__main__":

    prefix = "Prise_en_main_dolfin_mech/Terzaghi_and_Darcy/Restructure/"


    geometry = {"Length": 1e-4, "Height": 1e-5}
    lc       = geometry["Length"]/50
    markers  = {"Left": 1, "Top": 2, "Right": 3, "Bottom": 4, "Domain": 10}
    export   = {"folder": prefix+"mesh", "filename": "rectangle_mesh"}
    options  = {"General.Terminal": 1, "Mesh.MeshSizeMin": lc, "Mesh.MeshSizeMax": lc}

    quadrature_degree = 4
    P_ext = 100
    p_init = 0.0
    # p_init = P_ext
    load_params={ "P_ext": P_ext }

    K_l_scalar   = 1.8e-15/1e-2
    # cf https://th0maslavigne.github.io/dolfin_mech_doc/_modules/dolfin_mech/Material.html#material_factory
    mat_params   = {"model":"Kirchhoff", "parameters":{"E":5e3, "nu":0.4}, "flow": {"K_l": fenics.as_tensor([[K_l_scalar,0],[0,K_l_scalar]])}} # "Kirchhoff" ;"NeoHookean" ; "NH_bar"
    
    step_param = {"duration_load":15 , "dt_ini_load":15/300, "dt_min_load":15/1000,  "duration_unload":15 , "dt_ini_unload":15/300, "dt_min_unload":15/1000}

    solver_param = {"sol_tol": [1e-10], "n_iter_max": 32}

    time_integrator_param = {"n_iter_for_accel": 4, "n_iter_for_decel": 16, "accel_coeff": 2, "decel_coeff": 2}

    res_basename = prefix+"results/run_Terzaghi_new"

    # Get MPI communicator and rank
    comm = dolfin.MPI.comm_world
    rank = dolfin.MPI.rank(comm)

    output_folder = os.path.dirname(res_basename)
    if output_folder and not os.path.exists(output_folder):
        # Using Rank 0 to create the folder prevents race conditions in MPI
        if rank == 0:
            os.makedirs(output_folder, exist_ok=True)
        # Wait for Rank 0 to finish creating the folder
        dolfin.MPI.barrier(comm)


    # 1. Initialize local status (0 = fail, 1 = success)
    # All ranks start assuming failure to be safe
    local_status = 0
    
    # 2. Only Rank 0 performs the heavy lifting
    if rank == 0:
        success = meshing_functions.gmsh_rectangle(geometry, markers, export, options)
        
        if success:
            local_status = 1
        else:
            print("Mesh generation has failed.")
            exit()

    # Wait for Rank 0 to finish writing files (ensures file system consistency)
    dolfin.MPI.barrier(comm)

    # 4. Broadcast the result
    # We use MPI.max to 'broadcast' the 1 from Rank 0 to everyone else.
    # Since other ranks have 0, the max will be 1 (success) or 0 (failure).
    global_status = dolfin.MPI.max(comm, local_status)

    # 5. Collective Exit
    if global_status == 0:
        dolfin.info("Aborting execution on all ranks. Ensure the mesh was properly created")
        sys.exit(1)


    # ------------------------- Mesh Loading ------------------------- #
    # Initialize an empty mesh
    mesh = dolfin.Mesh()
    dolfin.XDMFFile(export["folder"]+"/"+export["filename"]+"_domain.xdmf").read(mesh)
    # Boundaries tag
    mvc = dolfin.MeshValueCollection("size_t", mesh, mesh.topology().dim() - 1)
    dolfin.XDMFFile(export["folder"]+"/"+export["filename"]+"_boundaries.xdmf").read(mvc, "name_to_read")
    boundaries_mf = dolfin.cpp.mesh.MeshFunctionSizet(mesh, mvc)
    # Points tag (Required by dolfin_mech problem class)
    points_mf = dolfin.MeshFunction("size_t", mesh, 0)
    points_mf.set_all(0)
    # Domain(s) tag
    domains_mvc = dolfin.MeshValueCollection("size_t", mesh, mesh.topology().dim())
    with dolfin.XDMFFile(export["folder"]+"/"+export["filename"]+"_domain.xdmf") as infile:
        infile.read(domains_mvc, "name_to_read")
    domains_mf = dolfin.MeshFunction("size_t", mesh, domains_mvc)
    # Sanity Check: Print unique tags found in the loaded mesh
    meshing_functions.tagging_sanity_check(domains_mf, boundaries_mf, markers)
    mesh_stats = meshing_functions.get_element_size_stats_legacy(mesh)

    volume_ = dolfin.assemble(dolfin.Constant(1.0) * dolfin.dx(domain=mesh))
    dolfin.info("--- Loaded Mesh Stats ---")
    dolfin.info(f"Total Volume: {volume_}")
    dolfin.info(f"Mean Element Size (h_bar): {mesh_stats['mean_h']:.6e}")
    dolfin.info(f"Standard Deviation (sigma_h): {mesh_stats['std_dev_h']:.6e}")





    # ------------------------- Initialise ------------------------- #
    # initialize
    problem = dolfin_mech.Problem()
    # load mesh
    problem.set_mesh(mesh, define_spatial_coordinates=True, define_facet_normals=True, compute_bbox=False, compute_local_cylindrical_basis=False)
    # identify dV and dS based on tags
    problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)
    # 
    problem.set_quadrature_degree(quadrature_degree=quadrature_degree)
    # 
    # ------------------------- unknowns ------------------------- #
    # set subsols
    # displacement
    problem.displacement_degree = 2
    problem.displacement_subsol = problem.add_vector_subsol(name="displacement", family="CG", degree=problem.displacement_degree)
    # pressure and initial value
    p_init = p_init
    problem.pressure_degree = problem.displacement_degree-1
    problem.pl_subsol = problem.add_scalar_subsol(name="liquid_pressure", family="CG", degree=problem.pressure_degree, init_val=p_init)
    #
    problem.set_solution_finite_element()
    problem.set_solution_function_space()
    problem.set_solution_functions()

    # ------------------------- Kinematics ------------------------- #
    # 
    # set kinematics and define need to have old value

    # tester ça seul
    problem.kinematics = dolfin_mech.Kinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)
    # problem.kinematics = dolfin_mech.LinearizedKinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)
    # 
    # ------------------------- Step ------------------------- #
    # 
    load_phase = problem.add_step(Deltat=step_param["duration_load"], dt_ini=step_param["dt_ini_load"], dt_min=step_param["dt_min_load"])
    # 
    unload_phase = problem.add_step(Deltat=step_param["duration_unload"], dt_ini=step_param["dt_ini_unload"], dt_min=step_param["dt_min_unload"])
    # 
    # ------------------------- Dirichlet BCs ------------------------- #
    
    # BCs for all steps:
    for index_step, step_step in enumerate(problem.steps):
        problem.add_constraint(
            V=problem.pl_subsol.fs,
            sub_domains=boundaries_mf,
            sub_domain_id=markers["Left"],   
            val=0.0,
            k_step=index_step
        )
    # 
        problem.add_constraint(
            V=problem.displacement_subsol.fs.sub(1),
            sub_domains=boundaries_mf,
            sub_domain_id=markers["Top"],   
            # val_ini=0.0,
            # val_fin=1.0,
            val =0.0,
            k_step=index_step
        )
    # 
        problem.add_constraint(
            V=problem.displacement_subsol.fs.sub(1),
            sub_domains=boundaries_mf,
            sub_domain_id=markers["Bottom"],
            val =0.0,
            k_step=index_step
        )
    # 
        problem.add_constraint(
            V=problem.displacement_subsol.fs.sub(0),
            sub_domains=boundaries_mf,
            sub_domain_id=markers["Right"],   
            # val_ini=0.0,
            # val_fin=1.0,
            val =0.0,
            k_step=index_step
        )
    # 
    # ------------------------- Neumann BCs ------------------------- #

    target_pressure = load_params.get("P_ext", 0.0)
    operator_neumann = dolfin_mech.SurfacePressureLoadingOperator(U_test=problem.displacement_subsol.dsubtest, kinematics=problem.kinematics, 
                                                            N=problem.mesh_normals, measure=problem.dS(markers["Left"]), P_val=target_pressure)
    problem.add_operator(operator=operator_neumann, k_step=load_phase)

    # ------------------------- Residual / Weak form ------------------------- #{"K_l": fenics.as_tensor([[5e-10,0],[0,5e-10]])}
    subdomain_id = None  
    operator_darcy_gradient = dolfin_mech.operator_darcy_gradient(function=problem.pl_subsol.subfunc, test=problem.pl_subsol.dsubtest,
                                                                    conductivity=mat_params["flow"]["K_l"],dx=problem.dV)
    
    # Change for divergence : IsochoricOperator = dot{J}
    operator_change_rate = dolfin_mech.operator_change_rate(function = problem.kinematics.J, function_old = problem.kinematics.J_old, 
                                                                    test = problem.pl_subsol.dsubtest, dt= dolfin.Constant(step_param["dt_ini_load"]), 
                                                                    dx= problem.dV )
    
    operator_solid_stress = dolfin_mech.HyperElasticityOperator(U=problem.displacement_subsol.subfunc, U_test=problem.displacement_subsol.dsubtest, 
                                                                    kinematics=problem.kinematics, material_model=mat_params["model"], 
                                                                    material_parameters=mat_params["parameters"], measure=problem.dV, formulation="PK2")
    
    # operator_solid_stress = dolfin_mech.operator_saint_venant_kirchoff(problem.kinematics, problem.displacement_subsol.subfunc, problem.displacement_subsol.dsubtest, 
    #                                                                 mat_params["parameters"], problem.dV)
    
    operator_liquid_stress = dolfin_mech.operator_fluid_stress(kinematics=problem.kinematics, function= problem.pl_subsol.subfunc, 
                                                                displacement=problem.displacement_subsol.subfunc,
                                                                test=problem.displacement_subsol.dsubtest, measure=problem.dV, formulation = "PK2")

    # Same material for all steps
    # beware it depends on time and therefore requires to be defined with the step to see its dt updated
    for index_step, step_step in enumerate(problem.steps):
        # K_l nabla p nabla ptest
        problem.add_operator(operator=operator_darcy_gradient, k_step=index_step)
        # dot(J) p_test = 0
        problem.add_operator(operator=operator_change_rate, k_step=index_step)
        # dWskel/dE : delta E utest - p J C-1 utest
        problem.add_operator(operator=operator_solid_stress, k_step=index_step)
        problem.add_operator(operator=operator_liquid_stress, k_step=index_step)

    # ------------------------- Qois ------------------------- #

    problem.add_qoi(
            name="pressure_right",
            expr=problem.pl_subsol.subfunc,
            point=[geometry["Length"], geometry["Height"]/2],
            update_type="direct"
            )

    problem.add_qoi(
            name="Displacement",
            expr=problem.displacement_subsol.subfunc[0],
            point=[0, geometry["Height"]/2],
            update_type="direct")
    
    # the following fails still

    # problem.add_qoi(
    #         name="k_l_curr_bottom",
    #         expr=(1/problem.kinematics.J)* problem.kinematics.F * K_l_scalar * problem.kinematics.F.T,
    #         point=[geometry["Length"], geometry["Height"]/2],
    #         update_type="direct")
    
    # problem.add_qoi(
    #         name="K_l_ref_bottom",
    #         expr=mat_params["flow"]["K_l"],
    #         point=[geometry["Length"], geometry["Height"]/2],
    #         update_type="direct")

    # ------------------------- Fois ------------------------- #
    problem.set_foi_finite_elements_DG(degree=0)
    problem.set_foi_function_spaces()

    problem.add_foi(expr=(1/problem.kinematics.J)* problem.kinematics.F * mat_params["flow"]["K_l"] * problem.kinematics.F.T, fs=problem.mfoi_fs, name="K_l_curr", update_type="project")
    problem.add_foi(expr=mat_params["flow"]["K_l"], fs=problem.mfoi_fs, name="K_l_ref", update_type="project")

    dolfin.info("DEBUG: Inspecting FOIs")
    for i, foi in enumerate(problem.fois):
        dolfin.info(f"FOI {i}: Name='{foi.name}'")

    # ------------------------- Solver & Integrator ------------------------- #
    solver = dolfin_mech.NonlinearSolver(
    problem=problem,
    parameters={"sol_tol": solver_param["sol_tol"]*len(problem.subsols), "n_iter_max": solver_param["n_iter_max"]},
    relax_type="constant",
    write_iter=0)

    verbose = 1

    integrator = dolfin_mech.TimeIntegrator(
        problem=problem,
        solver=solver,
        parameters=time_integrator_param,
        print_out=1,#res_basename*verbose,
        print_sta=res_basename*verbose,#1,#res_basename*verbose,
        write_qois=res_basename+"-qois",#1,#res_basename+"-qois",
        write_sol=res_basename*verbose,#res_basename*verbose,
        #write_vtus=res_basename*verbose,
        #write_vtus_with_preserved_connectivity=True
        )

    success = integrator.integrate()
    assert success, "Integration failed. Aborting."

    integrator.close()


    longitudinal_modulus = terzaghi_analytics.get_longitudinal_modulus_Enu(mat_params["parameters"]["E"], mat_params["parameters"]["nu"])
    print(f"M = {longitudinal_modulus:.4f}")


    # current k should stay approx K beware of loading
    k_l = K_l_scalar
    cv = k_l*longitudinal_modulus
    time = numpy.linspace(0,step_param["duration_load"],int(step_param["duration_load"]/step_param["dt_ini_load"])+1)
    pl_terz=terzaghi_analytics.terzaghi(P_ext,geometry["Length"],cv,geometry["Length"],time,0,500)

    utils.export_to_csv([time,pl_terz],prefix+"results/terzaghi.csv",["t","pl"])
    utils.transpose_csv(prefix+"results/terzaghi.csv",prefix+"results/terzaghi_T.csv")

    # 1. Load the .dat file
    # We skip the first row (header with #) and assign column names manually 
    # to ensure the data aligns correctly with the 3 columns of data.
    dat_file = res_basename+'-qois.dat'
    df_dat = pandas.read_csv(dat_file, delim_whitespace=True, skiprows=1, names=['t', 'pressure_right', 'U'])
    # df_dat = pandas.read_csv(dat_file, delim_whitespace=True, skiprows=1, names=['t', 'pressure_right', 'pressure_right_2', 'U'])

    # 2. Load the .csv file
    csv_file = prefix+'results/terzaghi_T.csv'
    df_csv = pandas.read_csv(csv_file)

    # 3. Create the Plot
    matplotlib.pyplot.figure(figsize=(10, 6))

    # Plot data from the .dat file
    matplotlib.pyplot.plot(df_dat['t'], df_dat['pressure_right'], 
            label='run_terzaghi (pressure right)', 
            color='blue', 
            linestyle='-', 
            marker='o', 
            markersize=4)
    
    # matplotlib.pyplot.plot(df_dat['t'], df_dat['pressure_right_2'], 
    #         label='run_terzaghi (pressure right)', 
    #         color='red', 
    #         linestyle='-', 
    #         marker='o', 
    #         markersize=4)

    # Plot data from the .csv file
    matplotlib.pyplot.plot(df_csv['t'], df_csv['pl'], 
            label='terzaghi_T (pl)', 
            color='orange', 
            linestyle='--', 
            marker='x', 
            markersize=4)

    # 4. Styling and Labels
    matplotlib.pyplot.xlabel('Time (t)')
    matplotlib.pyplot.ylabel('Pressure')
    matplotlib.pyplot.title('Pressure vs Time Comparison')
    matplotlib.pyplot.legend()
    matplotlib.pyplot.grid(True, linestyle=':', alpha=0.6)

    # 5. Show and/or Save
    matplotlib.pyplot.savefig(prefix+'results/pressure_comparison.png', dpi=300) # Save as high-res image
    # matplotlib.pyplot.show()

    # 2. Create the Plot
    matplotlib.pyplot.figure(figsize=(10, 6))

    # Plot Displacement vs Time
    matplotlib.pyplot.plot(df_dat['t'], df_dat['U'], 
            label='run_terzaghi (U)', 
            color='green', 
            linestyle='-', 
            marker='s', # Using squares to distinguish from the previous plot
            markersize=4)

    # 3. Styling
    matplotlib.pyplot.xlabel('Time (t)')
    matplotlib.pyplot.ylabel('Displacement (U)')
    matplotlib.pyplot.title('Displacement vs Time')
    matplotlib.pyplot.legend()
    matplotlib.pyplot.grid(True, linestyle=':', alpha=0.6)

    # 4. Save
    matplotlib.pyplot.savefig(prefix+'results/displacement_vs_time.png', dpi=300)
    # matplotlib.pyplot.show()