#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#
#
#------------------------------------#
#        In-house Packages           #
#------------------------------------#
# 
import rosaly_hydrogels
import dolfin_mech
import post_process
#
#------------------------------------#
#          Python Packages           #
#------------------------------------#
#
from pathlib import Path
import time
import numpy 
import pandas
import matplotlib
matplotlib.use('Agg')
#
import logging
# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- ADD THESE LINES TO SILENCE FENICS INTERNALS ---
logging.getLogger("ffc").setLevel(logging.WARNING)
logging.getLogger("ufl").setLevel(logging.WARNING)
logging.getLogger("dolfin").setLevel(logging.WARNING)

#------------------------------------#
#          FEnics Packages           #
#------------------------------------#
#
import fenics
import dolfin
print("dolfin version: ",dolfin.__version__)
# 
#------------------------------------#
#           Specific functions       #
#------------------------------------#
#
# Helper to fix AttributeError: 'Indexed' object has no attribute 'set_allow_extrapolation'
def safe_enable_extrapolation(func_obj):
    """
    Safely enables extrapolation on a function, handling cases where the
    object is a UFL Indexed view (sub-component of a mixed space).
    """
    target = func_obj
    # If it is an indexed object (e.g. u[0]), get the parent Function
    if hasattr(func_obj, "ufl_operands") and len(func_obj.ufl_operands) > 0:
        target = func_obj.ufl_operands[0]
    
    if hasattr(target, "set_allow_extrapolation"):
        target.set_allow_extrapolation(True)
    else:
        logger.warning(f"Could not set allow_extrapolation on object type: {type(target)}")
# 
def run_consolidation_1D():
    # ------------------------- Initialise ------------------------- #
    logger.info(f"Start FEM solving.")
    begin_t_fem =time.time()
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
    p_init = initial_pressure
    problem.pressure_degree = problem.displacement_degree-1
    problem.pl_subsol = problem.add_scalar_subsol(name="liquid_pressure", family="CG", degree=problem.pressure_degree, init_val=p_init)
    #
    problem.set_solution_finite_element()
    problem.set_solution_function_space()
    problem.set_solution_functions()
    # 
    # ------------------------- Kinematics ------------------------- #
    # 
    problem.kinematics = dolfin_mech.Kinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)
    # 
    if rank == 0:
        logger.info(f"Initialised the problem: {begin_t_fem - begin_t:.2f} seconds.")
    # ------------------------- Step ------------------------- #
    # 
    begin_t_step = time.time()
    for element in steps:
        problem.add_step(Deltat=element["duration"], dt_ini=element["dt_ini"], dt_min=element["dt_min"])
    if rank == 0:
        logger.info(f"Define steps: {begin_t_step - begin_t:.2f} seconds.")
    # 
    # ------------------------- Dirichlet BCs ------------------------- #
    #
    begin_t_dirichlet = time.time()
    # BCs for all steps:
    for index_step, step_step in enumerate(problem.steps):
        problem.add_constraint(
            V=problem.pl_subsol.fs,
            sub_domains=boundaries_mf,
            sub_domain_id=geometry_config.markers["Left"],   
            val=0.0,
            k_step=index_step
        )
    # 
        problem.add_constraint(
            V=problem.displacement_subsol.fs.sub(1),
            sub_domains=boundaries_mf,
            sub_domain_id=geometry_config.markers["Top"],   
            # val_ini=0.0,
            # val_fin=1.0,
            val =0.0,
            k_step=index_step
        )
    # 
        problem.add_constraint(
            V=problem.displacement_subsol.fs.sub(1),
            sub_domains=boundaries_mf,
            sub_domain_id=geometry_config.markers["Bottom"],
            val =0.0,
            k_step=index_step
        )
    # 
        problem.add_constraint(
            V=problem.displacement_subsol.fs.sub(0),
            sub_domains=boundaries_mf,
            sub_domain_id=geometry_config.markers["Right"],   
            # val_ini=0.0,
            # val_fin=1.0,
            val =0.0,
            k_step=index_step
        )     
    if rank == 0:
        logger.info(f"Added dirichlet BCs: {begin_t_dirichlet - begin_t:.2f} seconds.")
    # 
    # ------------------------- Neumann BCs ------------------------- #
    begin_t_neumann = time.time()
    # 
    operator_neumann = dolfin_mech.SurfacePressureLoadingOperator(U_test=problem.displacement_subsol.dsubtest, kinematics=problem.kinematics, 
                                                            N=problem.mesh_normals, measure=problem.dS(geometry_config.markers["Left"]), P_val=left_pressure)
    # apply it to first step
    problem.add_operator(operator=operator_neumann, k_step=0)
    
    if rank == 0:
        logger.info(f"Added Neumann BCs: {begin_t_neumann - begin_t:.2f} seconds.")
    # ------------------------- Residual / Weak form ------------------------- 
    begin_t_residual = time.time()
    operator_darcy_gradient = rosaly_hydrogels.operators.DarcyGradient(function=problem.pl_subsol.subfunc, test=problem.pl_subsol.dsubtest,
                                                                    conductivity=mat_params["flow"]["K_l"],dx=problem.dV)
    
    # Change for divergence : IsochoricOperator = dot{J}
    operator_change_rate = rosaly_hydrogels.operators.ChangeRate(function = problem.kinematics.J, function_old = problem.kinematics.J_old, 
                                                                    test = problem.pl_subsol.dsubtest, dt= dolfin.Constant(steps[0]["dt_ini"]), 
                                                                    dx= problem.dV )
    
    operator_solid_stress = dolfin_mech.HyperElasticityOperator(U=problem.displacement_subsol.subfunc, U_test=problem.displacement_subsol.dsubtest, 
                                                                    kinematics=problem.kinematics, material_model=mat_params["model"], 
                                                                    material_parameters=mat_params["parameters"], measure=problem.dV, formulation="PK2")
    
    operator_liquid_stress = rosaly_hydrogels.operators.FluidStress(kinematics=problem.kinematics, function= problem.pl_subsol.subfunc, 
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

    if rank == 0:
        logger.info(f"Added residuals: {begin_t_neumann - begin_t:.2f} seconds.")

    # ------------------------- Fois ------------------------- #
    begin_t_foi = time.time()
    problem.set_foi_finite_elements_DG(degree=0)
    problem.set_foi_function_spaces()
    
    k_l_cur_expr      = (1.0 / problem.kinematics.J) * dolfin.dot(problem.kinematics.F, dolfin.dot(mat_params["flow"]["K_l"], problem.kinematics.F.T))
    e1 = dolfin.Constant((1.0, 0.0))

    k_l_curr_foi      = problem.add_foi(expr=k_l_cur_expr, fs=problem.mfoi_fs, name="K_l_curr", update_type="project")
    k_l_curr_norm_foi = problem.add_foi(expr=dolfin.inner(k_l_cur_expr,k_l_cur_expr), fs=problem.sfoi_fs, name="K_l_curr_norm", update_type="project")
    k_l_curr_xx_foi   = problem.add_foi(expr=dolfin.inner(e1, dolfin.dot(k_l_cur_expr, e1)), fs=problem.sfoi_fs, name="K_l_curr_xx", update_type="project")
    K_l_ref_foi       = problem.add_foi(expr=mat_params["flow"]["K_l"], fs=problem.mfoi_fs, name="K_l_ref", update_type="project")

    if rank == 0:
        logger.info(f"Added fois: {begin_t_foi - begin_t:.2f} seconds.")


    # ------------------------- Qois ------------------------- #
    begin_t_qoi = time.time()
    # 1. Grab the global mixed solution function
    safe_enable_extrapolation(problem.pl_subsol.subfunc)
    
    # Enable for projected Fields of Interest (FOIs)
    k_l_curr_norm_foi.func.set_allow_extrapolation(True)
    k_l_curr_xx_foi.func.set_allow_extrapolation(True)

    problem.add_qoi(
            name="pressure_right",
            expr=problem.pl_subsol.subfunc,
            point=[geometry_config.length, geometry_config.height/2],
            update_type="direct"
            )

    problem.add_qoi(
            name="Displacement",
            expr=problem.displacement_subsol.subfunc[0],
            point=[0, geometry_config.height/2],
            update_type="direct")

    problem.add_qoi(
            name="klxxds",
            expr= dolfin.inner(e1, dolfin.dot(k_l_cur_expr, e1))*problem.dS(geometry_config.markers['Right']),
            )
    
    problem.add_qoi(
            name="k_l_curr_bottom_norm",
            expr= k_l_curr_norm_foi.func,
            point=[geometry_config.length, geometry_config.height/2],
            update_type="direct")
    
    problem.add_qoi(
            name="k_l_curr_bottom_xx",
            expr= k_l_curr_xx_foi.func,
            point=[geometry_config.length, geometry_config.height/2],
            update_type="direct")

    if rank == 0:
        logger.info(f"Added qois: {begin_t_qoi - begin_t:.2f} seconds.")

    # ------------------------- Solver & Integrator ------------------------- #
    begin_t_solve=time.time()
    solver = dolfin_mech.NonlinearSolver(
    problem=problem,
    parameters={"sol_tol": solver_param["sol_tol"]*len(problem.subsols), "n_iter_max": solver_param["n_iter_max"]},
    relax_type="constant",
    write_iter=0)

    out_str = str(outputs_base_name)
    # xml_out_str = str(xml_outputs_base_name)
    integrator = dolfin_mech.TimeIntegrator(
        problem=problem,
        solver=solver,
        parameters=time_integrator_param,
        print_out=out_str,
        print_sta=out_str,
        write_qois=out_str+"-qois",
        write_sol=out_str,
        #write_vtus=out_str,
        #write_vtus_with_preserved_connectivity=True,
        # write_xmls=xml_out_str,
        )

    success = integrator.integrate()
    assert success, "Integration failed. Aborting."

    integrator.close()
    
    comm.Barrier()

    if rank == 0:
        logger.info(f"Ended prepare solving: {begin_t_solve - begin_t:.2f} seconds.")

    return success

#------------------------------------#
#              Main Script           #
#------------------------------------#
#
if __name__=="__main__":
    begin_t = time.time()

    #-------------------Environement-----------------#
    # Get MPI communicator and rank
    comm = dolfin.MPI.comm_world
    rank = dolfin.MPI.rank(comm)

    project_prefix = Path(".")

    mesh_folder    = project_prefix / "mesh"
    results_folder = project_prefix / "results"
    images_folder  = project_prefix / "images"

    for folder in [mesh_folder, results_folder, images_folder]:
        folder.mkdir(parents=True, exist_ok=True)

    outputs_base_name = results_folder / "consolidation_1D"
    # xml_outputs_base_name = results_folder / "xml" / "consolidation_1D"

    #------------------User inputs------------------#

    ########### Geometrical

    geometry_config = rosaly_hydrogels.mesh_geometries.rectangle.RectangularGeometry(
        length=1e-4, 
        height=1e-5,
    )

    mesh_options = rosaly_hydrogels.io.mesh.MeshOptions(
        min_size=geometry_config.length/50,
        max_size=geometry_config.length/50,
        generate_quads=False, # it is hard to load the quads. try forcing a "Transfinite" (structured grid) algorithm in Gmsh but triangles are recommended
        extra_opts={
            rosaly_hydrogels.io.GmshKeys.TERMINAL: 0,              # "General.Terminal"
            rosaly_hydrogels.io.GmshKeys.OPTIMIZE_NETGEN: 1,      # Legacy format
        }
    )

    ############ Material
    hydraulic_conductivity_scalar = 1.8e-15/1e-2 #[$m^2 Pa^{-1} s^{-1}$]

    # cf https://th0maslavigne.github.io/dolfin_mech_doc/_modules/dolfin_mech/Material.html#material_factory
    mat_params   = {"model":"Kirchhoff", "parameters":{"E":5e3, "nu":0.4}, # "Kirchhoff" ;"NeoHookean" ; "NH_bar"
                    "flow": {"K_l": fenics.as_tensor([[hydraulic_conductivity_scalar,0],[0,hydraulic_conductivity_scalar]])},
                    } 
    
    longitudinal_modulus = rosaly_hydrogels.materials.get_longitudinal_modulus_young_poisson(mat_params["parameters"]["E"], mat_params["parameters"]["nu"])
    if dolfin.MPI.rank(dolfin.MPI.comm_world) == 0:
        dolfin.info(f"M = {longitudinal_modulus:.4f}")
    cv = hydraulic_conductivity_scalar*longitudinal_modulus

    ############ BCs
    left_pressure = 100 #[Pa]

    ############ Initial condition
    initial_pressure = 0.0 #[Pa]
    # initial_pressure = left_pressure #[Pa]

    ############ FE Problem
    quadrature_degree = 4

    steps = [
        {"duration":15 , "dt_ini":15/300, "dt_min":15/300},  
        # {"duration":5 , "dt_ini":5/100, "dt_min":5/200},
                ]

    solver_param = {"sol_tol": [1e-10], "n_iter_max": 32}

    time_integrator_param = {"n_iter_for_accel": 4, "n_iter_for_decel": 16, "accel_coeff": 2, "decel_coeff": 2}

    #-----------------Mesh generation and loading-------------------#
    msh_file = None
    # considering we generate on 1 CPU (default gmsh)
    if rank == 0:
        generator = rosaly_hydrogels.mesh_geometries.rectangle.RectangleMeshGenerator(geometry_config, mesh_options, mesh_folder)
        msh_file = generator.generate(filename="rectangle_mesh")
        rosaly_hydrogels.io.convert_msh_to_xdmf(msh_file, prune_z=True)
    # Wait for Rank 0 to finish writing files to disk
    comm.Barrier()
    msh_file = comm.bcast(msh_file, root=0)
    xdmf_base_path = str(msh_file.parent / f"{msh_file.stem}")
    mesh, domains_mf, boundaries_mf, points_mf  = rosaly_hydrogels.io.mesh.load_mesh_data(xdmf_base_path, geometry_config.markers)
    stats = rosaly_hydrogels.io.mesh.get_element_size_stats_legacy(mesh)
    dolfin.info("-" * 30)
    dolfin.info(f"Mesh Statistics for: {msh_file.stem}")
    dolfin.info(f"Mean Element Size:   {stats['mean_h']:.4e}")
    dolfin.info(f"Std Dev Size:        {stats['std_dev_h']:.4e}")
    dolfin.info("-" * 30)

    logger.info(f"Mesh creation and loading completed in {time.time() - begin_t:.2f} seconds.")


    ############################################################################################
    
    begin_t_fem = time.time()

    success = run_consolidation_1D()

    end_t = time.time()
    t_hours = int((end_t-begin_t_fem)//3600)
    tmin = int(((end_t-begin_t_fem)%3600)//60)
    tsec = int(((end_t-begin_t_fem)%3600)%60)
    logger.info(f"FEM operated in {t_hours:.2f} h {tmin:.2f} min {tsec:.2f} seconds.")

    ###################################################
    ###################################################
    # Post processing needs to be cleaned still        
    t_list = None
    dat_file = str(outputs_base_name)+'-qois.dat'
    comm.Barrier()
    if rank == 0:
        if Path(dat_file).exists():
            df_dat = pandas.read_csv(dat_file, sep='\s+', skiprows=1, names=["t", "pressure_right", "Displacement", "klxxds", "k_l_curr_bottom_norm", "k_l_curr_bottom_xx"])
            t_list, pl_list, u_list = df_dat['t'].values, df_dat['pressure_right'].values, df_dat['Displacement'].values 
        else:
            logger.error(f"QoI file not found: {dat_file}")    
    comm.Barrier()
    t_list = comm.bcast(t_list, root=0)
    
    
    V_p = dolfin.FunctionSpace(mesh, "CG", 1)
        
    if rank == 0 :
        post_process.plot_p_vs_p_analytics(pl_list,t_list,str(images_folder)+'/'+'pressure_vs_time.png',geometry_config.length, [geometry_config.length, geometry_config.height/2],left_pressure,cv,0.0,200) 

        post_process.plot_data(u_list,t_list,["Axial displacement (m)","time (s)"],str(images_folder)+'/'+'displacement_vs_time.png')

        # not yet mpisafe
        l2_errors, times_plotted = post_process.compute_L2_error(V_p, t_list, geometry_config.length, left_pressure, cv , 0, 200, str(outputs_base_name), "liquid_pressure") 
    
        post_process.plot_data(l2_errors, times_plotted, ["L2 Error Norm (Pa) ; P_0 = 100 Pa", "Time (t)"],str(images_folder)+'/' + 'L2_error_vs_time.png')
        print(f"Success. Plot saved to {str(images_folder)+'/' + 'L2_error_vs_time.png'}")
        print(f"L2 error in pressure: (sqrt(int[(p-pex)**2]) : min: {numpy.min(l2_errors):.4e}, max: {numpy.max(l2_errors):.4e}, std: {numpy.std(l2_errors):.4e}")   
    
        # l2_errors, times_plotted = post_process.compute_L2_error_test(V_p, t_list, geometry_config.length, left_pressure, cv , 0, 200, str(outputs_base_name), "liquid_pressure") 
        # print(f"L2 error in pressure: (sqrt(int[(p-pex)**2]) : min: {numpy.min(l2_errors)}, max: {numpy.max(l2_errors)}, std: {numpy.std(l2_errors)}")      