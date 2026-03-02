#  python3 -c "from dolfin import list_linear_solver_methods; list_linear_solver_methods()"
# Solver method  |  Description                                                 
# ------------------------------------------------------------------------------
# bicgstab       |  Biconjugate gradient stabilized method                      
# cg             |  Conjugate gradient method                                   
# default        |  default linear solver                                       
# gmres          |  Generalized minimal residual method                         
# minres         |  Minimal residual method                                     
# mumps          |  MUMPS (MUltifrontal Massively Parallel Sparse direct Solver)
# petsc          |  PETSc built in LU solver                                    
# richardson     |  Richardson method                                           
# superlu        |  SuperLU                                                     
# superlu_dist   |  Parallel SuperLU                                            
# tfqmr          |  Transpose-free quasi-minimal residual method                
# umfpack        |  UMFPACK (Unsymmetric MultiFrontal sparse LU factorization)  
import os
import petsc4py
import numpy
# ----------------------------------- #
#         Analytical Helper           #
# ----------------------------------- #
import terzaghi_analytics
from dolfin import (
        MPI,
        Constant,
        DirichletBC,
        Expression,
        FacetNormal,
        File,
        FiniteElement,
        Function,
        FunctionSpace,
        Identity,
        Measure,
        MeshFunction,
        MixedElement,
        Point,
        RectangleMesh,
        SubDomain,
        TestFunctions,
        TrialFunction,
        UserExpression,
        VectorElement,
        VectorFunctionSpace,
        assemble,
        assign,
        derivative,
        div,
        dot,
        ds,
        dx,
        grad,
        inner,
        interpolate,
        near,
        solve,
        split,
        sym,
)

if MPI.rank(MPI.comm_world) == 0:
    print("--- DEBUG ENVIRONNEMENT ---")
    print(f"NumPy version: {numpy.__version__}")
    print(f"PETSc version: {petsc4py.__version__}")
    # Vérifie si MUMPS est disponible sur cette installation PETSc
    # from petsc4py import PETSc
    # pc = PETSc.PC().create()
    # print(f"MUMPS disponible: {pc.setType('mumps') is None}")
    # print("---------------------------")

# ----------------------------------- #
#         Parameters & Setup          #
# ----------------------------------- #
# Geometry
length = 1e-4
height = 1e-5

# Material
permeability = 1.8e-15
viscosity = 1e-2
young = 5000
poisson = 0.4

# Lame constants
lambda_lame = (young * poisson) / ((1 + poisson) * (1 - 2 * poisson))
mu_lame = young / (2 * (1 + poisson))

# Time
t_init = 0.0
T_end = 15.0
dt = 15 / 300
t = t_init

# ----------------------------------- #
#         Mesh & Function Spaces      #
# ----------------------------------- #
# Generate a simple rectangle mesh directly in Legacy
mesh = RectangleMesh(Point(0, 0), Point(length, height), 50, 5)
gdim = mesh.geometry().dim()

# Define Mixed Element (P1 Pressure, P2 Displacement)
P1 = FiniteElement("P", mesh.ufl_cell(), 1)
P2 = VectorElement("P", mesh.ufl_cell(), 2)
element = MixedElement([P1, P2])
W = FunctionSpace(mesh, element)

# Function Spaces for projection/export
V_u = VectorFunctionSpace(mesh, "P", 1)
V_p = FunctionSpace(mesh, "P", 1)

# Unknowns
sol = Function(W)
sol_n = Function(W)
(p, u) = split(sol)
(p_n, u_n) = split(sol_n)
(q_p, q_u) = TestFunctions(W)


# ----------------------------------- #
#         Boundary Conditions         #
# ----------------------------------- #
# Markers
# Left: x=0, Right: x=L, Bottom: y=0, Top: y=H
def left(x, on_boundary):
        return on_boundary and near(x[0], 0)


def right(x, on_boundary):
        return on_boundary and near(x[0], length)


def bottom(x, on_boundary):
        return on_boundary and near(x[1], 0)


def top(x, on_boundary):
        return on_boundary and near(x[1], height)


# BCs
p_applied = Constant(100.0)
bc_u_bottom = DirichletBC(W.sub(1).sub(1), Constant(0.0), bottom)
bc_u_right = DirichletBC(W.sub(1), Constant((0.0, 0.0)), right)
bc_u_top = DirichletBC(W.sub(1).sub(1), Constant(0.0), top)
bc_p_left = DirichletBC(W.sub(0), Constant(0.0), left)

bcs = [bc_u_bottom, bc_u_right, bc_u_top, bc_p_left]


# ----------------------------------- #
#            Variational Form         #
# ----------------------------------- #
def sigma_eff(u):
        epsilon = sym(grad(u))
        return lambda_lame * div(u) * Identity(gdim) + 2 * mu_lame * epsilon


# Mass balance
res_mass = (1.0 / dt) * div(u - u_n) * q_p * dx + (permeability / viscosity) * dot(grad(p), grad(q_p)) * dx

# Momentum balance
# Note: p_applied is used for the Neumann traction on the left
n = FacetNormal(mesh)
res_mom = inner(sigma_eff(u), grad(q_u)) * dx - p * div(q_u) * dx + p_applied * dot(q_u, n) * ds

F = res_mass + res_mom

# ----------------------------------- #
#            Initial Conditions       #
# ----------------------------------- #
# Assign initial pressure
p_init = Expression("p_val", p_val=200.0, degree=0)
assign(sol.sub(0), interpolate(p_init, W.sub(0).collapse()))
sol_n.assign(sol)

# ----------------------------------- #
#               Solver                #
# ----------------------------------- #
if not os.path.exists("outputs"):
        os.makedirs("outputs")

file_p = File("outputs/pressure.pvd")
file_u = File("outputs/displacement.pvd")


# For L2 Error, we need to wrap the analytical function in an Expression
class TerzaghiExpression(UserExpression):
        def __init__(self, t_val, **kwargs):
                super().__init__(**kwargs)
                self.t_val = t_val

        def eval(self, value, x):
                mat_list = [young, poisson, permeability, viscosity]
                dims = {"Length": length, "Height": height}
                # Use the internal t_val that we update in the loop
                value[0] = terzaghi_analytics.analytical_pressure_terzaghi(x, 100.0, [self.t_val, 0.0], mat_list, dims, 1000)

        def value_shape(self):
                return ()


p_theo = TerzaghiExpression(t_val=t, degree=4)


class RightBoundary(SubDomain):
        def inside(self, x, on_boundary):
                return on_boundary and near(x[0], length)


# Initialize facets and mark the right side
facets = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
facets.set_all(0)
RightBoundary().mark(facets, 1)

# Define custom boundary measure
ds_custom = Measure("ds", domain=mesh, subdomain_data=facets)
dsol = TrialFunction(W)
J = derivative(F, sol, dsol)

_p, _u = sol.split()
surface_area = assemble(1.0 * ds_custom(1))
total_p_right = assemble(_p * ds_custom(1))
avg_p_right = total_p_right / surface_area if surface_area > 0 else 0
if MPI.rank(MPI.comm_world) == 0:
        print(f"Time: {t:.4f}s | Avg Pressure (Right): {avg_p_right:.4f}")

# ----------------------------------- #
#            Time Loop                #
# ----------------------------------- #
from dolfin import as_backend_type
# Assemblage de la matrice Jacobienne pour analyse
A = assemble(J)
for bc in bcs:
    bc.apply(A)

# Calcul rapide de la norme (donne une idée de l'échelle des valeurs)
if MPI.rank(MPI.comm_world) == 0:
    print(f"Norme de la matrice A: {A.norm('frobenius'):.4e}")

while t < T_end:
        t += dt
        p_theo.t_val = t

        # Solve
        try:
                solve(
                F == 0,
                sol,
                bcs,
                J=J,
                solver_parameters={
                "newton_solver": {
                "relative_tolerance": 1e-10, # Relâché de 1e-14 à 1e-10
                "absolute_tolerance": 1e-10,
                "maximum_iterations": 25,
                "report": True,              # Affiche l'historique de convergence
                "error_on_nonconvergence": False, # Permet de voir où ça s'arrête
                "linear_solver": "mumps"     # Solveur direct robuste
                }
                # test sequentiel
                #### export HWLOC_HIDE_ERRORS=1
				#### export OMPI_MCA_pml=ob1
				#### export OMPI_MCA_btl=self,vader
				#### python3 debug_main_consolidation_legacy.py
                # "newton_solver": {
				# 	"linear_solver": "umfpack", # Ou "superlu"
				# 	"relative_tolerance": 1e-10, 
				# 	"absolute_tolerance": 1e-10,
				# 	"report": True
				# }
                # "newton_solver": {
                # "relative_tolerance": 1e-8, # Relâché de 1e-14 à 1e-10
                # "absolute_tolerance": 1e-8,
                # "maximum_iterations": 25,
                # "report": True,              # Affiche l'historique de convergence
                # "error_on_nonconvergence": False, # Permet de voir où ça s'arrête
                # "linear_solver": "lu"     # Solveur direct robuste
                # }
                },
                )
        except:
                exit()

        # Update previous
        sol_n.assign(sol)

        # Post-process
        _p, _u = sol.split()

        if round(t / dt) % 1 == 0:
                _p.rename("Pressure", "pressure")
                _u.rename("Displacement", "u")
                file_p << (_p, t)
                file_u << (_u, t)

                # Calculate L2 Error
                # error_l2 = errornorm(p_theo, _p, "L2")
                surface_area = assemble(1.0 * ds_custom(1))
                total_p_right = assemble(_p * ds_custom(1))
                avg_p_right = total_p_right / surface_area if surface_area > 0 else 0
                if MPI.rank(MPI.comm_world) == 0:
                        print(f"Time: {t:.4f}s | Avg Pressure (Right): {avg_p_right:.4f}")
                        # print(f"Step: {round(t/dt):<4} | Time: {t:.4f}s | Avg Pressure (Right): {avg_p_right:.4f} ")
                        # print(f"L2 Error: {error_l2:.4e}")

print("Simulation Complete.")