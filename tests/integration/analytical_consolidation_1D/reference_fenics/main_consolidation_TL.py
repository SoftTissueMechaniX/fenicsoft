import os

import fenics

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
	det,
	diff,
	div,
	dot,
	dx,
	grad,
	inner,
	interpolate,
	inv,
	near,
	solve,
	split,
	sym,
	tr,
	variable,
)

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


# # Mass balance
# res_mass = (1.0 / dt) * div(u - u_n) * q_p * dx + (permeability / viscosity) * dot(grad(p), grad(q_p)) * dx

# # Momentum balance
# # Note: p_applied is used for the Neumann traction on the left
n = FacetNormal(mesh)
# res_mom = inner(sigma_eff(u), grad(q_u)) * dx - p * div(q_u) * dx + p_applied * dot(q_u, n) * ds

# F = res_mass + res_mom


class RightBoundary(SubDomain):
	def inside(self, x, on_boundary):
		return on_boundary and near(x[0], length)


class LeftBoundary(SubDomain):
	def inside(self, x, on_boundary):
		return on_boundary and near(x[0], 0)


# Initialize facets and mark the right side
facets = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
facets.set_all(0)
RightBoundary().mark(facets, 1)
LeftBoundary().mark(facets, 2)

# Define custom boundary measure
ds_custom = Measure("ds", domain=mesh, subdomain_data=facets)


def saint_venant_kirchoff(lmbda, mu, greenstrain):
	psi = (lmbda / 2) * tr(greenstrain) ** 2 + mu * inner(greenstrain, greenstrain)
	return diff(psi, greenstrain)


Ftransform = variable(Identity(2) + grad(u))
Jj = det(Ftransform)
Ftransform_n = variable(Identity(2) + grad(u_n))
Jjn = det(Ftransform_n)


permeability = fenics.as_tensor([[permeability, 0], [0, permeability]])

res_mass = inner(grad(q_p), dot((permeability / viscosity), grad(p))) * dx + ((Jj - Jjn) / dt) * q_p * dx

greenstrain = variable((Ftransform.T * Ftransform - Identity(2)) / 2)
dgreen_strain_test = derivative(greenstrain, u, q_u)

res_mom = -inner(p * Jj * inv(Ftransform.T * Ftransform), dgreen_strain_test) * dx
res_mom += inner(saint_venant_kirchoff(lambda_lame, mu_lame, greenstrain), dgreen_strain_test) * dx

traction = dot(-p_applied * n, inv(Ftransform))
res_neumann = -inner(traction, q_u) * Jj * ds_custom(2)

F = res_mass + res_mom + res_neumann

dsol = TrialFunction(W)
J = derivative(F, sol, dsol)

# ----------------------------------- #
#            Initial Conditions       #
# ----------------------------------- #
# Assign initial pressure
p_init = Expression("p_val", p_val=100.0, degree=0)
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

_p, _u = sol.split()
surface_area = assemble(1.0 * ds_custom(1))
total_p_right = assemble(_p * ds_custom(1))
total_u_left = assemble(_u.sub(0) * ds_custom(2))
avg_p_right = total_p_right / surface_area if surface_area > 0 else 0
avg_u_left = total_u_left / surface_area if surface_area > 0 else 0
if MPI.rank(MPI.comm_world) == 0:
	print(f"Time: {t:.4f}s | Avg Pressure (Right): {avg_p_right:.4f} | Avg disp (Left): {avg_u_left:.4e}")

# ----------------------------------- #
#            Time Loop                #
# ----------------------------------- #
while t < T_end:
	t += dt
	p_theo.t_val = t

	# Solve
	solve(
		F == 0,
		sol,
		bcs,
		J=J,
		solver_parameters={
			"newton_solver": {"relative_tolerance": 1e-14, "absolute_tolerance": 1e-14, "maximum_iterations": 20}
		},
	)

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
		total_u_left = assemble(_u.sub(0) * ds_custom(2))
		avg_p_right = total_p_right / surface_area if surface_area > 0 else 0
		avg_u_left = total_u_left / surface_area if surface_area > 0 else 0
		if MPI.rank(MPI.comm_world) == 0:
			print(f"Time: {t:.4f}s | Avg Pressure (Right): {avg_p_right:.4f} | Avg disp (Left): {avg_u_left:.4e}")
			# print(f"Step: {round(t/dt):<4} | Time: {t:.4f}s | Avg Pressure (Right): {avg_p_right:.4f} ")
			# print(f"L2 Error: {error_l2:.4e}")

print("Simulation Complete.")
