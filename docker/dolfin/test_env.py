"""little script to test installation."""

import importlib

import nlopt
import numpy
import scipy

try:
	import dolfin_mech

	print(f"✅ dolfin_mech: version {dolfin_mech.__version__} loaded")
except ImportError:
	print("❌ dolfin_mech: Not installed")
except Exception as e:
	print(f"⚠️ dolfin_mech: Error during load ({type(e).__name__})")

packages = {
	"dolfin": "FEniCS",
	"statsmodels": "Statsmodels",
	"imageio": "ImageIO",
	"trimesh": "Trimesh",
	"rtree": "Rtree",
	"nlopt": "NLopt",
	"pytz": "Pytz",
	"skopt": "Scikit-Optimize",
	"scipy": "Scipy",
	"numpy": "Numpy",
	"dolfin_mech": "Dolfin Mech",
}

print(f"{'Name':<15} | {'Module':<15} | {'Version':<15} | {'Status':<10}")
print("-" * 45)

for mod_name, label in packages.items():
	try:
		# Import dynamique
		lib = importlib.import_module(mod_name)

		# Tentative de récupération de la version
		version = "N/A"
		try:
			# Check for __version__ attribute first
			if hasattr(lib, "__version__"):
				version = lib.__version__
			else:
				version = importlib.metadata.version(mod_name)
		except importlib.metadata.PackageNotFoundError:
			version = "Not in Metadata"
		except Exception as e:
			version = f"Err: {type(e).__name__}"

		print(f"{label:<15} | {mod_name:<15} | {str(version):<15} | ✅ OK")
	except ImportError:
		print(f"{label:<15} | {mod_name:<15} | {'':<15} | ❌ Erreur")

# Test rapide de NLopt (souvent le plus fragile)
try:
	import nlopt

	opt = nlopt.opt(nlopt.LD_MMA, 2)
	print("\nTest NLopt: Succès (Objet initialisé)")
except Exception as e:
	print(f"\nTest NLopt: Échec ({e})")

# Test de l'interface
opt = nlopt.opt(nlopt.LN_COBYLA, 1)
opt.set_min_objective(lambda x, grad: x[0] ** 2)
opt.set_xtol_rel(1e-4)
x = opt.optimize([5.0])
print(f"Résultat optimisation (doit être proche de 0) : {x[0]:.6f}")


# Définition d'un problème simple : min x^2 sous contrainte x >= 2
def myfunc(x, grad):
	"""x^2 gradient."""
	if grad.size > 0:
		grad[0] = 2.0 * x[0]
	return x[0] ** 2


# Utilisation de l'algorithme LD_MMA (Gradient-based local)
opt = nlopt.opt(nlopt.LD_MMA, 1)
opt.set_min_objective(myfunc)
opt.set_lower_bounds([2.0])
opt.set_xtol_rel(1e-4)

x = opt.optimize([10.0])
minf = opt.last_optimum_value()

print(f"\nRésultat optimal: x = {x[0]:.2f}")
print(f"Valeur de la fonction: {minf:.2f}")
print("Test réussi ✅" if numpy.isclose(x[0], 2.0) else "Erreur dans l'optimisation ❌")

try:
	# Test de cohérence : une simple décomposition SVD
	A = numpy.random.rand(5, 5)
	scipy.linalg.svd(A)
	print("✅ SciPy/NumPy linkage: OK")
except Exception as e:
	print(f"❌ SciPy linkage error: {e}")
