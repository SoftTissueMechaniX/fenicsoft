#!/usr/bin/env python3
r"""Figure: why the cells of the free disc drift towards the thickness, and those of the held disc do not.

* (a) Order parameter :math:`S_z` of the current directions vs the height :math:`z/H`, in 10 layers through the
  thickness, for the free disc (solid, several times) and the held disc (dashed, 96 h). Elements of the whole disc.
* (b) How well the cells follow the direction of largest stretch:
  :math:`\langle(\mathbf f\cdot\mathbf e_{max})^2\rangle` vs time, where :math:`\mathbf e_{max}` is the
  eigenvector of the largest eigenvalue of :math:`\mathbf C = \mathbf F^T\mathbf F` in each element
  (:math:`\mathbf F` computed on each tetrahedron from the nodal displacement, linear interpolation). 1/3 for
  directions unrelated to :math:`\mathbf e_{max}`, 1 when every cell lies along it. Also shown: the fraction of
  elements whose cells are within 13 deg of the thickness (:math:`|f_z| > 0.975`; 2.5 % for an isotropic set).

Data: HDF5 files of the two discs (cached in ``cache/disc_profiles_<fmax>.npz``).
Usage: ``python3 fig_disc_profiles.py [--fmax 80]``.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

c.setup_style()
import matplotlib.pyplot as plt  # noqa: E402

TIMES = (0.0, 120.0, 3600.0, 6 * 3600.0, 24 * 3600.0, c.T48, 2 * c.T48)
NLAYER = 10


def build(fmax: int) -> Dict[str, c.Array]:
	"""Profiles through the thickness of S_z and of the alignment with the largest stretch, free and held disc.

	Args:
	    fmax: Level (kPa).

	Returns:
	    Arrays per case and frame (cached).
	"""
	out = {}
	for case in ("free", "held"):
		r = c.Results(case, fmax)
		z = r.centroids[:, 2]
		layer = np.minimum((z / z.max() * NLAYER).astype(int), NLAYER - 1)
		w = r.volumes
		prof, follow, vert, times = [], [], [], []
		for t in TIMES:
			i = r.frame(t)
			f = c.unit(r.field("fibre_current", i))
			def_grad = r.deformation_gradient(i)
			cauchy_green = np.einsum("eki,ekj->eij", def_grad, def_grad)
			_, v = np.linalg.eigh(cauchy_green)
			# current direction of largest stretch: F e_max / |F e_max| (compare with the current f)
			e = c.unit(np.einsum("eij,ej->ei", def_grad, v[:, :, -1]))
			follow.append(c.weighted_mean(np.einsum("ei,ei->e", f, e) ** 2, w))
			vert.append(c.weighted_mean((np.abs(f[:, 2]) > 0.975).astype(float), w))
			prof.append([c.order_parameters(f[layer == k], w[layer == k])[2] for k in range(NLAYER)])
			times.append(r.times[i])
		out[f"{case}_prof"], out[f"{case}_follow"] = np.array(prof), np.array(follow)
		out[f"{case}_vert"], out[f"{case}_t"] = np.array(vert), np.array(times)
	return out


def main(fmax: int) -> None:
	"""Draw the disc profiles (``out/fig_disc_profiles``).

	Args:
	    fmax: Level (kPa).
	"""
	d = c.cached(f"disc_profiles_{fmax:03d}", lambda: build(fmax))
	zc = (np.arange(NLAYER) + 0.5) / NLAYER
	fig, (a, b) = plt.subplots(1, 2, figsize=(6.0, 2.5), gridspec_kw={"wspace": 0.45})
	shades = plt.get_cmap("Oranges")
	labels = ("0", "2 min", "1 h", "6 h", "24 h", "48 h", "96 h")
	for k in range(1, len(TIMES)):
		a.plot(d["free_prof"][k], zc, color=shades(0.3 + 0.7 * k / len(TIMES)), lw=1.0, label=f"free, {labels[k]}")
	a.plot(d["held_prof"][-1], zc, color=c.CASE_COLORS["held"], ls=(0, (3, 1.5)), label="held, 96 h")
	a.axvline(0, color=c.GRID, lw=0.6, zorder=0)
	a.set_xlim(-0.5, 0.15)
	a.set_ylim(0, 1)
	a.set_xlabel(r"$S_z$ in the layer")
	a.set_ylabel(r"height $z/H$")
	a.legend(loc="center left", fontsize=5.5)
	c.panel_label(a, "a")
	h = 3600.0
	for case in ("free", "held"):
		t = np.maximum(d[f"{case}_t"], 1.0) / h
		b.plot(
			t,
			d[f"{case}_follow"],
			"o-",
			ms=3,
			color=c.CASE_COLORS[case],
			label=rf"{c.CASE_LABELS[case]}: "
			r"$\langle(f\cdot e_{\max})^2\rangle$",
		)
		b.plot(
			t,
			d[f"{case}_vert"] * 10,
			"s:",
			ms=3,
			mfc="white",
			color=c.CASE_COLORS[case],
			label=rf"{c.CASE_LABELS[case]}: fraction near $z$ ($\times10$)",
		)
	b.axhline(1 / 3, color=c.MUTED, lw=0.6, ls=(0, (1, 1.5)))
	b.text(1.2e-3, 1 / 3 + 0.01, "1/3", color=c.MUTED, fontsize=6, va="bottom")
	b.set_xscale("log")
	b.set_xlim(2e-4, 120)
	b.set_ylim(0, 1)
	b.set_xticks([1 / 3600, 1 / 30, 1, 6, 48])
	b.set_xticklabels(["1 s", "2 min", "1 h", "6 h", "48 h"])
	b.set_xlabel("time since the activation")
	b.legend(loc="upper left", fontsize=5.3)
	c.panel_label(b, "b")
	c.save(fig, "fig_disc_profiles")
	for case in ("free", "held"):
		print(case, "follow", np.round(d[f"{case}_follow"], 3), "near-z", np.round(d[f"{case}_vert"], 3))
		print(case, "Sz layers 96h", np.round(d[f"{case}_prof"][-1], 3))


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
