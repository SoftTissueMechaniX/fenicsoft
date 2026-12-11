#!/usr/bin/env python3
r"""Supplementary figure (new, 2026-12-11): shape of the three gels in a vertical section through their centre.

Section y = y_centre (plane xz) of the free disc, the hydrogel on pillars (stage A; the section runs between the
pillars of the left and right edges) and the held disc, in the order free - pillars - held, at the end of the
activation ramp (10 s), 2 min and 48 h after the activation, T_max = 80 kPa. Grey: reference section; colour: top and
bottom faces of the deformed gel (nodes within +-BAND of the section, averaged in bins of BIN along x). The
thickness is drawn EXAG times larger, as in the schematic of the configurations.

Printed: relative change of the half-width (in-plane extent of the section) and of the mean thickness over the
central half of the section, used in the text of the article.
Data: HDF5 files (cached in ``cache/section_<fmax>.npz``). Usage: ``python3 fig_section_profiles.py [--fmax 80]``.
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

CASES = (("free", "free disc"), ("pillars_A", "pillars (stage A)"), ("held", "held disc"))
TIMES = (("10 s", 10.0), ("2 min", 120.0), ("48 h", c.T48))
BAND, BIN, EXAG = 10e-6, 15e-6, 4.0


def build(fmax: int) -> Dict[str, c.Array]:
	"""Binned top and bottom faces of the section, reference and deformed, for every case and time."""
	out: Dict[str, c.Array] = {}
	for case, _ in CASES:
		r = c.Results(case, fmax)
		nodes = np.unique(r.cells[r.gel])
		p = r.points[nodes]
		z0, z1 = p[:, 2].min(), p[:, 2].max()
		near = np.abs(p[:, 1] - r.centre_xy[1]) <= BAND
		x_rel = p[:, 0] - r.centre_xy[0]
		edges = np.arange(x_rel[near].min(), x_rel[near].max() + BIN, BIN)
		for face, zf in (("top", z1), ("bot", z0)):
			sel = near & (np.abs(p[:, 2] - zf) < 1e-9)
			idx = np.clip(np.digitize(x_rel[sel], edges) - 1, 0, len(edges) - 2)
			cnt = np.bincount(idx, minlength=len(edges) - 1)
			ok = cnt > 0
			out[f"{case}_{face}_ref"] = np.column_stack(
				[np.bincount(idx, x_rel[sel], len(edges) - 1)[ok] / cnt[ok], np.full(ok.sum(), zf)]
			)
			for k, (_, t) in enumerate(TIMES):
				u = r.field("displacement_si", r.frame(t))[nodes][sel]
				xd = (np.bincount(idx, x_rel[sel] + u[:, 0], len(edges) - 1)[ok]) / cnt[ok]
				zd = (np.bincount(idx, zf + u[:, 2], len(edges) - 1)[ok]) / cnt[ok]
				out[f"{case}_{face}_{k}"] = np.column_stack([xd, zd])
	return out


def metrics(data: Dict[str, c.Array], case: str, k: int):
	"""Relative change of the half-width and of the mean thickness over the central half of the section."""
	tr, br = data[f"{case}_top_ref"], data[f"{case}_bot_ref"]
	td, bd = data[f"{case}_top_{k}"], data[f"{case}_bot_{k}"]
	half0 = 0.5 * (tr[:, 0].max() - tr[:, 0].min())
	half = 0.5 * (max(td[:, 0].max(), bd[:, 0].max()) - min(td[:, 0].min(), bd[:, 0].min()))
	h0 = tr[0, 1] - br[0, 1]
	central = lambda a: np.abs(a[:, 0]) <= 0.5 * half0  # noqa: E731
	h = td[central(td), 1].mean() - bd[central(bd), 1].mean()
	return half / half0 - 1.0, h / h0 - 1.0


def main(fmax: int) -> None:
	"""Draw the vertical sections of the three gels (``out/fig_section_profiles``).

	Args:
	    fmax: Level (kPa).
	"""
	data = c.cached(f"section_{fmax:03d}", lambda: build(fmax))
	fig, axes = plt.subplots(
		len(TIMES), len(CASES), figsize=(7.0, 4.6), sharey=True, gridspec_kw={"hspace": 0.75, "wspace": 0.12}
	)
	for j, (case, title) in enumerate(CASES):
		color = c.CASE_COLORS["pillars" if case.startswith("pillars") else case]
		for k, (label, _) in enumerate(TIMES):
			ax = axes[k, j]
			for face in ("top", "bot"):
				ref, dfm = data[f"{case}_{face}_ref"], data[f"{case}_{face}_{k}"]
				ax.plot(ref[:, 0] * 1e6, EXAG * ref[:, 1] * 1e6, color=c.GRID, lw=1.0)
				ax.plot(dfm[:, 0] * 1e6, EXAG * dfm[:, 1] * 1e6, color=color, lw=1.1)
			dw, dh = metrics(data, case, k)
			print(f"{case:10s} {label:6s} half-width {100 * dw:+.1f} %  thickness (central half) {100 * dh:+.1f} %")
			ax.set_title(
				rf"{title}, {label}" + "\n" + rf"width {100 * dw:+.0f} %, thickness {100 * dh:+.0f} % (central half)",
				fontsize=6.2,
				loc="left",
			)
			ax.set_xlim(-500, 500)
			ax.set_ylim(-EXAG * 35, EXAG * 62)
			ax.set_yticks([-EXAG * 25, 0, EXAG * 50])
			ax.set_yticklabels(["-25", "0", "50"])
			if j == 0:
				ax.set_ylabel(r"$z$ ($\mu$m)")
			if k == len(TIMES) - 1:
				ax.set_xlabel(r"$x - x_{\mathrm{centre}}$ ($\mu$m)")
	fig.text(
		0.5,
		0.985,
		rf"vertical section through the centre (plane $xz$), thickness $\times{EXAG:g}$, "
		rf"$T_{{\max}}={fmax}$ kPa; grey: reference",
		ha="center",
		fontsize=6.5,
		color=c.MUTED,
	)
	c.save(fig, "fig_section_profiles")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--fmax", type=int, default=c.FMAX_REF)
	parser.add_argument("--refresh", action="store_true")
	main(parser.parse_args().fmax)
