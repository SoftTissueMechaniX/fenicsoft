#!/usr/bin/env python3
r"""Table: mesh statistics of the three configurations (Gmsh tetrahedral meshes), written as a LaTeX table.

For each mesh: numbers of vertices and tetrahedra (whole mesh and gel), element size h of the gel, taken as the edge
of the regular tetrahedron of the same volume, h = (6 sqrt(2) V)^(1/3) (mean, 5th and 95th percentiles), mean edge
length, and the numbers of unknowns of the monolithic problem: P2 displacement (3 per vertex and per edge), P1 pressure
on the whole mesh, P1 cell fraction and collagen fraction, P0 angles and CE strain (3 per element).
The free and held discs share one mesh.

Output: ``out/table_mesh.tex`` (and printed). Usage: ``python3 table_mesh.py``.
"""

import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # folder holding mostert2026_constraints/
from mostert2026_constraints.figures import common as c  # noqa: E402

CASES = (("free", "discs (free and held)"), ("pillars_A", "microtissue, stage A"), ("pillars_B", "core patch, stage B"))


def stats(case: str) -> Dict[str, float]:
	"""Mesh statistics of ``case`` at ``FMAX_REF``: vertices, tetrahedra, gel element size, unknowns.

	Args:
	    case: Key of ``common.RUNS``.

	Returns:
	    Name -> value.
	"""
	r = c.Results(case, c.FMAX_REF)
	cells, pts = r.cells, r.points
	gel = r.gel
	h = (6 * np.sqrt(2) * r.volumes[gel]) ** (1 / 3) * 1e6
	local = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
	edges = np.unique(np.sort(cells[:, local].reshape(-1, 2), axis=1), axis=0)
	gel_edges = np.unique(np.sort(cells[gel][:, local].reshape(-1, 2), axis=1), axis=0)
	gel_len = np.linalg.norm(pts[gel_edges[:, 0]] - pts[gel_edges[:, 1]], axis=1) * 1e6
	nv, ne, nc = len(pts), len(edges), len(cells)
	dofs = 3 * (nv + ne) + nv + 2 * nv + 3 * nc
	return dict(
		nv=nv,
		nc=nc,
		ngel=int(gel.sum()),
		h_mean=h.mean(),
		h5=np.percentile(h, 5),
		h95=np.percentile(h, 95),
		edge=gel_len.mean(),
		dofs=dofs,
	)


def main():
	"""Print the statistics and write the LaTeX table ``out/table_mesh.tex``."""
	rows = []
	for case, label in CASES:
		s = stats(case)
		print(label, s)
		rows.append(
			f"{label} & \\num{{{s['nv']}}} & \\num{{{s['nc']}}} & \\num{{{s['ngel']}}} & "
			f"{s['h_mean']:.1f} [{s['h5']:.1f}, {s['h95']:.1f}] & {s['edge']:.1f} & \\num{{{s['dofs']}}} \\\\"
		)
	tex = (
		r"""\begin{table}[htbp]
\centering
\small
\caption{Meshes (Gmsh, linear tetrahedra). $h$: size of the gel elements, edge of the regular tetrahedron of the same
volume, mean and [5th, 95th] percentiles; edge: mean edge length in the gel. Unknowns: $P_2$ displacement, $P_1$
pressure, cell and collagen fractions, $P_0$ angles and contractile strain.}
\label{tab:mesh}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Mesh & vertices & tetrahedra & in the gel & $h$ ($\mu$m) & edge ($\mu$m) & unknowns \\
\midrule
"""
		+ "\n".join(rows)
		+ r"""
\bottomrule
\end{tabular}
\end{table}
"""
	)
	(c.OUT / "table_mesh.tex").write_text(tex)
	print(tex)


if __name__ == "__main__":
	main()
