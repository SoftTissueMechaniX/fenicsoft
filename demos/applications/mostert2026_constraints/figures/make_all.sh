#!/bin/bash
# Build every figure of the article from the sweep case folders (launch_sweep.sh), and the TikZ schematics.
#   SWEEP_DIR=/path/to/sweep ./make_all.sh       all figures (default sweep folder: ../outputs_sweep)
#   REFRESH=1 ./make_all.sh                      rebuild the cached HDF5 extracts (cache/*.npz)
#   MOSTERT_XLSX=/path/to/MOESM4.xlsx            other copy of the Mostert et al. 2026 data (default resources/)
# Figures: out/<name>.pdf|png (and out/table_mesh.tex); schematics: tikz/<name>.pdf (pdflatex) and their SVG copies
# docs/src/_static/resources/mostert2026_constraints_<name>.svg (pdftocairo) for the documentation.
# 3D views (PyVista) are rendered off screen: without a display they run under xvfb-run when available.
set -e
cd "$(dirname "$0")"
FLAG=""; [ "${REFRESH:-0}" = "1" ] && FLAG="--refresh"
for script in fig_cell_law.py fig_fmax_sweep.py fig_three_cases.py fig_orientation_sphere.py fig_fibre_maps.py \
	fig_pillar_fields.py fig_ai_mostert.py fig_pressure_profiles.py fig_free_equilibrium.py fig_appendix_fields.py \
	table_mesh.py fig_anisotropy_sweep.py fig_disc_profiles.py \
	fig_hill_laws.py fig_fmax_sweep_v2.py fig_three_cases_split.py fig_orientation_sphere_roi.py fig_fibre_maps_v2.py \
	fig_free_plateau_width.py fig_section_profiles.py; do
	echo "== ${script}"
	if { [ "${script}" = fig_appendix_fields.py ] || [ "${script}" = fig_fibre_maps.py ]; } \
		&& [ -z "${DISPLAY:-}" ] && command -v xvfb-run >/dev/null; then
		xvfb-run -a python3 "${script}" ${FLAG}
	else
		python3 "${script}" ${FLAG}
	fi
done
BUILD="$(mktemp -d)"
DOCS_RESOURCES=../../../../docs/src/_static/resources  # SVG copies shown in the documentation
for tex in tikz/bcs_all tikz/bcs_free_disc tikz/bcs_held_disc tikz/bcs_pillars; do
	echo "== ${tex}.tex"
	name="$(basename "${tex}")"
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory "${BUILD}" "${tex}.tex" > /dev/null
	cp "${BUILD}/${name}.pdf" "${tex}.pdf"
	if [ -d "${DOCS_RESOURCES}" ] && command -v pdftocairo >/dev/null; then
		pdftocairo -svg "${BUILD}/${name}.pdf" "${DOCS_RESOURCES}/mostert2026_constraints_${name}.svg"
	fi
done
rm -rf "${BUILD}"
echo "figures in $(pwd)/out/, schematics in $(pwd)/tikz/ (copy them into the article yourself)"
