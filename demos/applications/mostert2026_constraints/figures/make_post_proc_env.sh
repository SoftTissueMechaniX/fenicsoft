#!/bin/bash
# Post-processing of the sweep in a dedicated Python virtual environment:
#   1. create figures/.venv if missing, activate it and install the plotting packages;
#   2. summary table of the sweep (../collect_sweep.py -> $SWEEP_DIR/sweep_summary.csv|png);
#   3. every article figure and the TikZ schematics (make_all.sh -> out/, tikz/*.pdf);
#   4. deactivate the environment.
# Usage (from anywhere):
#   SWEEP_DIR=/path/to/sweep ./make_post_proc_env.sh            (default sweep folder: ../outputs_sweep)
#   REFRESH=1 SWEEP_DIR=/path/to/sweep ./make_post_proc_env.sh  (rebuild the cached HDF5 extracts)
#   PYTHON=python3.12 ./make_post_proc_env.sh                   (interpreter used to create the environment)
# Needs pdflatex (TikZ) and, without a display, xvfb-run for the PyVista views.
set -e
cd "$(dirname "$0")"
VENV=.venv
PACKAGES=(numpy matplotlib h5py scipy openpyxl pyvista)
export SWEEP_DIR="${SWEEP_DIR:-$(cd .. && pwd)/outputs_sweep}"
[ -d "${SWEEP_DIR}" ] || { echo "Error: sweep folder ${SWEEP_DIR} not found (set SWEEP_DIR)."; exit 1; }

if [ ! -x "${VENV}/bin/python" ]; then
	echo "== creating ${VENV}"
	"${PYTHON:-python3}" -m venv "${VENV}"
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
python -m pip install --quiet --upgrade pip
python -m pip install --quiet "${PACKAGES[@]}"

status=0
echo "== collect_sweep.py (${SWEEP_DIR})"
python ../collect_sweep.py || status=$?
echo "== make_all.sh"
./make_all.sh || status=$?
deactivate
exit "${status}"
