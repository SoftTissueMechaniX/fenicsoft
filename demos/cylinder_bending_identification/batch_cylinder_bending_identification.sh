#!/bin/bash
#
# Identification of (E, nu) of the bending cylinder in Docker (asimov): one container runs the serial NLopt driver
# (main.py), which launches every simulation as `mpirun -n NP python3 -m fenicsoft.optimisation <run_dir>` (worker:
# cylinder_worker.py) inside the same container.
#
# Image: fenicsoft (docker/fenicsoft/Dockerfile): fenicsoft, restructured dolfin_mech and nlopt installed.
# Only this folder is mounted (on /app): the demo imports its own modules (analytical, inputs) from its folder, so it
# can be a copy anywhere. Each run writes to outputs/<RUN_NAME>/ (refused if it exists: runs never overwrite each
# other), with its logs in outputs/<RUN_NAME>/logs/ (stdout.log holds the run settings block and the SI summary;
# run_settings.json and identification.json are next to them).
#
# Environment (all optional):
#   NP=16               MPI ranks of each simulation (also the container --cpus)
#   RUN_NAME=<date>     output sub-folder and container suffix (default run_YYYYmmdd_HHMMSS)
#   REQ_MEM_GB=32       container memory
#   SHM_SIZE=8g         container shared memory (MPI)
#   TIME_LIMIT=24h      wall-clock limit of the whole identification (`timeout`)
#   IMAGE_NAME=fenicsoft:latest
#   DIJITSO_VOLUME=fenicsoft-dijitso-cache-<user>   JIT-compiled forms kept across runs
#   FENICSOFT_DIR=<fenicsoft clone>: its src/ is mounted and put first on PYTHONPATH (a branch, without rebuilding
#                       the image)
# Arguments: passed to main.py after --np and --output (e.g. --algorithm GN_CRS2_LM --population 20 --seed 1).
#
# Usage (from this folder):
#   nohup ./batch_cylinder_bending_identification.sh > batch_cylinder_bending.log 2>&1 &
#   NP=8 RUN_NAME=crs2 nohup ./batch_cylinder_bending_identification.sh --algorithm GN_CRS2_LM --population 20 \
#       --max-evaluations 300 > batch_crs2.log 2>&1 &

set -eo pipefail

NP="${NP:-16}"
RUN_NAME="${RUN_NAME:-run_$(date +%Y%m%d_%H%M%S)}"
REQ_MEM_GB="${REQ_MEM_GB:-32}"
SHM_SIZE="${SHM_SIZE:-8g}"
TIME_LIMIT="${TIME_LIMIT:-24h}"
IMAGE_NAME="${IMAGE_NAME:-fenicsoft:latest}"
DIJITSO_VOLUME="${DIJITSO_VOLUME:-fenicsoft-dijitso-cache-$(id -un)}"
JOB_NAME="cylinder_bending_id_${RUN_NAME}"

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR=/app
OUTPUT_DIR="outputs/${RUN_NAME}"
LOG_DIR="${OUTPUT_DIR}/logs"

if [ -e "${DEMO_DIR}/${OUTPUT_DIR}" ]; then
    echo "Error: ${DEMO_DIR}/${OUTPUT_DIR} exists: choose another RUN_NAME."
    exit 1
fi

SRC_MOUNT=()
if [ -n "${FENICSOFT_DIR:-}" ]; then
    FENICSOFT_DIR="$(cd "${FENICSOFT_DIR}" && pwd)"
    [ -d "${FENICSOFT_DIR}/src/fenicsoft" ] || { echo "Error: no src/fenicsoft in ${FENICSOFT_DIR}."; exit 1; }
    SRC_MOUNT=(--mount "type=bind,src=${FENICSOFT_DIR}/src,dst=/opt/fenicsoft_src,readonly"
        -e PYTHONPATH=/opt/fenicsoft_src -e PYTHONDONTWRITEBYTECODE=1)
fi

# 0. Image check + provenance (fenicsoft, dolfin_mech and nlopt versions actually imported) next to the logs.
docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1 \
    || { echo "Error: image ${IMAGE_NAME} missing, build docker/fenicsoft/Dockerfile first."; exit 1; }
mkdir -p "${DEMO_DIR}/${LOG_DIR}"
{
    echo "image=${IMAGE_NAME}"
    echo "demo_dir=${DEMO_DIR}"
    echo "run_name=${RUN_NAME}"
    echo "np=${NP}"
    echo "arguments=$*"
    if [ -n "${FENICSOFT_DIR:-}" ]; then
        echo "fenicsoft_src=${FENICSOFT_DIR}/src (overrides the image)"
        git -C "${FENICSOFT_DIR}" log -1 --format='fenicsoft_commit=%H %s' 2>/dev/null || true
        git -C "${FENICSOFT_DIR}" diff --quiet HEAD -- 2>/dev/null || echo "fenicsoft_dirty=yes"
    fi
    docker run --rm "${SRC_MOUNT[@]}" "${IMAGE_NAME}" python3 -c \
        'import fenicsoft, importlib.metadata as m; print("fenicsoft_version=" + m.version("fenicsoft"), fenicsoft.__file__); print("dolfin_mech_version=" + m.version("dolfin_mech")); print("nlopt_version=" + m.version("nlopt"))'
} > "${DEMO_DIR}/${LOG_DIR}/image.txt"
echo "Image ${IMAGE_NAME}:"; sed 's/^/    /' "${DEMO_DIR}/${LOG_DIR}/image.txt"

# 1. Identification: serial driver, simulations on NP ranks (same container).
DRIVER_CMD="python3 main.py --np ${NP} --output ${OUTPUT_DIR}"
for arg in "$@"; do DRIVER_CMD+=" $(printf '%q' "${arg}")"; done

echo "=== ${JOB_NAME}: ${DRIVER_CMD} (limit ${TIME_LIMIT}) ==="
SIM_ID=$(docker run -d --rm \
    -u "$(id -u):$(id -g)" \
    --name "${JOB_NAME}" \
    --cpus="${NP}" \
    --memory="${REQ_MEM_GB}g" \
    --shm-size="${SHM_SIZE}" \
    --mount type=bind,src="${DEMO_DIR}",dst="${WORK_DIR}" \
    --mount type=volume,src="${DIJITSO_VOLUME}",dst=/home/fenicsoft_user/.cache/dolfin \
    "${SRC_MOUNT[@]}" \
    -e MPLBACKEND=Agg \
    -w "${WORK_DIR}" \
    "${IMAGE_NAME}" \
    sh -c "exec timeout ${TIME_LIMIT} ${DRIVER_CMD} > ${LOG_DIR}/stdout.log 2> ${LOG_DIR}/stderr.log")

echo "${JOB_NAME} running in background (ID: ${SIM_ID:0:12})..."
echo "Follow it with: tail -f ${DEMO_DIR}/${LOG_DIR}/stdout.log (evaluations: ${DEMO_DIR}/${OUTPUT_DIR}/evaluations.csv)"
EXIT_CODE=$(docker wait "${JOB_NAME}")

if [ "${EXIT_CODE}" -ne 0 ]; then
    echo "Error: ${JOB_NAME} failed (exit code ${EXIT_CODE}; 124: time limit ${TIME_LIMIT} reached)."
    echo "See ${DEMO_DIR}/${LOG_DIR}/stderr.log for details."
    exit 1
fi

echo "=== ${JOB_NAME} completed: ${DEMO_DIR}/${OUTPUT_DIR}/identification.json ==="
