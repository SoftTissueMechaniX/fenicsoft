#!/bin/bash
#
# Microtissue between pillars (Hill chain, nondimensionalised), full pipeline in Docker (asimov):
# stage A (biaxial, mpirun) -> cut to core (serial) -> stage B (release, mpirun) -> post-processing.
#
# Image: fenicsoft (docker/fenicsoft/Dockerfile): fenicsoft and restructured dolfin_mech installed in the image.
# Only this folder is mounted, on /app/demos/applications/hill_microtissue_pillars: the demo modules import each
# other as `demos.applications.hill_microtissue_pillars.*` (project root = parents[3] of the script = /app; `demos`
# and `demos.applications` are namespace packages, no fenicsoft clone needed). This folder can be a copy anywhere:
# outputs and logs are written here.
#
# Optional FENICSOFT_DIR=<fenicsoft clone>: its src/ is mounted and put first on PYTHONPATH, to run a branch without
# rebuilding the image.
#
# Usage (from this folder):
#   nohup ./batch_hill_microtissue_pillars.sh > pipeline_pillars.log 2>&1 &

set -e

REQ_CPUS=30
REQ_MEM_GB=128
SHM_SIZE=32g

JOB_STAGE_A=hill_pillars_stage_a
JOB_CUT=hill_pillars_cut_to_core
JOB_STAGE_B=hill_pillars_stage_b
JOB_NAME_PP=hill_pillars_pp

IMAGE_NAME="${IMAGE_NAME:-fenicsoft:latest}"
# JIT-compiled forms kept across the four containers (and runs): the forms are compiled once.
DIJITSO_VOLUME="${DIJITSO_VOLUME:-fenicsoft-dijitso-cache-$(id -un)}"

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR=/app/demos/applications/hill_microtissue_pillars

SRC_MOUNT=()
if [ -n "${FENICSOFT_DIR:-}" ]; then
    FENICSOFT_DIR="$(cd "${FENICSOFT_DIR}" && pwd)"
    [ -d "${FENICSOFT_DIR}/src/fenicsoft" ] || { echo "Error: no src/fenicsoft in ${FENICSOFT_DIR}."; exit 1; }
    SRC_MOUNT=(--mount "type=bind,src=${FENICSOFT_DIR}/src,dst=/opt/fenicsoft_src,readonly"
        -e PYTHONPATH=/opt/fenicsoft_src -e PYTHONDONTWRITEBYTECODE=1)
fi

LOG_DIR=logs/pipeline_pillars
mkdir -p "${DEMO_DIR}/${LOG_DIR}"

docker_run() {
    # $1: container name, $2: cpus, $3: command run in this folder (WORK_DIR)
    docker run -d --rm \
        -u "$(id -u):$(id -g)" \
        --name "$1" \
        --cpus="$2" \
        --memory="${REQ_MEM_GB}g" \
        --shm-size="${SHM_SIZE}" \
        --mount type=bind,src="${DEMO_DIR}",dst="${WORK_DIR}" \
        --mount type=volume,src="${DIJITSO_VOLUME}",dst=/home/fenicsoft_user/.cache/dolfin \
        "${SRC_MOUNT[@]}" \
        -w "${WORK_DIR}" \
        "${IMAGE_NAME}" \
        sh -c "$3"
}

run_stage() {
    local job_name="$1"
    local n_ranks="$2"
    local script="$3"

    echo "=== ${job_name}: starting (${n_ranks} rank(s), ${script}) ==="

    local cmd
    if [ "${n_ranks}" -eq 1 ]; then
        cmd="python3 ${script}"
    else
        cmd="mpirun -np ${n_ranks} python3 ${script}"
    fi

    SIM_ID=$(docker_run "${job_name}" "${n_ranks}" \
        "exec timeout 24h ${cmd} > ${LOG_DIR}/${job_name}.stdout.log 2> ${LOG_DIR}/${job_name}.stderr.log")

    echo "${job_name} running in background (ID: ${SIM_ID:0:12})..."
    EXIT_CODE=$(docker wait "${job_name}")

    if [ "${EXIT_CODE}" -ne 0 ]; then
        echo "Error: ${job_name} failed (exit code ${EXIT_CODE}). Halting pipeline."
        echo "See ${DEMO_DIR}/${LOG_DIR}/${job_name}.stderr.log for details."
        exit 1
    fi
    echo "${job_name} finished successfully."
}

# 0. Image check + provenance (fenicsoft and dolfin_mech versions actually imported) next to the logs.
docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1 \
    || { echo "Error: image ${IMAGE_NAME} missing, build docker/fenicsoft/Dockerfile first."; exit 1; }
{
    echo "image=${IMAGE_NAME}"
    echo "demo_dir=${DEMO_DIR}"
    if [ -n "${FENICSOFT_DIR:-}" ]; then
        echo "fenicsoft_src=${FENICSOFT_DIR}/src (overrides the image)"
        git -C "${FENICSOFT_DIR}" log -1 --format='fenicsoft_commit=%H %s' 2>/dev/null || true
        git -C "${FENICSOFT_DIR}" diff --quiet HEAD -- 2>/dev/null || echo "fenicsoft_dirty=yes"
    fi
    docker run --rm "${SRC_MOUNT[@]}" "${IMAGE_NAME}" python3 -c \
        'import fenicsoft, importlib.metadata as m; print("fenicsoft_version=" + m.version("fenicsoft"), fenicsoft.__file__); print("dolfin_mech_version=" + m.version("dolfin_mech"))'
} > "${DEMO_DIR}/${LOG_DIR}/image.txt"
echo "Image ${IMAGE_NAME}:"; sed 's/^/    /' "${DEMO_DIR}/${LOG_DIR}/image.txt"

# 1. Stage A -> cut -> stage B.
run_stage "${JOB_STAGE_A}" "${REQ_CPUS}" "pillars_biaxial.py"
run_stage "${JOB_CUT}" 1 "pillars_cut_to_core.py"
run_stage "${JOB_STAGE_B}" "${REQ_CPUS}" "pillars_uniaxial_release.py"

echo "=== Pipeline complete: stage A -> cut -> stage B all succeeded. ==="

# 2. Post-processing (orientation + Phi_c, p), central ROI and whole gel, both stages.
echo "Starting post-processing for stages A and B (ROI + whole gel)..."
PP_ID=$(docker_run "${JOB_NAME_PP}" 1 'timeout 2h sh -c "
        set -e &&
        python3 pillars_post_processing.py --stage a &&
        python3 pillars_post_processing.py --stage a --whole-domain &&
        python3 pillars_post_processing.py --stage b &&
        python3 pillars_post_processing.py --stage b --whole-domain
    " > '"${LOG_DIR}"'/stdout_pp.log 2> '"${LOG_DIR}"'/stderr_pp.log')

echo "Post-processing container running in background (ID: ${PP_ID:0:12})..."
PP_EXIT=$(docker wait "${JOB_NAME_PP}")

if [ "${PP_EXIT}" -ne 0 ]; then
    echo "Error: post-processing failed (exit code ${PP_EXIT})."
    echo "See ${DEMO_DIR}/${LOG_DIR}/stderr_pp.log for details."
    exit 1
fi

echo "=== All pipeline tasks completed successfully! ==="
