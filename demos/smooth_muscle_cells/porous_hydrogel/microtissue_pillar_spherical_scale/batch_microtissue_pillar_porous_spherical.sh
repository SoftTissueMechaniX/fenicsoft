#!/bin/bash
#
# Porous (triphasic) extension of batch_microtissue_pillar_spherical.sh:
# Stage A (porous) -> cut_to_core (porous) -> Stage B (porous) -> post-processing.
#
# Usage:
#   chmod +x batch_microtissue_pillar_porous_spherical.sh
#   nohup ./batch_microtissue_pillar_porous_spherical.sh > pipeline_porous.log 2>&1 &

set -e

REQ_CPUS=30
REQ_MEM_GB=128
SHM_SIZE=32g

JOB_STAGE_A=microtissue_stage_a_porous
JOB_CUT=microtissue_cut_to_core_porous
JOB_STAGE_B=microtissue_stage_b_porous
JOB_NAME_PP=microtissue_pp_porous

IMAGE_NAME=fenicsoft:latest

LOG_DIR=logs/pipeline_porous
mkdir -p "${LOG_DIR}"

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

    SIM_ID=$(docker run -d --rm \
        -u "$(id -u):$(id -g)" \
        --name "${job_name}" \
        --cpus="${n_ranks}" \
        --memory="${REQ_MEM_GB}g" \
        --shm-size="${SHM_SIZE}" \
        --mount type=bind,src="$(pwd)",dst=/app \
        -w /app \
        "${IMAGE_NAME}" \
        sh -c "exec timeout 24h ${cmd} > /app/${LOG_DIR}/${job_name}.stdout.log 2> /app/${LOG_DIR}/${job_name}.stderr.log")

    echo "${job_name} running in background (ID: ${SIM_ID:0:12})..."
    EXIT_CODE=$(docker wait "${job_name}")

    if [ "${EXIT_CODE}" -ne 0 ]; then
        echo "Error: ${job_name} failed (exit code ${EXIT_CODE}). Halting pipeline."
        echo "See ${LOG_DIR}/${job_name}.stderr.log for details."
        exit 1
    fi
    echo "${job_name} finished successfully."
}

# 1. Run the porous 3-stage pipeline.
run_stage "${JOB_STAGE_A}" "${REQ_CPUS}" "playground_biaxial_porous_spherical.py"
run_stage "${JOB_CUT}" 1 "cut_to_core_porous_spherical.py"
run_stage "${JOB_STAGE_B}" "${REQ_CPUS}" "playground_uniaxial_release_porous_spherical.py"

echo "=== Porous pipeline complete: Stage A -> cut_to_core -> Stage B all succeeded. ==="

# 2. Post-processing (fiber orientation + phi_c/p_l ROI stats) for both stages.
# Note: fiber-orientation's psi/theta histograms auto-scale their y-axis (probability
# density) independently by default. For directly comparable y-axes across the 4 runs
# below, run once without --psi-y-max/--theta-y-max, note the "(auto-scaled -- pass
# --psi-y-max ... / --theta-y-max ...)" values it prints, then re-run all 4 with the
# same explicit --psi-y-max/--theta-y-max values.
echo "Starting Post-Processing for Stage A and Stage B (porous, ROI + whole-domain)..."
PP_ID=$(docker run -d --rm \
    -u "$(id -u):$(id -g)" \
    --name "${JOB_NAME_PP}" \
    --mount type=bind,src="$(pwd)",dst=/app \
    -w /app \
    "${IMAGE_NAME}" \
    sh -c 'timeout 2h sh -c "
        set -e &&
        python3 post_processing_porous_spherical.py phi-pressure --stage a &&
        python3 post_processing_porous_spherical.py phi-pressure --stage a --whole-domain &&
        python3 post_processing_porous_spherical.py phi-pressure --stage b &&
        python3 post_processing_porous_spherical.py phi-pressure --stage b --whole-domain &&
        python3 post_processing_porous_spherical.py fiber-orientation --stage a &&
        python3 post_processing_porous_spherical.py fiber-orientation --stage a --whole-domain &&
        python3 post_processing_porous_spherical.py fiber-orientation --stage b &&
        python3 post_processing_porous_spherical.py fiber-orientation --stage b --whole-domain
    " > /app/'"${LOG_DIR}"'/stdout_pp.log 2> /app/'"${LOG_DIR}"'/stderr_pp.log')

echo "Post-processing container running in background (ID: ${PP_ID:0:12})..."
PP_EXIT=$(docker wait "${JOB_NAME_PP}")

if [ "${PP_EXIT}" -ne 0 ]; then
    echo "Error: Post-processing failed (exit code ${PP_EXIT})."
    echo "See ${LOG_DIR}/stderr_pp.log for details."
    exit 1
fi

echo "=== All porous pipeline tasks completed successfully! ==="