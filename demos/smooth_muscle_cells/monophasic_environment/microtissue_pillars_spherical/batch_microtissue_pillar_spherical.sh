#!/bin/bash
#
# Usage:
#   chmod +x batch_microtissue_pillar_spherical.sh
#   nohup ./batch_microtissue_pillar_spherical.sh > pipeline.log 2>&1 &

# Exit immediately if any command returns a non-zero status
set -e

# Resources
REQ_CPUS=20
REQ_MEM_GB=64
SHM_SIZE=32g

JOB_STAGE_A=microtissue_stage_a
JOB_CUT=microtissue_cut_to_core
JOB_STAGE_B=microtissue_stage_b
JOB_NAME_PP=microtissue_pp

LOG_DIR=logs/pipeline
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
        "fenicsoft:latest" \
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

# 1. Run the main 3-stage pipeline (using theta scripts)
run_stage "${JOB_STAGE_A}" "${REQ_CPUS}" "playground_biaxial_spherical.py"
run_stage "${JOB_CUT}" 1 "cut_to_core_spherical.py"
run_stage "${JOB_STAGE_B}" "${REQ_CPUS}" "playground_uniaxial_release_spherical.py"

echo "=== Pipeline complete: Stage A -> cut_to_core -> Stage B all succeeded. ==="

# 2. Run post-processing for both Stage A and Stage B (cross-check enabled by default)
# Note: the psi/theta histograms auto-scale their y-axis (probability density)
# independently by default. For directly comparable y-axes across the 4 runs below,
# run once without --psi-y-max/--theta-y-max, note the "(auto-scaled -- pass
# --psi-y-max ... / --theta-y-max ...)" values it prints, then re-run all 4 with the
# same explicit --psi-y-max/--theta-y-max values.
echo "Starting Post-Processing for Stage A and Stage B (ROI + whole-domain)..."
PP_ID=$(docker run -d --rm \
    -u "$(id -u):$(id -g)" \
    --name "${JOB_NAME_PP}" \
    --mount type=bind,src="$(pwd)",dst=/app \
    -w /app \
    "fenicsoft:latest" \
    sh -c 'timeout 2h sh -c "
        set -e &&
        python3 post_processing_spherical.py --stage a &&
        python3 post_processing_spherical.py --stage a --whole-domain &&
        python3 post_processing_spherical.py --stage b &&
        python3 post_processing_spherical.py --stage b --whole-domain
    " > /app/'"${LOG_DIR}"'/stdout_pp.log 2> /app/'"${LOG_DIR}"'/stderr_pp.log')

echo "Post-processing container running in background (ID: ${PP_ID:0:12})..."
PP_EXIT=$(docker wait "${JOB_NAME_PP}")

if [ "${PP_EXIT}" -ne 0 ]; then
    echo "Error: Post-processing failed (exit code ${PP_EXIT})."
    echo "See ${LOG_DIR}/stderr_pp.log for details."
    exit 1
fi

echo "=== All tasks completed successfully! ==="