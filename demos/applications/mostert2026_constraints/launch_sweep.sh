#!/bin/bash
#
# f_max sweep of the article (Mostert et al. 2026 comparison): microtissue on pillars, gel disc free floating and
# held in a rigid well, same cell law (tension-only PEE), Docker (image fenicsoft:latest, docker/fenicsoft/Dockerfile).
# One folder per case, ${SWEEP_DIR}/<geometry>/fmax_<NNN>kPa/, holding case.json (parameters; only f_max changes),
# code/ (snapshot of this demo folder, mounted read-only in the container), outputs_*/, STATUS and logs/sweep/.
#
#   pillars       : stage A (mpirun) -> cut (serial) -> stage B, progressive release (mpirun) -> post-processing
#   cylinder_free : solve 96 h (mpirun) -> post-processing
#   cylinder_held : idem, held = true in case.json
#
# Usage (from this folder):
#   nohup ./launch_sweep.sh [all|pillars|cylinders|cylinder_free|cylinder_held] > sweep.log 2>&1 < /dev/null &
# Options (environment):
#   SWEEP_DIR (./outputs_sweep), FMAX_KPA_LIST ("40 60 ... 160"), LMBDA_OPT (1.0), WIDTH_FL (0.15), K_E (1e6),
#   K_P (1e6), PEE_VARIANT (tension_only), K_2P (0.0), RELEASE_DURATION (5.0 s),
#   MAX_JOBS_PILLARS (1), MAX_JOBS_CYLINDER (1): cases of each queue at once (the pillars queue and the cylinder
#   queue run side by side), N_RANKS_PILLARS (30), N_RANKS_CYLINDER (16), MEM_GB_PILLARS (128), MEM_GB_CYLINDER (64),
#   STAGE_TIMEOUT (72h), IMAGE_NAME, FENICSOFT_DIR (src/ of a clone first on PYTHONPATH), FORCE=1 (rerun done cases).
# STATUS: running:<step> | done | failed:<step>; logs/sweep/<step>.{stdout,stderr}.log; logs/sweep/<step>.done marks
# a completed step: a relaunch resumes the case at its first step not done.

set -u

GEOMETRY="${1:-all}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
SWEEP_DIR="${SWEEP_DIR:-${ROOT}/outputs_sweep}"
FMAX_KPA_LIST="${FMAX_KPA_LIST:-40 60 80 100 120 140 160}"
LMBDA_OPT="${LMBDA_OPT:-1.0}"
WIDTH_FL="${WIDTH_FL:-0.15}"
K_E="${K_E:-1e6}"
K_P="${K_P:-1e6}"
PEE_VARIANT="${PEE_VARIANT:-tension_only}"
K_2P="${K_2P:-0.0}"
RELEASE_DURATION="${RELEASE_DURATION:-5.0}"
MAX_JOBS_PILLARS="${MAX_JOBS_PILLARS:-1}"
MAX_JOBS_CYLINDER="${MAX_JOBS_CYLINDER:-1}"
N_RANKS_PILLARS="${N_RANKS_PILLARS:-30}"
N_RANKS_CYLINDER="${N_RANKS_CYLINDER:-16}"
MEM_GB_PILLARS="${MEM_GB_PILLARS:-128}"
MEM_GB_CYLINDER="${MEM_GB_CYLINDER:-64}"
SHM_SIZE=32g
STAGE_TIMEOUT="${STAGE_TIMEOUT:-72h}"
FORCE="${FORCE:-0}"
IMAGE_NAME="${IMAGE_NAME:-fenicsoft:latest}"
DIJITSO_VOLUME="${DIJITSO_VOLUME:-fenicsoft-dijitso-cache-$(id -un)}"

DEMO=/app/mostert2026_constraints  # code snapshot in the container (package mostert2026_constraints, /app on sys.path)
WORK=/work                                            # case folder in the container (outputs, case.json)

case "${GEOMETRY}" in
    all) QUEUES=("pillars" "cylinder_free cylinder_held") ;;
    cylinders) QUEUES=("cylinder_free cylinder_held") ;;
    pillars|cylinder_free|cylinder_held) QUEUES=("${GEOMETRY}") ;;
    *) echo "Usage: $0 [all|pillars|cylinders|cylinder_free|cylinder_held]"; exit 1 ;;
esac
GEOMETRIES="${QUEUES[*]}"

SRC_MOUNT=()
if [ -n "${FENICSOFT_DIR:-}" ]; then
    FENICSOFT_DIR="$(cd "${FENICSOFT_DIR}" && pwd)"
    [ -d "${FENICSOFT_DIR}/src/fenicsoft" ] || { echo "Error: no src/fenicsoft in ${FENICSOFT_DIR}."; exit 1; }
    SRC_MOUNT=(--mount "type=bind,src=${FENICSOFT_DIR}/src,dst=/opt/fenicsoft_src,readonly"
        -e PYTHONPATH=/opt/fenicsoft_src -e PYTHONDONTWRITEBYTECODE=1)
fi

log() { echo "[$(date '+%F %T')] $*"; }

# --- 0. Image check and provenance --------------------------------------------------------------------------
docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1 \
    || { echo "Error: image ${IMAGE_NAME} missing, build docker/fenicsoft/Dockerfile first."; exit 1; }
mkdir -p "${SWEEP_DIR}"
{
    echo "image=${IMAGE_NAME}"
    echo "date=$(date '+%F %T')"
    echo "fmax_kpa_list=${FMAX_KPA_LIST} lmbda_opt=${LMBDA_OPT} width_fl=${WIDTH_FL} k_e=${K_E} k_p=${K_P} pee_variant=${PEE_VARIANT} k_2p=${K_2P}"
    echo "release_duration=${RELEASE_DURATION} max_jobs_pillars=${MAX_JOBS_PILLARS} max_jobs_cylinder=${MAX_JOBS_CYLINDER}"
    [ -n "${FENICSOFT_DIR:-}" ] && echo "fenicsoft_src=${FENICSOFT_DIR}/src (overrides the image)"
    docker run --rm ${SRC_MOUNT[@]+"${SRC_MOUNT[@]}"} "${IMAGE_NAME}" python3 -c \
        'import fenicsoft, importlib.metadata as m; print("fenicsoft_version=" + m.version("fenicsoft"), fenicsoft.__file__); print("dolfin_mech_version=" + m.version("dolfin_mech"))'
} > "${SWEEP_DIR}/image.txt"

# --- 1. Case folders ---------------------------------------------------------------------------------------
case_dir() { printf "%s/%s/fmax_%03dkPa" "${SWEEP_DIR}" "$1" "$2"; }

prepare_case() {
    # $1 geometry, $2 f_max (kPa): refresh the code snapshot and write case.json.
    local dir; dir="$(case_dir "$1" "$2")"
    mkdir -p "${dir}/logs/sweep" "${dir}/code"
    rm -rf "${dir}/code.new" && mkdir -p "${dir}/code.new"
    (cd "${ROOT}" && tar --exclude='./outputs_sweep' --exclude='./figures' --exclude='__pycache__' -cf - .) \
        | tar -C "${dir}/code.new" -xf -
    rm -rf "${dir}/code" && mv "${dir}/code.new" "${dir}/code"
    python3 - "${dir}/case.json" "$1" "$2" <<PY
import json, sys
path, geometry, fmax_kpa = sys.argv[1], sys.argv[2], float(sys.argv[3])
case = {"geometry": geometry, "f_max": fmax_kpa * 1e3, "lmbda_opt": float("${LMBDA_OPT}"),
        "width_fl": float("${WIDTH_FL}"), "k_e": float("${K_E}"), "k_p": float("${K_P}"),
        "pee_variant": "${PEE_VARIANT}", "k_2p": float("${K_2P}")}
if geometry == "pillars":
    case["release_duration"] = float("${RELEASE_DURATION}")
else:
    case["held"] = geometry == "cylinder_held"
json.dump(case, open(path, "w"), indent=2)
PY
}

# --- 2. Steps in Docker ------------------------------------------------------------------------------------
run_step() {
    # $1 case dir, $2 container name, $3 ranks, $4 memory (GB), $5 step, $6 command (run in the case folder).
    # Detached container (docker run -d + docker wait): a closed terminal / ssh session (SIGHUP) cannot reach it.
    local dir="$1" name="$2" ranks="$3" mem="$4" step="$5" cmd="$6"
    local done_file="${dir}/logs/sweep/${step}.done"
    if [ "${FORCE}" != "1" ] && [ -f "${done_file}" ]; then
        log "${name}: ${step} done already (${done_file}), skipped."
        return 0
    fi
    rm -f "${done_file}"
    echo "running:${step}" > "${dir}/STATUS"
    log "${name}: start (${ranks} rank(s)): ${cmd}"
    docker rm -f "${name}" >/dev/null 2>&1 || true
    if ! docker run -d --rm \
        -u "$(id -u):$(id -g)" \
        --name "${name}" \
        --cpus="${ranks}" \
        --memory="${mem}g" \
        --shm-size="${SHM_SIZE}" \
        --mount type=bind,src="${dir}/code",dst="${DEMO}",readonly \
        --mount type=bind,src="${dir}",dst="${WORK}" \
        --mount type=volume,src="${DIJITSO_VOLUME}",dst=/home/fenicsoft_user/.cache/dolfin \
        -e PYTHONDONTWRITEBYTECODE=1 \
        ${SRC_MOUNT[@]+"${SRC_MOUNT[@]}"} \
        -w "${WORK}" \
        "${IMAGE_NAME}" \
        sh -c "exec timeout ${STAGE_TIMEOUT} ${cmd} > logs/sweep/${step}.stdout.log 2> logs/sweep/${step}.stderr.log" \
        >/dev/null; then
        echo "failed:${step}" > "${dir}/STATUS"
        log "${name}: FAILED to start the container."
        return 1
    fi
    local code
    code="$(docker wait "${name}" 2>/dev/null)"
    if [ "${code:-1}" != "0" ]; then
        echo "failed:${step}" > "${dir}/STATUS"
        log "${name}: FAILED (exit ${code:-?}: 124 = timeout, 129 = SIGHUP, 137 = killed/OOM), see ${dir}/logs/sweep/${step}.stderr.log"
        return 1
    fi
    touch "${done_file}"
    log "${name}: done"
}

mpi() { if [ "$1" -eq 1 ]; then echo "python3"; else echo "mpirun -np $1 python3"; fi; }

pillars_case() {
    local f="$1" dir name n="${N_RANKS_PILLARS}" m="${MEM_GB_PILLARS}" p="${DEMO}/pillars"
    dir="$(case_dir pillars "${f}")"; name="sweep_pil_f${f}"
    run_step "${dir}" "${name}_a" "${n}" "${m}" stage_a "$(mpi "${n}") ${p}/sweep_pillars.py stage_a" || return 1
    run_step "${dir}" "${name}_cut" 1 "${m}" cut "python3 ${p}/sweep_pillars.py cut" || return 1
    run_step "${dir}" "${name}_b" "${n}" "${m}" stage_b "$(mpi "${n}") ${p}/sweep_pillars.py stage_b" || return 1
    run_step "${dir}" "${name}_pp" 1 32 post_processing "sh -c 'set -e; \
        python3 ${p}/pillars_post_processing.py --stage a; python3 ${p}/pillars_post_processing.py --stage a --whole-domain; \
        python3 ${p}/pillars_post_processing.py --stage b; python3 ${p}/pillars_post_processing.py --stage b --whole-domain; \
        python3 ${DEMO}/cell_law_plot.py'" || return 1
    echo done > "${dir}/STATUS"
}

cylinder_case() {
    # $1 geometry (cylinder_free | cylinder_held), $2 f_max (kPa); the constraint is read from case.json.
    local g="$1" f="$2" dir name n="${N_RANKS_CYLINDER}" m="${MEM_GB_CYLINDER}" c="${DEMO}/cylinder"
    dir="$(case_dir "${g}" "${f}")"; name="sweep_${g}_f${f}"
    run_step "${dir}" "${name}_solve" "${n}" "${m}" solve "$(mpi "${n}") ${c}/sweep_cylinder.py" || return 1
    run_step "${dir}" "${name}_pp" 1 32 post_processing \
        "sh -c 'set -e; python3 ${c}/cylinder_post_processing.py; python3 ${DEMO}/cell_law_plot.py'" || return 1
    echo done > "${dir}/STATUS"
}

run_case() { if [ "$1" = pillars ]; then pillars_case "$2"; else cylinder_case "$1" "$2"; fi; }

# --- 3. Queues side by side; at most MAX_JOBS_<PILLARS|CYLINDER> cases of a queue at once ------------------------
run_queue() {
    # $1 geometries of the queue (one after the other), $2 max cases at once.
    local geometries="$1" max_jobs="$2" geometry f dir
    for geometry in ${geometries}; do
    for f in ${FMAX_KPA_LIST}; do
        dir="$(case_dir "${geometry}" "${f}")"
        if [ "${FORCE}" != "1" ] && [ "$(cat "${dir}/STATUS" 2>/dev/null)" = "done" ]; then
            log "${geometry} ${f} kPa: done already, skipped (FORCE=1 to rerun)."
            continue
        fi
        prepare_case "${geometry}" "${f}"
        while [ "$(jobs -rp | wc -l)" -ge "${max_jobs}" ]; do wait -n; done
        run_case "${geometry}" "${f}" &
        sleep 5  # stagger the starts (Gmsh, JIT cache)
    done
    done
    wait
    log "Queue '${geometries}' finished."
}

log "Sweep ${GEOMETRIES} in ${SWEEP_DIR} for f_max = ${FMAX_KPA_LIST} kPa (lambda_opt ${LMBDA_OPT}, W ${WIDTH_FL}, \
k_e ${K_E}, k_p ${K_P}, PEE ${PEE_VARIANT}); at once: ${MAX_JOBS_PILLARS} pillars + ${MAX_JOBS_CYLINDER} cylinder case(s)."
for queue in "${QUEUES[@]}"; do
    if [ "${queue}" = "pillars" ]; then max_jobs="${MAX_JOBS_PILLARS}"; else max_jobs="${MAX_JOBS_CYLINDER}"; fi
    run_queue "${queue}" "${max_jobs}" &
    sleep 5
done
wait

# --- 4. Summary -----------------------------------------------------------------------------------------------
log "Sweep finished. Status per case:"
for geometry in ${GEOMETRIES}; do
    for f in ${FMAX_KPA_LIST}; do
        printf "  %-13s %3s kPa : %s\n" "${geometry}" "${f}" "$(cat "$(case_dir "${geometry}" "${f}")/STATUS" 2>/dev/null)"
    done
done
log "Summary table and figure: SWEEP_DIR=${SWEEP_DIR} python3 collect_sweep.py"
