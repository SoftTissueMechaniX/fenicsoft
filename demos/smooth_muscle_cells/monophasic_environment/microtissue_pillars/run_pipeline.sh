#!/bin/bash
#
# Runs the full three-stage Mostert et al. (2026) microtissue pipeline with
# the correct MPI usage at each stage:
#
#   1. playground_biaxial.py       -- Stage A, under mpirun (REQ_CPUS_A ranks)
#   2. cut_to_core.py              -- mesh cut, ALWAYS serial (1 rank, no mpirun)
#   3. playground_uniaxial_release.py -- Stage B, under mpirun (REQ_CPUS_B ranks)
#
# The middle step must never run under mpirun: dolfin.SubMesh (dolfin
# 2019.2.0.dev0, legacy) is not MPI-safe, so cut_to_core.py itself asserts
# comm.size == 1 and raises if launched incorrectly (see that script's module
# docstring). This runner exists specifically so that invariant can never be
# violated by a copy-pasted `mpirun -np N` in front of the wrong script.
#
# Each stage runs in its own throwaway "fenicsoft:latest" container (same
# convention as
# demos/smooth_muscle_cells/porous_hydrogel/cylinder_jellyfish_contraction/batch_main_P2.sh),
# and the pipeline stops immediately if any stage fails.
#
# Usage:
#   chmod +x run_pipeline.sh
#   nohup ./run_pipeline.sh > pipeline.log 2>&1 &
#
# Resources (Stage A/B can use different rank counts; the mesh cut is always 1).
REQ_CPUS_STAGE_A=4
REQ_CPUS_STAGE_B=4
REQ_MEM_GB=32

JOB_STAGE_A=microtissue_stage_a
JOB_CUT=microtissue_cut_to_core
JOB_STAGE_B=microtissue_stage_b

LOG_DIR=logs/pipeline
mkdir -p "${LOG_DIR}"

run_stage() {
	local job_name="$1"
	local n_ranks="$2"
	local script="$3"

	echo "=== ${job_name}: starting (${n_ranks} rank(s), ${script}) ==="

	local cmd
	if [ "${n_ranks}" -eq 1 ]; then
		# Deliberately no mpirun here: cut_to_core.py must run as a single,
		# genuinely serial process (see its module docstring).
		cmd="python3 ${script}"
	else
		cmd="mpirun -np ${n_ranks} python3 ${script}"
	fi

	SIM_ID=$(docker run -d --rm \
		-u "$(id -u):$(id -g)" \
		--name "${job_name}" \
		--cpus="${n_ranks}" \
		--memory="${REQ_MEM_GB}g" \
		--shm-size=16g \
		--mount type=bind,src="$(pwd)",dst=/app \
		-w /app \
		"fenicsoft:latest" \
		sh -c "exec timeout 24h ${cmd} > /app/${LOG_DIR}/${job_name}.stdout.log 2> /app/${LOG_DIR}/${job_name}.stderr.log")

	echo "${job_name} running in background (ID: ${SIM_ID:0:12})..."
	EXIT_CODE=$(docker wait "${job_name}")
	echo "${job_name} finished with exit code: ${EXIT_CODE}"

	if [ "${EXIT_CODE}" -ne 0 ]; then
		echo "Error: ${job_name} failed (exit code ${EXIT_CODE})."
		echo "See ${LOG_DIR}/${job_name}.stderr.log for details."
		exit 1
	fi
}

run_stage "${JOB_STAGE_A}" "${REQ_CPUS_STAGE_A}" "playground_biaxial.py"
run_stage "${JOB_CUT}" 1 "cut_to_core.py"
run_stage "${JOB_STAGE_B}" "${REQ_CPUS_STAGE_B}" "playground_uniaxial_release.py"

echo "=== Pipeline complete: Stage A -> cut_to_core -> Stage B all succeeded. ==="
