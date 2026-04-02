#!/bin/bash

# to make as executable
# chmod +x batch_main_P2_int_var.sh
# to run
# nohup ./batch_main_P2_int_var.sh > main_P2_int_var.log 2>&1 &

# Resources
REQ_CPUS=10
REQ_MEM_GB=64 
JOB_NAME=main_internal_variable
JOB_NAME_PP=main_internal_variable_pp

echo "Starting Simulation Container..."
SIM_ID=$(docker run -d --rm \
    -u $(id -u):$(id -g) \
    --name "${JOB_NAME}" \
    --cpus="$REQ_CPUS" \
    --memory="${REQ_MEM_GB}g" \
    --shm-size=16g \
    --mount type=bind,src=$(pwd),dst=/app \
    -w /app \
    "rosaly_hydrogels:latest" \
    sh -c "mkdir -p /app/logs/int_var && exec timeout 24h mpirun -np $REQ_CPUS python3 main_internal_variable.py > /app/logs/int_var/stdout.log 2> /app/logs/int_var/stderr.log")

echo "Simulation running in background (ID: ${SIM_ID:0:12})..."

echo "Waiting for simulation to complete before post-processing..."
EXIT_CODE=$(docker wait "${JOB_NAME}")
echo "Simulation finished with exit code: ${EXIT_CODE}"

if [ "$EXIT_CODE" -eq 0 ]; then
    echo "Success! Starting Post-Processing..."
    docker run -d --rm \
        -u $(id -u):$(id -g) \
        --name "${JOB_NAME_PP}" \
        --mount type=bind,src=$(pwd),dst=/app \
        -w /app \
        "rosaly_hydrogels:latest" \
        sh -c 'timeout 2h python3 -c "from main_internal_variable import plot_jellyfish_qois; plot_jellyfish_qois(qoi_file_path=\"outputs_int_var/results/jellyfish_contraction-qois.dat\", radius=0.003, images_dir=\"outputs_int_var/images\", stem_name=\"jellyfish_contraction\")"  > /app/logs/int_var/stdout_pp.log 2> /app/logs/int_var/stderr_pp.log'
    echo "Post-processing container launched."
else
    echo "Error: Simulation failed (Exit Code ${EXIT_CODE}). Check /app/logs/stderr.log for details."
    exit 1
fi