#!/bin/bash

# to make as executable
# chmod +x batch_reduced.sh
# to run
# nohup ./batch_reduced.sh > script_reduced_shell_output.log 2>&1 &

# Resources
REQ_CPUS=4 
REQ_MEM_GB=8 
JOB_NAME=hydrogel_inflation_reduced
JOB_NAME_PP=hydrogel_inflation_reduced_pp

echo "Starting Simulation Container..."
SIM_ID=$(docker run -d --rm \
    -u $(id -u):$(id -g) \
    --name "${JOB_NAME}" \
    --cpus="$REQ_CPUS" \
    --memory="${REQ_MEM_GB}g" \
    --shm-size=2g \
    --mount type=bind,src=$(pwd),dst=/app \
    -w /app \
    "fenicsoft:latest" \
    sh -c "mkdir -p /app/logs && exec timeout 24h mpirun -np $REQ_CPUS python3 main_reduced_mesh.py > /app/logs/stdout.log 2> /app/logs/stderr.log")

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
        "fenicsoft:latest" \
        sh -c 'timeout 2h python3 -c "from post_process import plot_3aiii_dynamics, plot_3d_xz_angled_evolution; from pathlib import Path; plot_3aiii_dynamics(dat_file=\"outputs/results/hydrogel_inflation-qois.dat\", output_folder=Path(\"outputs/images\")); plot_3d_xz_angled_evolution(dat_file=\"outputs/results/hydrogel_inflation-qois.dat\", length=0.00025, radius=6e-05, y_c=0.0005, z_c=0.0004, output_folder=Path(\"outputs/images\"))" > /app/logs/stdout_pp.log 2> /app/logs/stderr_pp.log'
    echo "Post-processing container launched."
else
    echo "Error: Simulation failed (Exit Code ${EXIT_CODE}). Check /app/logs/stderr.log for details."
    exit 1
fi