#! /usr/bin/bash


# Arg. 1: Which simulation you want to run (name of folder)
SIMU_TYPE=$1

REQ_CPUS=1 # Number of CPU requested (keep at 1 for now)
REQ_MEM_GB=16 # Ammount of GB of memory to request
JOB_NAME=simulation_push_cornea_${SIMU_TYPE} # Name of simulation (docker container)



docker run -d --rm \
	-u $(id -u):$(id -g) \
	--name "${JOB_NAME}" \
	--cpus="${REQ_CPUS}" \
	--memory="${REQ_MEM_GB}g" \
	--shm-size=8g \
	--mount type=bind,src=$(pwd),dst=/app \
	-w /app \
	"rosaly_hydrogels:latest" \
	sh -c "mkdir -p /app/${SIMU_TYPE}/logs && exec timeout -v 24h python3 /app/${SIMU_TYPE}/main.py > /app/${SIMU_TYPE}/logs/stdout.log 2> /app/${SIMU_TYPE}/logs/stderr.log"
