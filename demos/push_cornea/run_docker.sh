#! /usr/bin/bash


SIMU_TYPE=$1

REQ_CPUS=1
REQ_MEM_GB=16
JOB_NAME=simulation_push_cornea_${SIMU_TYPE}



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
