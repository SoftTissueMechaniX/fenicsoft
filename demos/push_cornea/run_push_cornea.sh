#! /usr/bin/bash


# Arg. 1: Which simulation you want to run (name of folder)
SIMU_TYPE=$1

# Arg. 2: Which platform you want to run on ("docker" or "local")
PLATFORM=$2

MAIN_SCRIPT=${SIMU_TYPE}/main.py
LOG_FOLDER=${SIMU_TYPE}/logs
OUTPUT_FOLDER=${SIMU_TYPE}/outputs

REQ_CPUS=1 # Number of CPU requested (keep at 1 for now)
REQ_MEM_GB=16 # Ammount of GB of memory to request
JOB_NAME=simulation_push_cornea_${SIMU_TYPE} # Name of simulation (docker container)


if [[ ! -f "${MAIN_SCRIPT}" ]]; then
    echo "Error: ${MAIN_SCRIPT} does not exists."
    exit 1
fi



if [[ "${PLATFORM}" == "docker" ]]; then

	mkdir -p ${LOG_FOLDER}

	docker run -d --rm \
		-u $(id -u):$(id -g) \
		--name "${JOB_NAME}" \
		--cpus="${REQ_CPUS}" \
		--memory="${REQ_MEM_GB}g" \
		--shm-size=8g \
		--mount type=bind,src=$(pwd),dst=/app \
		-w /app \
		"rosaly_hydrogels:latest" \
		sh -c "mkdir -p /app/${LOG_FOLDER} && exec timeout -v 24h python3 /app/${MAIN_SCRIPT} ${OUTPUT_FOLDER} > /app/${LOG_FOLDER}/stdout.log 2> /app/${LOG_FOLDER}/stderr.log"

else

	python3 ${MAIN_SCRIPT} ${OUTPUT_FOLDER}

fi
