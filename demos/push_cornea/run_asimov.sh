#! /usr/bin/bash

# Arg. 1: Which simulation you want to run (name of folder)
SIMU_TYPE=$1

nohup ./run_docker.sh ${SIMU_TYPE} > ./${SIMU_TYPE}/logs/docker.log 2>&1 &
