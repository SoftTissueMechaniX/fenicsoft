#! /usr/bin/bash


SIMU_TYPE=$1

nohup ./run_docker.sh > /app/${SIMU_TYPE}/logs/docker.log 2>&1 &
