#!/bin/env bash

# Performance
export OMP_NUM_THREADS=20

nvidia-smi -l 0.5 --query-gpu=timestamp,memory.used --format=csv >"memory$1".csv &
pid=$!
flwr run

kill $pid
