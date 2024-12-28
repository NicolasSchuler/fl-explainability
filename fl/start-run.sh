#!/bin/env bash

trap "exitfn" INT # Set SIGINT trap to call function.
# Performance
export OMP_NUM_THREADS=20

nvidia-smi -l 0.5 --query-gpu=timestamp,memory.used --format=csv >"memory$1".csv &
watch_pid=$!

NUM_NODES=5
SUPERLINK="127.0.0.1:9092"

for ((i = 0; i < NUM_NODES; i++)); do
  NODE_CONFIG="num-partitions=$NUM_NODES partition-id=$i"
  PORT=$((9094 + i))
  flower-supernode --insecure --superlink "$SUPERLINK" --clientappio-api-address "0.0.0.0:$PORT" --node-config "$NODE_CONFIG" --isolation "subprocess" >/dev/null 2>&1 &
done

flower-superlink --insecure --isolation "subprocess" >/dev/null 2>&1 &

exit_fn() {
  pkill -9 -f flower
  pkill -9 -f nvidia-smi
}

trap "exit_fn" INT
flwr run --stream . local-deployment
