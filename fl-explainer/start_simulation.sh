#!/bin/env bash

nvidia-smi -l 0.5 --query-gpu=timestamp,memory.used --format=csv >memory.csv &
pid=$!
flwr run

kill $pid
