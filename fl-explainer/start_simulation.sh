#!/bin/env bash

nvidia-smi -l 1 --query-gpu=timestamp,memory.used --format=csv >memory.csv &
pid=$!
flwr run

kill $pid
