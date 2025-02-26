#!/bin/env bash
#

for i in {350..375}
do
  echo "Processing $i"
  python fl_explainer/run_simulation.py fl_explainer.fn fl_explainer.fn -b process-pool --num-workers 6 --run-id "$i" --fl-algorithm FedAvg --partitioner Square
  echo "Finished $i"
done
