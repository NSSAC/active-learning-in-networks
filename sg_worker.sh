#!/bin/bash

total_nodes=$1

# Get current task ID (0 to ntasks-1) and total number of tasks
worker=$SLURM_PROCID
num_workers=$SLURM_NTASKS

# Calculate step size
step_size=$(( (total_nodes + num_workers - 1) / num_workers ))

# Calculate start and end for this specific worker
start=$((worker * step_size))
end=$((start + step_size))


# Make sure end doesn't exceed total_nodes
if [ $end -gt $total_nodes ]; then
    end=$total_nodes
fi

echo "Worker: $worker/$num_workers doing nodes $start-$end out of the total $total_nodes"

# Execute command for this worker's portion
python sg_main.py --source "Panama Papers" --output_file sg/panama --start_node $start --end_node $end --worker_num $worker
