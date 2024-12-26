#!/bin/bash
#SBATCH --time=6:00:00
# Task and memory configuration
#SBATCH --ntasks 400
#SBATCH --cpus-per-task 1
#SBATCH --mem-per-cpu 8G


# Set the partition to submit to (a partition is equivalent to a queue)
#SBATCH -p bii

# charge code
#SBATCH -A nssac_students
#SBATCH --output=slurm/sg%j.out

# Initialize shell for mamba
source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
source $(conda info --base)/etc/profile.d/mamba.sh


# Activate environmen
mamba activate pyg_o_d
module load cuda/11.8.0

total_nodes=487923

srun bash sg_worker.sh $total_nodes
