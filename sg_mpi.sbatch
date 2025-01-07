#!/bin/bash
#SBATCH --time=6:00:00
# Task and memory configuration
#SBATCH --ntasks 100
#SBATCH --cpus-per-task 1
#SBATCH --mem-per-cpu 4G


# Set the partition to submit to (a partition is equivalent to a queue)
#SBATCH -p bii

# charge code
#SBATCH -A nssac_students
#SBATCH --output=/home/nmm2uy/icij/slurm/sg%j.out

# Initialize shell for mamba
source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
source $(conda info --base)/etc/profile.d/mamba.sh


# Activate environmen
mamba activate pyg_o_d
module load cuda/11.8.0
module load openmpi
export OMPI_MCA_pml="^ucx"
export OMPI_MCA_osc="^ucx"
export OMPI_MCA_btl_openib_allow_ib=0
export OMPI_MCA_btl="^openib"

export UCX_TLS=tcp
export UCX_WARN_UNUSED_ENV_VARS=n
export UCX_IB_FORK_INIT=n

command="$@"
echo "Params: $command"
srun --kill-on-bad-exit=1 python /home/nmm2uy/icij/sg_main_mpi.py $command
#srun --kill-on-bad-exit=1 python sg_main_mpi.py --edges_file ~/icij-data/ --output sg/panama_mpi_32.csv --sample_size 32 
