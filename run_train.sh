#!/bin/bash
#SBATCH --job-name=cvgl_d10
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=8
#SBATCH -C gmem80

mkdir -p slurm_logs

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

cd /home/aeternum/Research2/CVGL_D10

python main.py

echo "End: $(date)"
