#!/bin/bash
#SBATCH --job-name=CAUEEG_CNN
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=caueeg_cnn_%j.out
#SBATCH --error=caueeg_cnn_%j.err
set -euo pipefail
cd "${CAUEEG_MIL_CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
module load gcc/13.2.0-i python/3.11
source "$HOME/.venvs/caueeg/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CAUEEG_REQUIRE_CUDA=1 PYTHONUNBUFFERED=1
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__,torch.cuda.get_device_name(0)); print(torch.ones(1,device="cuda"))'
python -u run_notebook.py --kernel caueeg experiments/caueeg_global_bispectrum_cnn_grid_v4.ipynb
