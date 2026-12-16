#!/bin/bash
#SBATCH --job-name=CAUEEG_MIL
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=caueeg_mil_%j.out
#SBATCH --error=caueeg_mil_%j.err
set -euo pipefail
cd "${CAUEEG_MIL_CODE_DIR:-/home/e/eczss/EEG_CODES/bispectrum/caueeg_aristotle_mil}"
case "${1:-E5}" in
 E5) notebook=CAUEEG_ResidualCNN_GatedAttentionMIL_E5.ipynb ;;
 E8) notebook=CAUEEG_ResidualCNN_GlobalLocalFusionMIL_E8.ipynb ;;
 *) echo 'Usage: sbatch submit_caueeg_mil_gpu.sh E5|E8' >&2; exit 2 ;;
esac
module load gcc/13.2.0-i python/3.11
source "$HOME/.venvs/caueeg/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CAUEEG_REQUIRE_CUDA=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__,torch.cuda.get_device_name(0)); print(torch.ones(1,device="cuda"))'
python check_caueeg_splits.py
python -u run_notebook.py "$notebook"
