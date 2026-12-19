#!/bin/bash
#SBATCH --job-name=CAUEEG_ANALYSIS
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=caueeg_analysis_%j.out
#SBATCH --error=caueeg_analysis_%j.err
set -euo pipefail
cd "${CAUEEG_MIL_CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
module load gcc/13.2.0-i python/3.11
source "$HOME/.venvs/caueeg/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1
# Pass any one of the three analysis notebooks as the sbatch script's argument.
python -u run_notebook.py --kernel caueeg "experiments/${1:-caueeg_bispectrum_advanced_group_analysis.ipynb}"
