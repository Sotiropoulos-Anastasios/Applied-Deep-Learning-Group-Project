#!/bin/bash
set -euo pipefail
# Run once. The modules below are listed by Aristotle's PyTorch docs; check module avail if unavailable.
module load gcc/13.2.0-i python/3.11
python -m venv "$HOME/.venvs/caueeg"
source "$HOME/.venvs/caueeg/bin/activate"
python -m pip install --upgrade pip
# CUDA 12.4 build matches the documented cluster driver; works on CPU too.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'numpy<2.3' pandas h5py matplotlib 'scipy>=1.11' 'scikit-learn>=1.3' 'mne>=1.6' ipykernel nbformat nbclient nbconvert xlsxwriter
python -m ipykernel install --user --name caueeg --display-name 'CAUEEG (Aristotle)'
python -m pip freeze > "$(dirname "$(realpath "$0")")/environment-lock.txt"
