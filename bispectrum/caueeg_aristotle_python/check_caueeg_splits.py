"""Validate the supplied exact collaborator splits against actual MATLAB exports."""
from caueeg_common import RUN_FOLDER, SPLIT_DIR, read_collaborator_fivefold

if __name__ == '__main__':
    cohort, _, audit = read_collaborator_fivefold(RUN_FOLDER, ('Dementia','Normal'), SPLIT_DIR)
    print(audit.round(2).to_string(index=False))
    print('Evaluation unit:', cohort.attrs.get('evaluation_unit'))
    print('Preflight passed. All assigned HDF5 files and diagnoses match.')
