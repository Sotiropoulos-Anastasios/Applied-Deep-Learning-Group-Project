"""Explicitly generate new CAUEEG splits, in collaborator format (not their exact assignments)."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from caueeg_common import RUN_FOLDER, PERSON_MAP, SPLIT_DIR, GROUP_ORDER, cohort, read_collaborator_fivefold

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--split-dir',type=Path,default=SPLIT_DIR)
    args=p.parse_args()
    out=args.split_dir
    if out.exists() and any(out.glob('*.csv')):
        raise FileExistsError(f'{out} already contains CSVs. Refusing to overwrite existing assignments.')
    d,verified=cohort(RUN_FOLDER,require_identity=True,groups=GROUP_ORDER,person_map=PERSON_MAP)
    if not verified or not d.person_key.is_unique or set(d.diagnosis)!=set(GROUP_ORDER) or d.diagnosis.value_counts().min()<5:
        raise ValueError('Need at least five verified independent people in EACH of Dementia, FTD and Normal.')
    d=d.sort_values('id').reset_index(drop=True)
    d['dataset']='caueeg'; d['group']=d.diagnosis; d['fold']=-1
    for i,(_,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=args.seed).split(d,d.group)):
        d.loc[test,'fold']=i
    out.mkdir(parents=True,exist_ok=True)
    d[['dataset','id','person_key','group','fold']].to_csv(out/'caueeg_subject_5fold.csv',index=False)
    for i in range(5):
        t=d.copy(); t['split']=np.where(t.fold==i,'test',np.where(t.fold==(i+1)%5,'val','train'))
        t[['dataset','id','person_key','split']].to_csv(out/f'caueeg_fold{i}_train_val_test.csv',index=False)
    for task in [('Dementia','Normal'),('Dementia','FTD'),('FTD','Normal')]:
        _,_,audit=read_collaborator_fivefold(RUN_FOLDER,task,out)
        print(task); print(audit.to_string(index=False))
    print('Saved NEW fixed CAUEEG splits, seed',args.seed,'at',out)
