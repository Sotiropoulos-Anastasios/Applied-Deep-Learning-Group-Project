"""Cluster paths and verified recording/person identity. No EEG data are modified."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(os.environ.get('CAUEEG_PROJECT_ROOT', '/home/e/eczss/EEG_CODES/bispectrum'))
RUN_FOLDER = Path(os.environ.get('CAUEEG_RUN_FOLDER', str(PROJECT_ROOT / 'epoch_bispectrum_2026-12-11_09-19-16_caueeg_old')))
CODE_DIR = Path(__file__).resolve().parent
DEMOGRAPHICS = Path(os.environ.get('CAUEEG_DEMOGRAPHICS', '/home/e/eczss/EEG_CODES/Ptes_project_ALL - 2026-07-August/1) Preprocessing_EEG_lab_v3/0) NEW_ARISTOTLE/Our_Preprocessing_CAUEEG_old_2026-08-08_162010/demographics_combined.csv'))
PERSON_MAP = Path(os.environ.get('CAUEEG_PERSON_MAP', str(CODE_DIR / 'caueeg_person_map.csv')))
GROUP_ORDER = ('Dementia', 'Normal', 'FTD')

def canonical_electrode(name):
    k = str(name).strip().casefold()
    if k.endswith('-avg'): k = k[:-4]
    return {'t7':'t3','t8':'t4','p7':'t5','p8':'t6'}.get(k,k)

def scalar(h,key,default=None):
    a = np.asarray(h.attrs.get(key, default))
    if a.size != 1: raise ValueError(f'{key}: not scalar')
    v = a.reshape(-1)[0]
    return v.decode() if isinstance(v,bytes) else v.item() if isinstance(v,np.generic) else v

def discover(run=RUN_FOLDER, groups=GROUP_ORDER):
    """Return completed HDF5 recording IDs and original diagnosis labels."""
    run=Path(run)
    if not run.is_dir(): raise FileNotFoundError(run)
    rows=[]; incomplete=[]
    for path in sorted(run.rglob('bispectrum_*.h5')):
        with h5py.File(path,'r') as h:
            if str(scalar(h,'dataset','CAUEEG')).casefold()!='caueeg': raise ValueError(f'Wrong dataset: {path}')
            if int(scalar(h,'complete',0)) != 1:
                incomplete.append(str(path)); continue
            group=str(scalar(h,'group','Unknown')).strip()
            if group not in groups: continue
            pid=int(scalar(h,'patient_id'))
            rows.append(dict(id=pid,diagnosis=group,path=str(path),n_epochs=int(scalar(h,'num_epochs'))))
    if incomplete: print('Incomplete HDF5 files skipped:',len(incomplete))
    d=pd.DataFrame(rows)
    if d.empty: raise ValueError(f'No complete files for {groups} in {run}')
    if not d.id.is_unique: raise ValueError('Duplicate recording ID in result directory')
    print('Completed recordings:',d.diagnosis.value_counts().to_dict())
    print('Partial files:',len(list(run.rglob('*.h5.partial'))))
    return d.sort_values('id').reset_index(drop=True)

def cohort(run=RUN_FOLDER, require_identity=False, groups=GROUP_ORDER, person_map=PERSON_MAP):
    """Use one deterministic recording per verified person; no identity guesses.

    Without mapping, descriptive viewers may show recordings, not independent patients.
    A mapping must be derived from verified source metadata; realID is not assumed a person ID.
    """
    d=discover(run,groups)
    person_map=Path(person_map)
    if DEMOGRAPHICS.exists():
        meta=pd.read_csv(DEMOGRAPHICS,dtype={'realID':str})
        if {'newID','disease','realID'} <= set(meta):
            meta=meta[['newID','disease','realID']].rename(columns={'newID':'id'})
            d=d.merge(meta,on='id',how='left',validate='one_to_one')
            if d.disease.isna().any() or not d.diagnosis.eq(d.disease).all(): raise ValueError('HDF5/demographics diagnosis mismatch')
            missing=meta[meta.disease.isin(groups)&~meta.id.isin(d.id)]
            if len(missing): print(f'WARNING: {len(missing)} expected recordings have no completed file; results describe available recordings only.')
    if not person_map.exists():
        template=CODE_DIR/'caueeg_person_map_template.csv'
        if not template.exists():
            t=d[['id','diagnosis']+(['realID'] if 'realID' in d else [])].copy()
            t['person_key']=''; t.to_csv(template,index=False)
        msg=f'No verified person map at {person_map}. Fill {template} from authoritative person-level metadata and save as caueeg_person_map.csv. Never assume realID/newID equals a unique person.'
        if require_identity: raise ValueError(msg)
        print('WARNING:',msg,'Descriptive results are RECORDING-level only.')
        return d,False
    m=pd.read_csv(person_map,dtype={'person_key':str},keep_default_na=False)
    if not {'id','person_key'}<=set(m): raise ValueError('Person map must contain id,person_key')
    if not m.id.is_unique: raise ValueError('Duplicate id in person map')
    m['person_key']=m.person_key.str.strip()
    d=d.merge(m[['id','person_key']],on='id',how='left',validate='one_to_one')
    if d.person_key.isna().any() or d.person_key.eq('').any(): raise ValueError('Missing verified person_key for completed recordings')
    if d.groupby('person_key').diagnosis.nunique().gt(1).any(): raise ValueError('Conflicting diagnoses within person; resolve clinical labels before using cohort')
    # Select lowest recording ID without using EEG values, duration or classifier performance.
    chosen=d.sort_values('id').drop_duplicates('person_key').copy()
    print(f'Using {len(chosen)} distinct people from {len(d)} recordings (lowest ID per person).')
    return chosen.reset_index(drop=True),True

def make_fivefold(master, task, seed=42):
    """Reproducible rotating 60/20/20 split on the verified unique-person cohort."""
    d=master[master.diagnosis.isin(task)].copy().sort_values('id').reset_index(drop=True)
    if d.diagnosis.nunique()!=2 or d.diagnosis.value_counts().min()<5: raise ValueError('Need at least five verified people per class for fivefold')
    assert d.person_key.is_unique
    d['fold']=-1
    for fold,(_,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(d,d.diagnosis)):
        d.loc[test,'fold']=fold
    tables={}; audit=[]
    for fold in range(5):
        t=d.copy(); t['split']=np.where(t.fold==fold,'test',np.where(t.fold==(fold+1)%5,'val','train')); t['y']=(t.diagnosis==task[0]).astype(int)
        for part in ('train','val','test'):
            s=t[t.split==part]; assert s.y.nunique()==2
            audit.append(dict(fold=fold,split=part,n=len(s),positive=int(s.y.sum()),negative=int((1-s.y).sum()),percent=100*len(s)/len(t)))
        tables[fold]=t
    return d,tables,pd.DataFrame(audit)

OFFICIAL_SPLIT = Path(os.environ.get('CAUEEG_OFFICIAL_SPLIT','/home/e/eczss/EEG_DATASETS/caueeg-dataset/dementia-no-overlap.json'))

def official_holdout(run, task, split_path=OFFICIAL_SPLIT):
    """Use the dataset authors' published no-overlap split. Unit = recording.

    This is a fixed benchmark, not fivefold/LOSO or a guarantee of unique people
    within each partition. It does not manufacture person IDs.
    """
    import json
    if not DEMOGRAPHICS.exists(): raise FileNotFoundError(f'Need recording-ID crosswalk: {DEMOGRAPHICS}')
    if not Path(split_path).is_file(): raise FileNotFoundError(f'Need official no-overlap file: {split_path}; or choose verified-person fivefold/LOSO.')
    raw=json.loads(Path(split_path).read_text())
    def serial(x):
        # Official serial is the EDF recording number, often padded with zeros.
        s=str(x).strip()
        if s.endswith('.edf'): s=s[:-4]
        if not s.isdecimal(): raise ValueError(f'Invalid CAUEEG recording serial: {x!r}')
        return str(int(s))
    rows=[]
    for name,key in [('train','train_split'),('val','validation_split'),('test','test_split')]:
        part=raw[key]
        if not isinstance(part,list): raise ValueError(f'Unexpected official JSON structure for {key}')
        rows.extend(dict(serial=serial(item['serial'] if isinstance(item,dict) else item),split=name) for item in part)
    splits=pd.DataFrame(rows)
    if not splits.serial.is_unique: raise ValueError('Duplicate recording serial in official split')
    meta=pd.read_csv(DEMOGRAPHICS,dtype={'realID':str})[['newID','disease','realID']].rename(columns={'newID':'id'})
    meta=meta[meta.disease.isin(task)].copy();meta['serial']=meta.realID.map(serial)
    if not meta.id.is_unique or not meta.serial.is_unique: raise ValueError('Ambiguous MATLAB newID / EDF serial crosswalk')
    d=discover(run,task).merge(meta,on='id',how='left',validate='one_to_one')
    if d.serial.isna().any() or not d.diagnosis.eq(d.disease).all(): raise ValueError('Missing or inconsistent demographics crosswalk')
    expected=meta.merge(splits,on='serial',how='inner',validate='one_to_one')
    missing=expected[~expected.id.isin(d.id)]
    if len(missing): print(f'WARNING: {len(missing)} task recordings in the benchmark are missing from the completed HDF5 exports.')
    d=d.merge(splits,on='serial',how='inner',validate='one_to_one').sort_values('id').reset_index(drop=True)
    # Compatibility field for V4's prediction table only; this is NOT a person ID.
    d['person_key']='recording:'+d.serial;d['y']=(d.diagnosis==task[0]).astype(int);d['fold']=0
    audit=[]
    for name in ['train','val','test']:
        p=d[d.split==name]
        if p.y.nunique()!=2: raise ValueError(f'{name}: both task classes required; inspect available benchmark recordings')
        audit.append(dict(fold=0,split=name,n=len(p),positive=int(p.y.sum()),negative=int((1-p.y).sum()),percent=100*len(p)/len(d)))
    print('Official no-overlap benchmark subset. Recording-level results; no inferred person identity.')
    print('Source:',split_path)
    return d,{0:d.copy()},pd.DataFrame(audit)


SPLIT_DIR = Path(os.environ.get('CAUEEG_SPLIT_DIR', str(CODE_DIR / 'caueeg_splits')))

def _read_expanded_fivefold(run, task, split_dir=SPLIT_DIR):
    """Read exact CAUEEG assignments, never infer identities from numeric IDs.

    CSV id must be MATLAB HDF5 patient_id/newID. person_key must be verified.
    All three groups share one master assignment. For patient-level evaluation,
    select the lowest assigned recording ID per person after verifying all splits.
    """
    split_dir=Path(split_dir)
    files=[split_dir/'caueeg_subject_5fold.csv']+[split_dir/f'caueeg_fold{i}_train_val_test.csv' for i in range(5)]
    missing=[str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing CAUEEG-specific fivefold CSVs: '+', '.join(missing)+'. Copy the collaborator CAUEEG files here, or explicitly run python make_caueeg_splits.py with a verified person map. AHEPA CSVs are not valid for CAUEEG.')
    def read(path, fields):
        t=pd.read_csv(path,dtype={'dataset':str,'person_key':str},keep_default_na=False)
        if not set(fields)<=set(t): raise ValueError(f'{path}: required columns {fields}')
        if t.empty or not t.dataset.str.strip().str.casefold().eq('caueeg').all(): raise ValueError(f'{path}: only dataset=caueeg is accepted')
        ids=pd.to_numeric(t.id,errors='raise')
        if not np.isfinite(ids).all() or not (ids==np.floor(ids)).all() or (ids<1).any(): raise ValueError(f'{path}: invalid id')
        t['id']=ids.astype(int);t['person_key']=t.person_key.str.strip()
        if not t.id.is_unique or t.person_key.eq('').any(): raise ValueError(f'{path}: duplicate id or missing person_key')
        if t.person_key.str.casefold().str.startswith('ahepa:').any(): raise ValueError(f'{path}: AHEPA identity in CAUEEG file')
        return t
    m=read(files[0],['dataset','id','person_key','group','fold'])
    f=pd.to_numeric(m.fold,errors='raise')
    if not f.isin(range(5)).all(): raise ValueError('Master fold must be 0..4')
    m['fold']=f.astype(int)
    # Do not silently interpret AD as the broader Dementia group.
    m['diagnosis']=m.group.astype(str).str.strip().str.casefold().map({g.casefold():g for g in GROUP_ORDER})
    if m.diagnosis.isna().any(): raise ValueError('CAUEEG master group must be Dementia, FTD or Normal. Resolve clinical labels explicitly; do not reuse A/C/F codes.')
    if m.groupby('person_key').fold.nunique().gt(1).any(): raise ValueError('A person is assigned to multiple master folds')
    if m.groupby('person_key').diagnosis.nunique().gt(1).any(): raise ValueError('Conflicting diagnoses within a person')
    base=m.set_index('id').sort_index()
    tables={}
    for i,path in enumerate(files[1:]):
        t=read(path,['dataset','id','person_key','split']).set_index('id').sort_index()
        if not t.index.equals(base.index) or not t.person_key.equals(base.person_key): raise ValueError(f'{path}: IDs or person keys differ from master')
        expected=np.where(base.fold==i,'test',np.where(base.fold==(i+1)%5,'val','train'))
        if not np.array_equal(t.split.to_numpy(),expected): raise ValueError(f'{path}: assignments do not match collaborator rotation')
        if t.groupby('person_key').split.nunique().gt(1).any(): raise ValueError(f'{path}: person leakage')
        tables[i]=t.split
    # Validate independently provided person map when present, without requiring it twice.
    if PERSON_MAP.is_file():
        pm=pd.read_csv(PERSON_MAP,dtype={'person_key':str},keep_default_na=False)
        if not {'id','person_key'}<=set(pm) or not pm.id.is_unique: raise ValueError('Invalid verified person map')
        j=m.merge(pm[['id','person_key']],on='id',how='left',suffixes=('','_verified'),validate='one_to_one')
        if j.person_key_verified.isna().any() or not j.person_key.eq(j.person_key_verified.str.strip()).all(): raise ValueError('Split person keys differ from verified person map')
    d=discover(run,task)
    requested=m[m.diagnosis.isin(task)].copy()
    missing=set(requested.id)-set(d.id)
    if missing: raise ValueError(f'{len(missing)} assigned task recordings lack completed HDF5 files (first IDs: {sorted(missing)[:20]})')
    extra=set(d.id)-set(requested.id)
    if extra: print(f'NOTE: {len(extra)} completed task recordings are outside the collaborator master cohort and will not be used.')
    d=requested.merge(d,on='id',suffixes=('','_h5'),validate='one_to_one')
    if not d.diagnosis.eq(d.diagnosis_h5).all(): raise ValueError('HDF5 diagnosis differs from split master')
    d=d.drop(columns=['diagnosis_h5'])
    # Existing notebook is one observation per person. Preserve their fold exactly.
    chosen=d.sort_values('id').drop_duplicates('person_key').reset_index(drop=True)
    if len(chosen)!=len(d): print(f'Patient-level evaluation: selected lowest assigned recording ID for each person ({len(chosen)} of {len(d)} recordings).')
    chosen['y']=(chosen.diagnosis==task[0]).astype(int)
    result={}; audit=[]
    for i in range(5):
        t=chosen.copy(); t['split']=t.id.map(tables[i])
        for part in ('train','val','test'):
            a=t[t.split==part]
            if a.y.nunique()!=2: raise ValueError(f'Fold {i} {part}: both task classes are required')
            audit.append(dict(fold=i,split=part,n=len(a),positive=int(a.y.sum()),negative=int((1-a.y).sum()),percent=100*len(a)/len(t)))
        result[i]=t
    print('Verified fivefold CSV rotation, recording IDs, labels and supplied person keys:',split_dir)
    return chosen,result,pd.DataFrame(audit)


# The supplied collaborator keys use the CAUEEG original serial format. The
# MATLAB HDF5 patient_id is newID, NOT necessarily that serial. Join via demographics.
SPLIT_ID_COLUMN = os.environ.get('CAUEEG_SPLIT_ID_COLUMN', 'realID')
REQUIRE_VERIFIED_PERSON_MAP = os.environ.get('CAUEEG_REQUIRE_VERIFIED_PERSON_MAP', '0') == '1'

def _serial(value):
    import re
    s = str(value).strip()
    if s.lower().endswith('.edf'): s = s[:-4]
    if not re.fullmatch(r'[0-9]+', s):
        raise ValueError(f'Invalid numeric CAUEEG serial: {value!r}')
    return int(s)

def read_collaborator_fivefold(run, task, split_dir=SPLIT_DIR):
    """Use the supplied master assignments unchanged (no new random split).

    The source CSV calls its key person_key; without a separately verified
    identity map we can only establish recording-level disjointness.
    """
    split_dir = Path(split_dir)
    master_path = split_dir / 'caueeg_subject_5fold.csv'
    m = pd.read_csv(master_path, dtype={'person_key': str}, keep_default_na=False)
    if {'dataset','id','group'} <= set(m.columns):
        # Preserve compatibility with the explicitly generated, verified-person format.
        d, tables, audit = _read_expanded_fivefold(run, task, split_dir)
        d.attrs['identity_verified'] = True
        d.attrs['evaluation_unit'] = 'person (expanded verified-person split format)'
        return d, tables, audit
    if set(m.columns) != {'person_key','label','fold'} or m.empty:
        raise ValueError('Expected the supplied CAUEEG master: person_key,label,fold')
    if not m.person_key.str.fullmatch(r'caueeg:[0-9]+').all() or not m.person_key.is_unique:
        raise ValueError('Invalid or duplicate collaborator CAUEEG keys')
    m['serial'] = m.person_key.str.split(':').str[1].map(_serial)
    if not m.serial.is_unique: raise ValueError('Duplicate numeric serial in split master')
    for col,allowed in [('label',{0,1}),('fold',set(range(5)))]:
        v = pd.to_numeric(m[col], errors='raise')
        if set(v) != allowed: raise ValueError(f'Invalid or missing {col} values in master: {set(v)}')
        m[col] = v.astype(int)
    # Confirm every derived split matches the original master, including all labels.
    for i in range(5):
        f = split_dir / f'caueeg_fold{i}_train_val_test.csv'
        t = pd.read_csv(f, dtype={'person_key':str}, keep_default_na=False)
        if not {'person_key','label','fold','split'} <= set(t) or not t.person_key.is_unique:
            raise ValueError(f'Invalid split file {f}')
        b = m.set_index('person_key').sort_index(); t = t.set_index('person_key').sort_index()
        expected = np.where(b.fold==i,'test',np.where(b.fold==(i+1)%5,'val','train'))
        if (not b.index.equals(t.index) or not b.label.equals(t.label) or
            not b.fold.equals(t.fold) or not np.array_equal(expected,t.split.to_numpy())):
            raise ValueError(f'{f} does not preserve the collaborator master rotation')
    if not DEMOGRAPHICS.is_file():
        raise FileNotFoundError(f'Missing MATLAB ID crosswalk: {DEMOGRAPHICS}')
    meta = pd.read_csv(DEMOGRAPHICS, dtype={'realID':str}, keep_default_na=False)
    if not {'newID','realID','disease'} <= set(meta):
        raise ValueError('demographics_combined.csv must contain newID,realID,disease')
    if SPLIT_ID_COLUMN not in ('realID','newID'):
        raise ValueError('CAUEEG_SPLIT_ID_COLUMN must be realID or newID')
    meta['id'] = meta.newID.map(_serial)
    meta['serial'] = meta[SPLIT_ID_COLUMN].map(_serial)
    meta['diagnosis'] = meta.disease.str.strip()
    if not meta.id.is_unique: raise ValueError('Duplicate MATLAB newID in demographics')
    meta = meta[meta.serial.isin(m.serial)].copy()
    if not meta.serial.is_unique: raise ValueError('Ambiguous collaborator serial to MATLAB newID crosswalk')
    d = m.merge(meta[['id','serial','diagnosis','realID']], on='serial', how='left', validate='one_to_one', indicator=True)
    if not d._merge.eq('both').all():
        missing = d.loc[d._merge!='both','person_key'].tolist()
        raise ValueError(f'{len(missing)} split keys missing from demographics using {SPLIT_ID_COLUMN}: {missing[:12]}. Verify key namespace with collaborator; do not guess.')
    d = d.drop(columns='_merge'); d['id'] = d.id.astype(int)
    # This particular master is binary. Never guess label direction from class counts.
    label_groups = d.groupby('label').diagnosis.agg(lambda x: sorted(set(x))).to_dict()
    if any(len(v)!=1 for v in label_groups.values()) or set(d.diagnosis) != {'Dementia','Normal'}:
        raise ValueError(f'Expected binary Dementia/Normal mapping; actual mapping {label_groups}. Confirm collaborator labels and key namespace before training.')
    if set(task)!=set(d.diagnosis):
        raise ValueError(f'This collaborator master covers {sorted(set(d.diagnosis))}, not {task}. Supply a matching split for FTD comparisons.')
    print('Validated collaborator label mapping:',label_groups, '| ID crosswalk:',SPLIT_ID_COLUMN)
    h5 = discover(run,task)
    missing = sorted(set(d.id)-set(h5.id))
    if missing:
        raise ValueError(f'{len(missing)} collaborator recordings have no complete HDF5 export (first MATLAB newIDs: {missing[:20]}). No assigned recording is silently removed.')
    extra = set(h5.id)-set(d.id)
    if extra: print(f'Excluding {len(extra)} HDF5 recordings outside the supplied cohort.')
    d = d.merge(h5,on='id',suffixes=('','_h5'),validate='one_to_one')
    if not d.diagnosis.eq(d.diagnosis_h5).all(): raise ValueError('HDF5 diagnosis differs from demographics')
    d = d.drop(columns='diagnosis_h5').sort_values('id').reset_index(drop=True)
    # The original collaborator key is preserved in predictions. It may identify
    # a recording rather than a true person; do not deduplicate or change folds.
    verified = False
    if PERSON_MAP.is_file():
        pm = pd.read_csv(PERSON_MAP,dtype={'person_key':str},keep_default_na=False)
        if not {'id','person_key'} <= set(pm) or not pm.id.is_unique:
            raise ValueError('Verified person map must have unique id,person_key')
        d = d.merge(pm[['id','person_key']].rename(columns={'person_key':'verified_person_key'}),on='id',how='left',validate='one_to_one')
        if d.verified_person_key.isna().any() or d.verified_person_key.str.strip().eq('').any():
            raise ValueError('Verified person map does not cover all collaborator recordings')
        d['verified_person_key'] = d.verified_person_key.str.strip()
        if d.groupby('verified_person_key').fold.nunique().gt(1).any():
            raise ValueError('Verified person appears in different collaborator folds. Request corrected splits; never silently reassign.')
        verified=True
    elif REQUIRE_VERIFIED_PERSON_MAP:
        raise FileNotFoundError(f'Independent patient verification requested but missing {PERSON_MAP}')
    else:
        print('WARNING: original serials are unique, but true person identities are not verified. Recording-level evaluation; person leakage cannot be excluded.')
    d['y'] = (d.diagnosis==task[0]).astype(int)
    tables={}; audit=[]
    for i in range(5):
        t=d.copy();t['split']=np.where(t.fold==i,'test',np.where(t.fold==(i+1)%5,'val','train'))
        for part in ('train','val','test'):
            a=t[t.split==part]
            if a.y.nunique()!=2: raise ValueError(f'Fold {i} {part} lacks both classes')
            audit.append(dict(fold=i,split=part,n=len(a),positive=int(a.y.sum()),negative=int((1-a.y).sum()),percent=100*len(a)/len(t)))
        tables[i]=t
    d.attrs['identity_verified']=verified
    d.attrs['evaluation_unit']='recording (person-disjoint verified map)' if verified else 'recording (collaborator split; person identity unverified)'
    print('Preserved exact collaborator folds:',len(d),'recordings from',master_path)
    return d,tables,pd.DataFrame(audit)
