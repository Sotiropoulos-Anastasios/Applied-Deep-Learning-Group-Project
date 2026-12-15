"""Append saved CNN experiments to the shared CSV registry and regenerate Excel.
Install pandas and xlsxwriter. CSV is canonical; do not edit Excel as a database.
Use one writer at a time, and close the workbook before saving new results.
"""
from pathlib import Path
import json
import pandas as pd

METRICS = ['accuracy','balanced_accuracy','roc_auc','average_precision','sensitivity','specificity','f1','mcc']
# Put performance next to the most useful model and input settings. All remaining fields follow.
COMPARISON = ['run_id','task','cv_mode','model','representation','frequency_domain','input_shape','n_parameters',
              'kernel_size','filters','conv_layers','pool_kernel','pool_stride','pool_stages',
              'adaptive_pool_size','mlp_hidden','grid_search','inner_folds','residual_blocks','scaling','batch_size','lr','scheduler',
              'dropout','weight_decay','weighted_loss','threshold_mode','threshold',
              'accuracy','balanced_accuracy','roc_auc','sensitivity','specificity','n_correct','n_tested']

def workbook_frames(directory):
    directory=Path(directory)
    runs=pd.read_csv(directory/'experiment_results.csv')
    folds=pd.read_csv(directory/'experiment_folds.csv')
    comparison=runs[runs.status.eq('complete')].sort_values(['task','accuracy'],ascending=[True,False])
    comparison=comparison.reindex(columns=COMPARISON+[c for c in runs if c not in COMPARISON])
    layers=[]
    for _,r in runs.iterrows():
        if pd.notna(r.get('layers_json')):
            for i,l in enumerate(json.loads(r['layers_json']),1):
                layers.append(dict(run_id=r.run_id,status=r.status,model=r.model,layer_number=i,**l))
    # Grid-selected architectures vary by outer fold; preserve each actual layer sequence.
    if 'layers_json' in folds:
        for _,f in folds.iterrows():
            if pd.notna(f.get('layers_json')):
                for i,l in enumerate(json.loads(f['layers_json']),1):
                    layers.append(dict(run_id=f.run_id,status='selected outer model',model=f.get('MODEL'),fold=f.fold,layer_number=i,**l))
    notes=pd.DataFrame([
        ('Source of truth','CSV files; Excel is regenerated. Keep a backup before replacing old registries.'),
        ('Comparison','Completed experiments only. All parameters are also available in All runs; Architecture has one row per operation.'),
        ('Historical provenance','Visible notebook settings and saved outputs; metrics are rounded where full predictions were unavailable. Notebooks (9)/(10) are ambiguous copies; (8) is retained with a warning.'),
        ('LOSO history','Both new LOSO runs contain all 65 outcomes. Historical per-epoch curves are not embedded numerically; blank means unavailable. Partial log matches LOSO (4).'),
        ('Representation','Historical global_magnitude = complex_mean = abs(mean(B_e)); mean_magnitude = mean(abs(B_e)); magnitude_std = sample SD; consistency = abs(sum(B_e))/sum(abs(B_e)).'),
        ('Frequency input','Both f1 and f2 axes are reported; sum-frequency constraint is separate. Input shape is C × H × W.'),
        ('Architecture','Main-path convolution count excludes 1 × 1 skip projections. Pool sizes use ceil mode, adaptive pooling retains frequency position.'),
        ('Metrics','Pooled held-out patient predictions; first named class is positive. One-patient LOSO fold AUC and balanced accuracy are undefined.'),
        ('Threshold','Fixed or validation-only tuned. Test patients never select thresholds.'),
        ('Learning rate','lr_used is the rate during that epoch; lr_next is after scheduler.step. Last LR differs from LR at best checkpoint.'),
        ('Scientific caution','Repeated test comparisons are exploratory; use independent validation or nested CV for final selection.'),
        ('Reference','https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html'),
        ('Save','One writer at a time; close Excel before saving. If Excel refresh fails, CSVs remain saved.')],columns=['Topic','Details'])
    frames=[('Comparison',comparison),('All runs',runs),('Fold details',folds),('Architecture',pd.DataFrame(layers)),('Read me',notes)]
    for filename,sheet in [('experiment_grid_trials.csv','Grid trials'),('experiment_grid_selection.csv','Grid selection')]:
        if (directory/filename).exists(): frames.append((sheet,pd.read_csv(directory/filename)))
    return frames

def upsert_csv(path, new, keys):
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    combined = pd.concat([old, new], ignore_index=True).drop_duplicates(keys, keep='last')
    temp = path.with_suffix('.tmp')
    combined.to_csv(temp, index=False, encoding='utf-8-sig')
    temp.replace(path)
    return combined

def regenerate_excel(directory):
    """Excel is a readable view of the CSVs; rerun if Excel was open during logging."""
    directory = Path(directory)
    target = directory/'experiment_results.xlsx'
    tmp = directory/'experiment_results.tmp.xlsx'
    with pd.ExcelWriter(tmp, engine='xlsxwriter', engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as writer:
        for name,df in workbook_frames(directory):
            df.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name]; book=writer.book
            header=book.add_format({'bold':True,'bg_color':'#153A53','font_color':'white','text_wrap':True,'valign':'vcenter'})
            pct=book.add_format({'num_format':'0.0%'})
            dec=book.add_format({'num_format':'0.000'})
            sci=book.add_format({'num_format':'0.0E+00'})
            ws.set_row(0,30); ws.freeze_panes(1,3 if name in ('Comparison','All runs') else 1)
            for j,col in enumerate(df.columns):
                ws.write(0,j,col,header)
                base=col.replace('fold_mean_','').replace('fold_std_','')
                fmt=pct if base in {'accuracy','balanced_accuracy','sensitivity','specificity','f1','average_precision'} else dec if base in {'roc_auc','mcc','val_loss','test_loss','threshold','pos_weight'} else sci if col in {'lr','weight_decay','min_lr'} else None
                width=80 if col=='Details' else 65 if col in {'architecture','layers_json','config_json'} else 42 if col in {'notes','source','data_folder','architecture_provenance'} else 29 if col in {'frequency_domain','input_shape','filters','run_id','task','scaling','status'} else 17
                ws.set_column(j,j,width,fmt)
            if len(df):ws.autofilter(0,0,len(df),len(df.columns)-1)
            if name=='Comparison' and len(df):
                for col in ('accuracy','balanced_accuracy','roc_auc'):
                    j=df.columns.get_loc(col);ws.conditional_format(1,j,len(df),j,{'type':'3_color_scale','min_color':'#F6E4DD','mid_color':'#FFFFFF','max_color':'#A8D9CE'})
    tmp.replace(target)

def register_run(run_folder, registry_dir, *, refresh_excel=True):
    """Import a run's saved config and results; safe to re-import the same directory.
    A partial run remains partial; metrics are calculated from the actual predictions.
    """
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score,
        average_precision_score, confusion_matrix, f1_score, matthews_corrcoef)
    run_folder=Path(run_folder); registry_dir=Path(registry_dir);registry_dir.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((run_folder/'config.json').read_text())
    p=pd.read_csv(run_folder/'out_of_fold_predictions.csv'); f=pd.read_csv(run_folder/'fold_metrics.csv')
    if not len(p) or not p.patient_id.is_unique:raise ValueError('Missing or duplicate held-out patients')
    a,b=cfg['task']; expected=int(cfg.get('n_expected',sum({'AD':36,'CN':29,'FTD':23}[k] for k in (a,b))))
    y=p.y.to_numpy(); pred=p.prediction.to_numpy(); prob=p.score.to_numpy(); both=p.y.nunique()==2
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    mode=cfg.get('threshold_mode','fixed')
    r={k:v for k,v in cfg.items() if isinstance(v,(str,int,float,bool))}
    # Retain every setting, including lists and nested architecture metadata.
    r['config_json']=json.dumps(cfg,ensure_ascii=False)
    if 'layers' in cfg:r['layers_json']=json.dumps(cfg['layers'],ensure_ascii=False)
    if 'input_shape' in cfg:r['input_shape']=' x '.join(map(str,cfg['input_shape'])) if isinstance(cfg['input_shape'],list) else cfg['input_shape']
    r.update(run_id=run_folder.name,status='complete' if len(p)==expected else 'partial',source=str(run_folder),
             dataset='AHEPA',representation=cfg.get('representation','global_magnitude'),task=f'{a} vs {b}',positive_class=a,negative_class=b,
             cv_mode=cfg.get('cv_mode','fivefold'),scheduler=cfg.get('use_scheduler',False),threshold_mode=mode,
             threshold=cfg.get('threshold',.5) if mode=='fixed' else None,n_expected=expected,n_tested=len(p),n_correct=int((y==pred).sum()),
             n_splits=len(f),accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred) if both else None,
             roc_auc=roc_auc_score(y,prob) if both else None,average_precision=average_precision_score(y,prob) if both else None,
             sensitivity=tp/(tp+fn) if tp+fn else None,specificity=tn/(tn+fp) if tn+fp else None,
             f1=f1_score(y,pred,zero_division=0) if both else None,mcc=matthews_corrcoef(y,pred) if both else None,
             median_best_epoch=f.best_epoch.median(),data_folder=cfg.get('run_folder'),
             notes='Metrics calculated from saved held-out predictions; complete only when all expected subjects tested.')
    if 'architecture' not in r and cfg.get('model') in ('shallow','residual') and cfg.get('max_hz') is not None:
        from architecture_metadata import legacy_description
        r.update({k:v for k,v in legacy_description(cfg).items() if k not in r or r[k] is None})
    if 'threshold' not in f: f['threshold']=cfg.get('threshold',.5)
    r.update(threshold_mean=f.threshold.mean(),threshold_min=f.threshold.min(),threshold_max=f.threshold.max(),
             n_train_min=int(f.n_train.min()),n_train_max=int(f.n_train.max()),n_val_min=int(f.n_val.min()),n_val_max=int(f.n_val.max()))
    r.update(tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn),best_epoch_min=int(f.best_epoch.min()),best_epoch_max=int(f.best_epoch.max()),n_test_min=int(f.n_test.min()),n_test_max=int(f.n_test.max()))
    if cfg.get('max_epochs') is not None:r['best_epoch_at_max_count']=int((f.best_epoch==cfg['max_epochs']).sum())
    # Preserve measured LR and training diagnostics when available.
    history_path=run_folder/'learning_curves.csv'
    if history_path.exists():
        h=pd.read_csv(history_path)
        lr_col='lr_used' if 'lr_used' in h else 'lr'
        if lr_col in h and {'fold','epoch'}<=set(h):
            h=h.sort_values(['fold','epoch'])
            for ix,row in f.iterrows():
                part=h[h.fold==row.fold]
                if part.empty:continue
                best=part[part.epoch==row.best_epoch]
                f.loc[ix,'epochs_trained']=int(part.epoch.max())
                f.loc[ix,'lr_initial']=part[lr_col].iloc[0]
                f.loc[ix,'lr_last_used']=part[lr_col].iloc[-1]
                f.loc[ix,'lr_at_best']=best[lr_col].iloc[0] if len(best) else None
                if 'lr_next' in part:f.loc[ix,'lr_after_last']=part.lr_next.iloc[-1];f.loc[ix,'lr_reductions']=int((part.lr_next<part[lr_col]).sum())
            for key in ('epochs_trained','lr_at_best','lr_last_used','lr_reductions'):
                if key in f:r['median_'+key]=float(f[key].median())
    if both:r['accuracy_fixed_0_5']=accuracy_score(y,prob>=.5);r['balanced_accuracy_fixed_0_5']=balanced_accuracy_score(y,prob>=.5)
    for m in METRICS:
        if m in f:r[f'fold_mean_{m}']=f[m].mean();r[f'fold_std_{m}']=f[m].std()
    if cfg.get('grid_search') and 'candidate_id' in f:
        r['selected_candidate_counts']=json.dumps({str(k):int(v) for k,v in f.candidate_id.value_counts().items()})
        r['n_candidates']=len(cfg.get('candidates',[]))
        for col in ['n_parameters','input_shape','frequency_domain','mlp_hidden','adaptive_pool_size','kernel_size','MODEL','REPRESENTATION','SCALING','LR','DROPOUT','BATCH_SIZE','CHANNEL_MODE','INPUT_DOMAIN']:
            if col in f:
                values=f[col].dropna().unique().tolist()
                target={'MODEL':'model','REPRESENTATION':'representation','SCALING':'scaling','LR':'lr','DROPOUT':'dropout','BATCH_SIZE':'batch_size','CHANNEL_MODE':'channel_mode','INPUT_DOMAIN':'domain'}.get(col,col)
                r[target]=values[0] if len(values)==1 else 'varies by fold'
        r['notes'] += ' Grid candidates evaluated on validation only; metrics describe fold-specific selection procedure.'
    f.insert(0,'run_id',r['run_id'])
    upsert_csv(registry_dir/'experiment_results.csv',pd.DataFrame([r]),['run_id'])
    upsert_csv(registry_dir/'experiment_folds.csv',f,['run_id','fold'])
    for filename,keys in [('grid_trials',['run_id','fold','candidate_id','inner_fold']),('grid_selection',['run_id','fold','candidate_id'])]:
        src=run_folder/(filename+'.csv')
        if src.exists():
            g=pd.read_csv(src); g.insert(0,'run_id',r['run_id'])
            upsert_csv(registry_dir/('experiment_'+filename+'.csv'),g,keys)
    if refresh_excel:
        try:regenerate_excel(registry_dir)
        except (PermissionError,ImportError) as exc:print('CSV saved; Excel refresh failed:',exc,'Close Excel/install xlsxwriter, then call regenerate_excel(REGISTRY_DIR).')
    print('Registry saved:',registry_dir,'|',r['status'],'|',len(p),'/',expected,'patients')
    return r
