"""Exact Notebook 11 assignment import; no split creation or cutoff estimation."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .segformer_data import CLASSES,MEAN,STD,preparation_source,validate_assignments,write_json
from .segformer_workflow import DEFAULT_SETTINGS as SEGFORMER_SETTINGS,paths as source_paths
from glaucoma.utils.drive_handoff import sha256_file,remote_run_path

EXPERIMENT='lraspp_mobilenetv3_v1'
SMALL_CUP_CUTOFF=0.08727388641313731
COUNTS={'train':260,'validation':47,'test':173}
RECIPE_KEYS=('input_size','batch_size','epochs','learning_rate','weight_decay','patience','seed',
             'loss','dice_weight','class_weights','augmentation')


def paths(run,experiment=EXPERIMENT):
    run=Path(run).resolve();remote_run_path('gdrive:artifacts/runs',experiment)
    if not experiment.startswith('lraspp_mobilenetv3_'):raise ValueError('Use a separate lraspp_mobilenetv3_* namespace')
    return dict(run=run,experiment=experiment,config=run/f'environment/{experiment}/config.json',
        source_config=run/f'environment/{experiment}/source_segformer_config.json',
        splits=run/f'manifests/{experiment}/assignments.csv',excluded=run/f'manifests/{experiment}/excluded.csv',
        checkpoint=run/f'checkpoints/segmentation/{experiment}/best.pt',
        state=run/f'metrics/{experiment}/training.json',metrics=run/f'metrics/{experiment}',
        history=run/f'histories/{experiment}/history.json',epochs=run/f'histories/{experiment}/epochs.csv',
        exports=run/f'exports/{experiment}',session=run/f'sessions/12/{experiment}/session.json')


def _source_contract(run,source_config,expected_hash):
    if source_config is None or not Path(source_config).is_file():
        if not expected_hash:raise FileNotFoundError('Provide Notebook 11 source config.json or explicitly pin its saved assignments_sha256; never trust a newly computed CSV hash')
        return None,copy.deepcopy(SEGFORMER_SETTINGS),expected_hash,dict(
            cutoff=SMALL_CUP_CUTOFF,quantile=0.25,definition='frozen Notebook 11 TRAIN cup/full-disc area ratio cutoff',training_count=260)
    source=json.loads(Path(source_config).read_text())
    _,_,fingerprints=preparation_source(run,accept_exclusions=True,check_paths=False)
    if (source.get('schema')!=2 or source.get('source_notebook')!='09' or source.get('classes')!=CLASSES
        or source.get('source_fingerprints')!=fingerprints or source.get('counts')!=COUNTS
        or source.get('run_name')!=Path(run).name):
        raise ValueError('Notebook 11 config/source/partition/class provenance mismatch')
    normalization=source.get('normalization',{})
    if normalization.get('mean')!=MEAN or normalization.get('std')!=STD:
        raise ValueError('Source RGB normalization differs from selected backbone normalization')
    recipe=source['settings']
    if recipe['loss']!='ce_dice' or recipe['class_weights'] is not None or recipe['dice_weight']!=1.0:
        raise ValueError('Expected Notebook 11 unweighted CE + foreground Dice recipe')
    cutoff=source['small_cup']
    if not np.isclose(cutoff['cutoff'],SMALL_CUP_CUTOFF,rtol=0,atol=1e-14) or cutoff['training_count']!=260:
        raise ValueError('Source small-cup cutoff differs from frozen 0.08727388641313731')
    if expected_hash and expected_hash!=source['assignments_sha256']:
        raise ValueError('Explicit assignment hash differs from Notebook 11 config')
    return source,recipe,source['assignments_sha256'],copy.deepcopy(cutoff)


def prepare(run,image_root,mask_root,*,experiment=EXPERIMENT,source_experiment='segformer_b0_v1',
            assignments_csv=None,source_config=None,expected_hash=None,accept_exclusions=False,source_revision=None):
    p=paths(run,experiment)
    valid,excluded,fingerprints=preparation_source(run,image_root,mask_root,accept_exclusions=accept_exclusions)
    if p['config'].exists():
        _,config,frame=verify(run,experiment)
        if config['source_experiment']!=source_experiment:raise ValueError('Existing source experiment differs')
        if assignments_csv is not None and sha256_file(assignments_csv)!=config['assignments_sha256']:
            raise ValueError('Explicit local CSV differs from frozen LR-ASPP assignments')
        if expected_hash and expected_hash!=config['assignments_sha256']:raise ValueError('Assignment hash changed')
        if source_config is not None and sha256_file(source_config)!=config['source_config_sha256']:
            raise ValueError('Source config changed; preserve the existing experiment')
        return config,frame
    if any(p[k].exists() for k in ('splits','excluded','state','history')) or p['checkpoint'].parent.exists():
        raise FileExistsError('Existing unrecorded LR-ASPP artifacts; preserve them')
    defaults=source_paths(run,source_experiment)
    csv=Path(assignments_csv) if assignments_csv is not None else defaults['splits']
    source_file=Path(source_config) if source_config is not None else defaults['config']
    if not csv.is_file():raise FileNotFoundError(f'Missing exact Notebook 11 assignment CSV: {csv}; restore metadata or provide local CSV')
    source,recipe,digest,cutoff=_source_contract(run,source_file,expected_hash)
    if source and source['experiment']!=source_experiment:raise ValueError('Source experiment identity differs')
    if sha256_file(csv)!=digest:raise ValueError('Assignment CSV hash differs from saved Notebook 11 assignments')
    frame=pd.read_csv(csv,keep_default_na=False)
    if validate_assignments(frame,valid)!=COUNTS:raise ValueError('Expected 260 train / 47 validation / 173 test')
    settings={key:copy.deepcopy(recipe[key]) for key in RECIPE_KEYS}
    excluded_text=excluded.to_csv(index=False)
    config=dict(schema=1,notebook='12',experiment=experiment,run_name=p['run'].name,
        source_experiment=source_experiment,source_revision=source_revision,source_fingerprints=fingerprints,
        source_config_sha256=sha256_file(source_file) if source else None,
        recipe_provenance='verified source config' if source else 'Notebook 11 documented defaults; explicit assignment hash; source config unavailable',
        assignments_sha256=digest,exclusions_sha256=hashlib.sha256(excluded_text.encode()).hexdigest(),
        counts=COUNTS,classes=CLASSES,settings=settings,small_cup=cutoff,
        normalization=dict(mean=MEAN,std=STD,source='selected ImageNet backbone; no crop or second rescale'),
        selection='maximize mean validation original-coordinate raw disc/cup Dice; first maximum',
        prediction='raw argmax; full disc = rim OR cup',official_test_coverage=dict(included=173,official=174,excluded=1))
    p['splits'].parent.mkdir(parents=True,exist_ok=True);p['splits'].write_bytes(csv.read_bytes());p['excluded'].write_text(excluded_text)
    if source:
        p['source_config'].parent.mkdir(parents=True,exist_ok=True);p['source_config'].write_bytes(source_file.read_bytes())
    write_json(p['config'],config)
    return config,frame


def verify(run,experiment=EXPERIMENT):
    p=paths(run,experiment);config=json.loads(p['config'].read_text())
    valid,_,fingerprints=preparation_source(run,accept_exclusions=True,check_paths=False)
    if (config.get('notebook')!='12' or config['experiment']!=experiment or config['run_name']!=p['run'].name
        or config['classes']!=CLASSES or config['source_fingerprints']!=fingerprints
        or not np.isclose(config['small_cup']['cutoff'],SMALL_CUP_CUTOFF,rtol=0,atol=1e-14)):
        raise ValueError('LR-ASPP identity/class/source/cutoff provenance mismatch')
    for key,digest in (('splits',config['assignments_sha256']),('excluded',config['exclusions_sha256'])):
        if sha256_file(p[key])!=digest:raise ValueError(f'Frozen LR-ASPP {key} changed')
    if config['source_config_sha256'] and sha256_file(p['source_config'])!=config['source_config_sha256']:
        raise ValueError('Copied source config changed')
    _,recipe,_,cutoff=_source_contract(run,p['source_config'] if config['source_config_sha256'] else None,config['assignments_sha256'])
    if config['settings']!={key:recipe[key] for key in RECIPE_KEYS} or config['small_cup']!=cutoff:
        raise ValueError('LR-ASPP recipe/cutoff differs from the frozen Notebook 11 contract')
    frame=pd.read_csv(p['splits'],keep_default_na=False)
    if validate_assignments(frame,valid)!=COUNTS or config['counts']!=COUNTS:raise ValueError('Frozen split IDs/counts changed')
    return p,config,frame
