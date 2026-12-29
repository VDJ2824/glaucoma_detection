"""Verified metadata-only source restore and experiment-scoped LR-ASPP Drive handoffs."""
import json
from pathlib import Path
import re
import tempfile

from .lraspp_data import EXPERIMENT,paths,verify
from .segformer_data import write_json
from .unet_data import restore_preparation
from .unet_preflight import restore_assignment_source
from glaucoma.utils.drive_handoff import remote_run_path,sha256_file,_restore


def restore_source(run,transport,drive_root,source_experiment='segformer_b0_v1'):
    restore_preparation(run,transport,drive_root)
    return restore_assignment_source(run,transport,source_experiment,drive_root)


def allowed(p):
    files=[p[k] for k in ('config','source_config','splits','excluded','checkpoint','state','history','epochs')]
    files += [p['metrics']/name for name in ('validation.json','validation_per_image.csv','validation_transforms.json',
        'test.json','test_per_image.csv','test_transforms.json','test_started.json')]
    # Each explicit export retry gets a fresh simple tag, never a recursive upload.
    if p['exports'].is_dir():
        for folder in p['exports'].iterdir():
            if folder.is_dir() and re.fullmatch(r'onnx_[A-Za-z0-9_-]+',folder.name):
                files += [folder/name for name in ('model.onnx','feasibility.json','cpu_comparison.json')]
    return files


def _safe_index(p,index):
    fixed={f.relative_to(p['run']).as_posix() for f in allowed(p)}
    export_root=p['exports'].relative_to(p['run']).as_posix()
    def valid(relative):
        parts=relative.split('/')
        return relative in fixed or (relative.startswith(export_root+'/') and len(parts)==4
            and re.fullmatch(r'onnx_[A-Za-z0-9_-]+',parts[-2]) and parts[-1] in {'model.onnx','feasibility.json','cpu_comparison.json'})
    if not all(valid(r) for r in index):raise ValueError('Unexpected LR-ASPP artifact path')


def publish(run,transport,*,experiment=EXPERIMENT,drive_root='gdrive:artifacts/runs'):
    p,config,_=verify(run,experiment);status='prepared'
    if p['state'].is_file():
        state=json.loads(p['state'].read_text());status='training_incomplete'
        if state['status']=='complete':
            if (state.get('smoke') or state['config_sha256']!=sha256_file(p['config'])
                or state['assignments_sha256']!=sha256_file(p['splits']) or state['best_sha256']!=sha256_file(p['checkpoint'])):
                raise ValueError('Completed LR-ASPP selection differs')
            for key in ('history','epochs'):
                if not p[key].is_file():raise FileNotFoundError(p[key])
            status='trained'
    for split in ('validation','test'):
        report=p['metrics']/f'{split}.json'
        if report.is_file():
            data=json.loads(report.read_text())
            if (status not in {'trained','validated'} or data['best_sha256']!=sha256_file(p['checkpoint'])
                or data['assignments_sha256']!=sha256_file(p['splits'])
                or data['per_image_sha256']!=sha256_file(p['metrics']/f'{split}_per_image.csv')):
                raise ValueError('LR-ASPP evaluation/selection provenance differs')
            status='validated' if split=='validation' else 'test_evaluated'
    index={}
    for file in allowed(p):
        if file.is_file():
            if file.is_symlink() or not file.resolve().is_relative_to(p['run']):raise ValueError('Unsafe LR-ASPP artifact')
            index[file.relative_to(p['run']).as_posix()]=sha256_file(file)
    _safe_index(p,index)
    relative=p['session'].relative_to(p['run']).as_posix();remote=remote_run_path(drive_root,p['run'].name)
    with tempfile.TemporaryDirectory(prefix='lraspp-existing-') as temporary:
        staged=Path(temporary);transport.copy(remote,staged,[relative],'check prior LR-ASPP session')
        if (staged/relative).is_file():
            transport.check(remote,staged,[relative],'verify prior LR-ASPP session');previous=json.loads((staged/relative).read_text())
            rank={'prepared':0,'training_incomplete':1,'trained':2,'validated':3,'test_evaluated':4}
            if (previous.get('notebook')!='12' or previous.get('experiment')!=experiment or previous.get('transfer')!='verified'
                or rank[status]<rank[previous['stage_status']]
                or any(index.get(r)!=h for r,h in previous['artifacts'].items())):
                raise ValueError('Existing remote LR-ASPP evidence differs; preserve it')
    payload=dict(schema=1,notebook='12',experiment=experiment,run_name=p['run'].name,transfer='pending',stage_status=status,
        artifacts=index,source_session09_sha256=config['source_fingerprints']['session09'],
        assignments_sha256=config['assignments_sha256'])
    write_json(p['session'],payload)
    transport.copy(p['run'],remote,index,'upload LR-ASPP artifacts');transport.check(p['run'],remote,index,'verify LR-ASPP artifacts')
    if any(sha256_file(p['run']/r)!=h for r,h in index.items()):raise ValueError('Local files changed; session not published')
    payload['transfer']='verified';write_json(p['session'],payload)
    transport.copy(p['run'],remote,[relative],'publish Notebook 12 session');transport.check(p['run'],remote,[relative],'verify Notebook 12 session')
    with tempfile.TemporaryDirectory(prefix='lraspp-readback-') as temporary:
        transport.copy(remote,temporary,[relative],'read back Notebook 12 session')
        if (Path(temporary)/relative).read_bytes()!=p['session'].read_bytes():raise ValueError('Remote session differs; success not verified')
    print(f'Verified LR-ASPP handoff: {remote}/{relative}; stage_status={status}')
    return payload


def restore(run,transport,*,experiment=EXPERIMENT,drive_root='gdrive:artifacts/runs'):
    p=paths(run,experiment);relative=p['session'].relative_to(p['run']).as_posix();remote=remote_run_path(drive_root,p['run'].name)
    with tempfile.TemporaryDirectory(prefix='lraspp-restore-') as temporary:
        staged=Path(temporary);transport.copy(remote,staged,[relative],'restore Notebook 12 session')
        if not (staged/relative).is_file():raise FileNotFoundError(f'Missing {remote}/{relative}')
        transport.check(remote,staged,[relative],'verify restored Notebook 12 session');payload=json.loads((staged/relative).read_text())
        index=payload.get('artifacts',{});_safe_index(p,index)
        required={p[k].relative_to(p['run']).as_posix() for k in ('config','splits','excluded')}
        if (payload.get('notebook')!='12' or payload.get('experiment')!=experiment or payload.get('run_name')!=p['run'].name
            or payload.get('transfer')!='verified' or not required<=set(index)
            or payload.get('source_session09_sha256')!=sha256_file(p['run']/'sessions/09/session.json')):
            raise ValueError('Unexpected LR-ASPP source/session identity')
        _restore(transport,remote,p['run'],index)
        if p['session'].exists() and p['session'].read_bytes()!=(staged/relative).read_bytes():raise ValueError('Existing local session differs')
        p['session'].parent.mkdir(parents=True,exist_ok=True);p['session'].write_bytes((staged/relative).read_bytes())
    verify(run,experiment)
    return payload
