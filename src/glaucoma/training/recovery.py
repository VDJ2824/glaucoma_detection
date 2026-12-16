"""Checksummed immutable epoch commits with recoverable compatibility files."""
import csv
import hashlib
import json
import os
import shutil
import uuid
import zipfile
from pathlib import Path
from .artifacts import write_json


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic_copy(source,target):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_name(target.name+'.copy-'+uuid.uuid4().hex)
    try:
        shutil.copyfile(source,tmp)
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)


def committed(paths):
    pointer=paths['directory']/'recovery.json'
    if not pointer.exists():return None
    data=json.loads(pointer.read_text());relative=Path(data['generation'])
    if relative.is_absolute() or '..' in relative.parts or len(relative.parts)!=2 or relative.parts[0]!='recovery':
        raise ValueError('Unsafe epoch recovery pointer')
    base=paths['directory']/relative
    if sha(base/'commit.json')!=data['sha256']:raise ValueError('Epoch commit checksum mismatch')
    record=json.loads((base/'commit.json').read_text())
    if set(record['files'])!={'best.keras','last.keras','history.json','epochs.csv','state.json'}:
        raise ValueError('Incomplete epoch commit')
    for name,digest in record['files'].items():
        if sha(base/name)!=digest:raise ValueError(f'Corrupt committed recovery file: {name}')
    return base


def publish(paths,base):
    for name,key in [('best.keras','best'),('last.keras','last'),('history.json','history'),('epochs.csv','csv')]:
        atomic_copy(base/name,paths[key])
    state=json.loads((base/'state.json').read_text())
    finished=paths['directory']/'finished.json'
    if finished.exists():
        final=json.loads(finished.read_text())
        if final.get('generation')==base.name and final.get('contract_hash')==state['contract_hash']:
            state['complete']=True
    write_json(paths['state'],state)
    return state


def commit_epoch(model,paths,state,best_source):
    previous=committed(paths)
    base=paths['directory']/'recovery'/f"epoch_{state['completed_epochs']:06d}-{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    model.save(base/'last.keras')
    shutil.copyfile(best_source,base/'best.keras')
    write_json(base/'history.json',state['history']);write_json(base/'state.json',state)
    with (base/'epochs.csv').open('w',newline='') as stream:
        fields=['epoch',*state['history']];writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for i in range(state['completed_epochs']):
            writer.writerow({'epoch':i,**{k:v[i] for k,v in state['history'].items()}})
    write_json(base/'commit.json',{'files':{name:sha(base/name) for name in ['last.keras','best.keras','history.json','state.json','epochs.csv']}})
    # This single atomic pointer advances the last good epoch. Earlier commits survive failures.
    write_json(paths['directory']/'recovery.json',{'generation':str(base.relative_to(paths['directory'])),'sha256':sha(base/'commit.json')})
    publish(paths,base)
    # Keep the current and immediately preceding committed generation.
    keep={base,previous}
    for old in base.parent.iterdir():
        if old.is_dir() and old not in keep and old.name.startswith('epoch_'):shutil.rmtree(old)
    return base


def finalize(paths):
    base=committed(paths)
    if base:
        state=json.loads((base/'state.json').read_text())
        write_json(paths['directory']/'finished.json',{'generation':base.name,'contract_hash':state['contract_hash']})
        return publish(paths,base)
    state=json.loads(paths['state'].read_text());state['complete']=True;write_json(paths['state'],state)
    return state


def inspect_stage(cfg,stage,*,repair=False,deep=False):
    from .artifacts import stage_paths
    paths=stage_paths(cfg,stage)
    if not paths['directory'].exists() or not any(paths['directory'].iterdir()):
        return {'status':'new','stage':stage,'action':'Construct Stage 1 or load completed Stage 1 for Stage 2.'}
    try:
        base=committed(paths)
        if base and repair:publish(paths,base)
        state=json.loads(((base/'state.json') if base else paths['state']).read_text())
        if base and (paths['directory']/'finished.json').exists():
            final=json.loads((paths['directory']/'finished.json').read_text())
            if final.get('generation')==base.name:
                if final.get('contract_hash')!=state['contract_hash']:raise ValueError('Completion marker contract mismatch')
                state['complete']=True
        contract=json.loads(paths['contract'].read_text())
        digest=hashlib.sha256(json.dumps({k:v for k,v in contract.items() if k!='runtime'},sort_keys=True).encode()).hexdigest()
        if state['contract_hash']!=digest:raise ValueError('Training contract hash mismatch')
        n=state['completed_epochs']
        history=json.loads(((base/'history.json') if base else paths['history']).read_text())
        if n<1 or state['history']!=history or any(len(v)!=n for v in history.values()):raise ValueError('Epoch/history mismatch')
        with ((base/'epochs.csv') if base else paths['csv']).open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        if len(rows)!=n:raise ValueError('CSV has a partial/uncommitted epoch')
        for key in ('best','last'):
            path=base/f'{key}.keras' if base else paths[key]
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:raise ValueError('Checkpoint ZIP CRC failure')
        if deep or (not base and cfg.get('_runtime',{}).get('managed')):
            import tensorflow as tf
            from . import softmax_metrics
            model=tf.keras.models.load_model(base/'last.keras' if base else paths['last'])
            if int(model.optimizer.iterations.numpy())!=state['optimizer_iterations']:raise ValueError('Optimizer/state mismatch')
            if model.name != cfg['model']['selected'] or model.output_shape != (None,2 if 'baseline' in cfg else 1):raise ValueError('Checkpoint model identity/output mismatch')
            del model
            best=tf.keras.models.load_model(base/'best.keras' if base else paths['best'],compile=False)
            if best.name != cfg['model']['selected']:raise ValueError('Best checkpoint identity mismatch')
            del best
        return {'status':'complete' if state['complete'] else 'resumable','stage':stage,'completed_epochs':n,
                'committed_generation':base.name if base else None,
                'action':'Reuse best checkpoint; do not retrain.' if state['complete'] else 'Resume from the verified last committed epoch.'}
    except ImportError as exc:
        raise RuntimeError('Legacy checkpoint verification requires compatible TensorFlow/training dependencies; explicitly install and restart before retrying') from exc
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile) as exc:
        return {'status':'incomplete/corrupt','stage':stage,'reason':str(exc),
                'action':'Preserve this directory. Restore a verified prior snapshot into a separate run location; never delete state to force a restart.'}


from contextlib import contextmanager

@contextmanager
def training_lock(paths):
    marker=paths['directory']/'fit.lock'
    with marker.open('x') as stream:stream.write('Training active; do not export concurrently. A crash may leave a stale lock.\n')
    try:yield
    finally:marker.unlink(missing_ok=True)
