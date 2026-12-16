"""Explicit private, versioned run snapshots. No publishing or shutdown hooks."""
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path
from .notebook_runtime import load_session, save_session, relocate_frozen_session
from .run_context import bind_session
from glaucoma.training.artifacts import write_json

SCHEMA=1


def digest(payload):return hashlib.sha256(payload).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def allowed(relative,include_explanations=False):
    p=Path(relative);parts=p.parts
    if p.is_absolute() or '..' in parts or not parts:return False
    if any(x.startswith('.') or x.endswith(('.tmp','.pending.keras','.tmp.keras')) for x in parts):return False
    suffix=p.suffix
    if parts[0]=='environment':
        return len(parts)==2 and (p.name in {'session.json','canonical-session.json','runtime.json','source.json','test-ledger.json','restored.json','active-source.json','project.yaml'} or re.fullmatch(r'baseline-vgg(16|19)\.json',p.name) or re.fullmatch(r'test-attempt-[0-9a-f]{64}\.json',p.name))
    if parts[0]=='manifests':return len(parts)==2 and suffix=='.csv'
    if parts[0]=='checkpoints':
        return len(parts)>=4 and parts[1]=='core' and parts[2] in {'mobilenet_v2','efficientnet_b0','resnet50'} and parts[3] in {'stage1','stage2'} and p.name in {'best.keras','last.keras','state.json','contract.json','recovery.json','commit.json','history.json','epochs.csv','finished.json','trainability.json','resume-runtime.json'}
    if parts[0]=='histories':return len(parts)==4 and parts[1] in {'mobilenet_v2','efficientnet_b0','resnet50'} and parts[2] in {'stage1','stage2'} and p.name in {'history.json','epochs.csv'}
    if parts[0]=='metrics':return len(parts)==3 and parts[1] in {'mobilenet_v2','efficientnet_b0','resnet50'} and p.name in {'stage1.json','stage2.json','selection.json','training_history.png'}
    if parts[0]=='baselines':
        if len(parts)<4 or parts[1] not in {'vgg16','vgg19'}:return False
        if parts[2]=='checkpoints':return parts[3] in {'stage1','stage2'} and p.name in {'best.keras','last.keras','state.json','contract.json','recovery.json','commit.json','history.json','epochs.csv','finished.json','trainability.json','resume-runtime.json'}
        if parts[2]=='histories':return len(parts)==5 and parts[3] in {'stage1','stage2'} and p.name in {'history.json','epochs.csv'}
        if parts[2]=='metrics':return p.name in {'stage1.json','stage2.json','selection.json','training_history.png','selected_before_test.json','private_predictions.csv','metrics.json','resnet50_comparison.json','evaluation.png','complete.json'}
    if parts[0]=='phase4':
        return len(parts)>=3 and p.name in {'validation_predictions.json','predefined_protocol.json','frozen_ensemble.json','test_started.json','test_complete.json','aligned_predictions.csv','all_strategy_predictions.csv','individual_strategy_predictions.csv','prediction_disagreement.csv','metrics.json','metrics_comparison.csv','roc_points.csv','confusion_matrices.png','roc_curves.png','weight_search.csv','disagreement_summary.json','mobilenet_v2.csv','efficientnet_b0.csv','resnet50.csv'}
    if include_explanations and parts[0]=='heatmaps':
        return 'phase5' in parts and (p.name in {'analysis.json','selected_examples.json','explanation.json','comparison.png','complete.json'} or re.fullmatch(r'(mobilenet_v2|efficientnet_b0|resnet50|equal_heatmap_fusion|weighted_heatmap_fusion)_(native|image|canvas|overlay)\.(npy|png)',p.name))
    return False


def _validate_training(root,repair=False):
    from glaucoma.training.recovery import inspect_stage
    sessions=[root/'environment/session.json',*root.glob('environment/baseline-vgg*.json')]
    for session in sessions:
        if not session.exists():continue
        original=load_session(session)
        cfg=bind_session(original,root,original['datasets'][original['datasets']['selected']]['root'])
        names=[cfg['model']['selected']] if 'baseline' in cfg else ['mobilenet_v2','efficientnet_b0','resnet50']
        for name in names:
            cfg['model']['selected']=name
            for stage in ('stage1','stage2'):
                result=inspect_stage(cfg,stage,repair=repair)
                if result['status']=='incomplete/corrupt':raise ValueError(f'{name}/{stage}: {result}')
    # Frozen Phase 4 handoffs must be complete and unchanged; no model/image access.
    from glaucoma.evaluation.workflow import load_frozen, _read_validation_record
    for path in root.glob('phase4/*/validation_predictions.json'):_read_validation_record(path.parent)
    for path in root.glob('phase4/*/frozen_ensemble.json'):load_frozen(path.parent)


def export_snapshot(run_root,destination,*,include_explanations=False):
    root=Path(run_root).resolve();target=Path(destination).resolve()
    if str(target).startswith('/kaggle/input/'):raise ValueError('/kaggle/input is read-only; export under /kaggle/working')
    if target.exists():raise FileExistsError('Use a new versioned snapshot filename; previous snapshots are retained')
    if target.is_relative_to(root):raise ValueError('Save snapshots outside the live run directory')
    if not (root/'environment/session.json').is_file():raise FileNotFoundError('Missing environment/session.json; initialize/restore the run first')
    if list(root.rglob('fit.lock')):raise ValueError('Training lock present. Stop active fit first; inspect stale crash locks explicitly before export.')
    if not list((root/'manifests').glob('*.csv')):
        raise ValueError('No frozen manifest in the run. Prepare/import the original manifest before exporting an experiment snapshot.')
    _validate_training(root,repair=True)
    files=[]
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('Symlinks are not supported in snapshots')
        if p.is_file() and allowed(p.relative_to(root),include_explanations):
            if 'recovery' in p.relative_to(root).parts and not (p.parent/'commit.json').exists():continue
            files.append(p)
    if not (root/'environment/source.json').is_file():raise ValueError('Missing source provenance; bootstrap the run before export')
    for p in files:
        if p.suffix in {'.json','.yaml'}:
            def check(value):
                if isinstance(value,dict):
                    for k,v in value.items():
                        if (k.lower() in {'api_key','password','access_token','refresh_token','private_key','kaggle_key'} or k.lower().endswith('_api_key')) and v:
                            raise ValueError('Credential-like field in snapshot JSON: '+p.name)
                        check(v)
                elif isinstance(value,list):
                    for v in value:check(v)
            if p.suffix=='.yaml':
                import yaml
                check(yaml.safe_load(p.read_text()))
            else:
                check(json.loads(p.read_text()))
    inventory=[{'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in files]
    session=load_session(root/'environment/session.json')
    info={'schema_version':SCHEMA,'snapshot_id':uuid.uuid4().hex,'run_name':root.name,
          'run_id':json.loads((root/'environment/runtime.json').read_text())['run_id'],
          'original_run_root':str(root),'include_explanations':bool(include_explanations),
          'privacy':'PRIVATE: checkpoints and image-linked predictions; optional Grad-CAM contains retinal imagery. No raw dataset images or credentials.',
          'files':inventory,'source':json.loads((root/'environment/source.json').read_text())}
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.name+'.partial-'+uuid.uuid4().hex)
    try:
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            archive.writestr('snapshot.json',json.dumps(info,sort_keys=True,indent=2))
            for item in inventory:
                path=root/item['path'];archive.write(path,'run/'+item['path'])
                if file_hash(path)!=item['sha256']:raise ValueError('Run changed during export; stop work and export again at a recovery point')
        verify_snapshot(temporary)
        os.replace(temporary,target)
    finally:temporary.unlink(missing_ok=True)
    return {'path':str(target),'snapshot_id':info['snapshot_id'],'files':len(inventory),'sha256':file_hash(target),
            'durability':'Local file only. Save/reattach a PRIVATE Kaggle Dataset version or saved notebook output and verify it before stopping.'}


def verify_snapshot(path):
    path=Path(path)
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate snapshot ZIP entries')
        if 'snapshot.json' not in names:raise ValueError('Not a complete run snapshot: select the private run ZIP, not the source archive')
        info=json.loads(archive.read('snapshot.json'))
        if info.get('schema_version')!=SCHEMA or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',info.get('run_name','')):raise ValueError('Unsupported snapshot/run identity')
        entries=info['files'];expected={'snapshot.json',*('run/'+i['path'] for i in entries)}
        if len(entries)!=len({i['path'] for i in entries}) or set(names)!=expected:raise ValueError('Partial/uninventoried snapshot entries')
        required={'environment/session.json','environment/runtime.json','environment/source.json'}
        if not required.issubset({i['path'] for i in entries}):raise ValueError('Missing snapshot identity/configuration')
        for item in entries:
            if not allowed(item['path'],info['include_explanations']):raise ValueError('Disallowed snapshot file')
            mode=archive.getinfo('run/'+item['path']).external_attr>>16
            if mode & 0o170000 == 0o120000:raise ValueError('Symlink ZIP entry')
            payload=archive.read('run/'+item['path'])
            if len(payload)!=item['bytes'] or digest(payload)!=item['sha256']:raise ValueError('Snapshot checksum mismatch: '+item['path'])
        runtime=json.loads(archive.read('run/environment/runtime.json'))
        if runtime['run_id']!=info['run_id'] or runtime['run_name']!=info['run_name']:raise ValueError('Snapshot run identity mismatch')
    return info


def _choose_snapshot(path):
    p=Path(path).resolve()
    if p.is_file():return p
    if p.is_dir():
        candidates=list(p.rglob('*.zip'))
        if len(candidates)==1:return candidates[0]
        raise ValueError('Snapshot mount must contain exactly one ZIP, or select the exact versioned ZIP path')
    raise FileNotFoundError('Attach a private snapshot and set its explicit ZIP path/mount')


def restore_snapshot(snapshot,artifact_root,run_name,image_root):
    if not Path(image_root).is_dir():raise FileNotFoundError('Attach ACRIMA and select its actual image directory before restore')
    source=_choose_snapshot(snapshot);info=verify_snapshot(source)
    if run_name!=info['run_name']:raise ValueError('Snapshot run name differs; preserve run identity rather than silently renaming it')
    target=(Path(artifact_root).resolve()/'runs'/run_name)
    repo=Path(__file__).resolve().parents[3]
    if target.is_relative_to(repo) and not target.is_relative_to(repo/'artifacts'):raise ValueError('Private restores inside the repository must use ignored artifacts/')
    if target.is_relative_to(Path(image_root).resolve()):raise ValueError('Writable output cannot be inside dataset input')
    if str(target).startswith('/kaggle/input/'):raise ValueError('/kaggle/input is read-only; use /kaggle/working')
    receipt=target/'environment/restored.json'
    if target.exists() and any(target.iterdir()):
        if receipt.is_file():
            prior=json.loads(receipt.read_text())
            if prior['snapshot_id']==info['snapshot_id'] and prior['source_sha256']==file_hash(source):
                # Never replace newer usable outputs on repeat restore.
                runtime=json.loads((target/'environment/runtime.json').read_text())
                if runtime['run_id']!=info['run_id']:raise ValueError('Conflicting live run identity')
                _validate_training(target)
                active=load_session(target/'environment/session.json')
                if prior['image_root']!=str(Path(image_root).resolve()):
                    active=bind_session(active,target,image_root,active['metadata']['output'])
                    save_session(active,target/'environment/session.json')
                    prior['image_root']=str(Path(image_root).resolve());write_json(receipt,prior)
                return active
        raise FileExistsError('Conflicting/nonempty writable run. Preserve it; restore into an empty artifact root with the same run name.')
    target.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.restore-',dir=target.parent))
    try:
        with zipfile.ZipFile(source) as archive:
            for item in info['files']:
                p=staging/item['path'];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(archive.read('run/'+item['path']))
        original=load_session(staging/'environment/session.json')
        old=info['original_run_root'];bindings=[(old,str(target))]
        # No checksums, manifests, training contracts or frozen records are rewritten.
        manifest_old=original['metadata']['output']
        try:relative=Path(manifest_old).relative_to(old)
        except ValueError:
            candidates=list((staging/'manifests').glob('*metadata.csv'))
            if len(candidates)!=1:raise ValueError('Cannot resolve frozen manifest unambiguously')
            relative=candidates[0].relative_to(staging)
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0]!='manifests':raise ValueError('Unsafe manifest location in snapshot session')
        manifest=target/relative
        cfg,_=relocate_frozen_session(staging/'environment/session.json',staging/relative,
                                      image_root,artifact_root,run_name,preserve_manifest=True)
        cfg=bind_session(cfg,target,image_root,manifest,bindings=bindings)
        for p in staging.glob('phase4/*/frozen_ensemble.json'):
            frozen=json.loads(p.read_text())
            cfg['_runtime']['original_flat_image_root']=frozen['inference_contract']['flat_image_root']
            break
        else:
            for p in staging.glob('phase4/*/validation_predictions.json'):
                cfg['_runtime']['original_flat_image_root']=json.loads(p.read_text())['inference_contract']['flat_image_root'];break
        _validate_training(staging)
        # Validate manifest structure without stat'ing or opening test images.
        if not (staging/relative).is_file():raise ValueError('Snapshot lacks its frozen manifest')
        from glaucoma.evaluation.checkpoints import read_manifest
        read_manifest(staging/relative)
        save_session(cfg,staging/'environment/session.json')
        write_json(staging/'environment/restored.json',{'snapshot_id':info['snapshot_id'],'source_sha256':file_hash(source),'image_root':str(Path(image_root).resolve())})
        ledger_path=staging/'environment/test-ledger.json'
        ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {'attempts':{}}
        ledger.update(policy='requires_resolution',reason='A snapshot may predate a later test attempt. Audit independently saved versions before authorizing unrecorded attempts.')
        write_json(ledger_path,ledger)
        if target.exists():target.rmdir() # empty directory only; never replace usable outputs
        os.replace(staging,target)
        return cfg
    finally:
        if staging.exists():shutil.rmtree(staging)


def resolve_test_history(cfg,*,confirmation,note):
    if confirmation!='I audited all private run versions and resolved unrecorded test attempts' or len(note.strip())<20:
        raise ValueError('Explicit audit confirmation and a meaningful independent evidence/resolution note required')
    path=Path(cfg['_runtime']['run_root'])/'environment/test-ledger.json'
    ledger=json.loads(path.read_text());ledger.update(policy='resolved',resolution_note=note)
    write_json(path,ledger)


def reserve_test_attempt(cfg,key):
    if not cfg.get('_runtime',{}).get('managed'):return # original unmanaged callers retain their existing local gate
    path=Path(cfg['_runtime']['run_root'])/'environment/test-ledger.json'
    ledger=json.loads(path.read_text())
    if ledger['policy'] not in ('new','resolved'):
        raise PermissionError('Restored test history is uncertain. Audit independently saved versions, then explicitly resolve_test_history; never infer freshness from an older snapshot.')
    if key in ledger['attempts']:raise FileExistsError('This test protocol was already started; preserve the one-attempt gate')
    # Exclusive marker is authoritative if a process fails before ledger update.
    marker=path.parent/('test-attempt-'+digest(key.encode())+'.json')
    with marker.open('x') as stream:json.dump({'key':key},stream)
    ledger['attempts'][key]={'status':'started'};write_json(path,ledger)


def import_legacy_run(source_root,session_path,artifact_root,run_name,*,baseline_root=None,include_explanations=False):
    """Copy a complete selected legacy run into the same standardized identity."""
    source=Path(source_root).resolve();original=load_session(session_path)
    if Path(original['artifacts']['root']).name!=run_name:raise ValueError('Preserve the original session run name for legacy import')
    target=Path(artifact_root).resolve()/'runs'/run_name
    if target.exists():raise FileExistsError('Legacy import requires an empty target; no merges/overwrites')
    target.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.legacy-',dir=target.parent))
    try:
        for p in source.rglob('*'):
            if p.is_symlink():raise ValueError('No symlinked legacy artifacts')
            if p.is_file() and allowed(p.relative_to(source),include_explanations):
                out=staging/p.relative_to(source);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
        manifest=Path(original['metadata']['output'])
        if not manifest.is_file():
            matches=list(source.glob('manifests/*metadata.csv'))
            if len(matches)!=1:raise FileNotFoundError('Select complete legacy run including its original frozen manifest')
            manifest=matches[0]
        copied=staging/'manifests'/manifest.name;copied.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(manifest,copied)
        save_session(original,staging/'environment/session.json')
        runtime_path=staging/'environment/runtime.json'
        if runtime_path.exists():
            if json.loads(runtime_path.read_text())['run_name']!=run_name:raise ValueError('Legacy run identity conflict')
        else:
            write_json(runtime_path,{'run_name':run_name,'run_id':uuid.uuid4().hex,'legacy_import':True})
        if not (staging/'environment/source.json').exists():write_json(staging/'environment/source.json',{'revision':'unknown legacy source; original contracts/runtime retained','legacy_root':str(source)})
        write_json(staging/'environment/test-ledger.json',{'policy':'requires_resolution','attempts':{},'reason':'Legacy history may be incomplete; audit separately saved versions.'})
        if baseline_root:
            base=Path(baseline_root)
            for model in ('vgg16','vgg19'):
                origin=base/model
                if not origin.is_dir():continue
                for p in origin.rglob('*'):
                    rel=Path('baselines')/model/p.relative_to(origin)
                    if p.is_file() and allowed(rel,include_explanations):
                        out=staging/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
                contracts=list(origin.glob('checkpoints/*/contract.json'))
                if not contracts:raise ValueError('Baseline import needs saved contract.json')
                contract=json.loads(contracts[0].read_text());context=dict(original)
                for key in ('model','training','preprocessing','augmentation','seed','baseline'):context[key]=contract[key]
                context=__import__('copy').deepcopy(context);context['checkpoints']['baselines']=str(base.resolve())
                save_session(context,staging/f'environment/baseline-{model}.json')
        _validate_training(staging)
        os.replace(staging,target)
        return target
    finally:
        if staging.exists():shutil.rmtree(staging)
