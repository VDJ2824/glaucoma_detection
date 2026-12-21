"""Rclone security/ordering and synthetic 03 -> 04 contract verification."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
from test_kaggle_session_chain import FakeDrive, drive_case, ROOT
from glaucoma.utils.drive_handoff import (
    RcloneTransport, DriveTransferError, upload_existing_training_run,
    start_notebook, verify_training_handoff, watch_workflow, _validate_index,
)
from glaucoma.utils.notebook_runtime import configure_workspace, save_session


@pytest.fixture
def synthetic_training(tmp_path):
    """Synthetic contracts plus byte stubs; these are NOT trained Keras models."""
    import pandas as pd
    from glaucoma.evaluation.checkpoints import training_manifest_digest,canonical_hash
    from glaucoma.training.artifacts import stage_paths
    from glaucoma.training.trainer import select_best_checkpoint
    images=tmp_path/'input/database';images.mkdir(parents=True)
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,tmp_path/'source','acrima_chain_v1')
    frame=pd.DataFrame([dict(image_id=str(i),image_path=str(images/f'{i}.jpg'),dataset_name='acrima',patient_id='',label=i%2,split=split)
        for i,split in enumerate(('train','train','validation','validation','test','test'))])
    frame.to_csv(cfg['metadata']['output'],index=False)
    digest=training_manifest_digest(frame.astype(str))
    for name in ('mobilenet_v2','efficientnet_b0','resnet50'):
        local=copy.deepcopy(cfg);local['model']['selected']=name
        payload={key:local[key] for key in ('model','training','preprocessing','augmentation','seed')}
        payload['training_validation_manifest_sha256']=digest
        contract_hash=canonical_hash(payload)
        for stage,loss in [('stage1',.2),('stage2',.1)]:
            paths=stage_paths(local,stage)
            for path in paths.values():path.parent.mkdir(parents=True,exist_ok=True)
            paths['best'].write_bytes(f'SYNTHETIC checkpoint {name} {stage}'.encode())
            paths['last'].write_bytes(f'SYNTHETIC last {name} {stage}'.encode())
            paths['state'].write_text(json.dumps(dict(complete=True,best_val_loss=loss,best_epoch=1,contract_hash=contract_hash)))
            paths['contract'].write_text(json.dumps({**payload,'runtime':{'synthetic':True}}))
            paths['history'].write_text('{"loss":[0.2]}');paths['csv'].write_text('epoch,loss\n0,0.2\n')
        selected=select_best_checkpoint(local)
        selected['checkpoint']=f'/original/kaggle/run/checkpoints/core/{name}/stage2/best.keras'
        stage_paths(local,'stage1')['selection'].write_text(json.dumps(selected))
    save_session(cfg,Path(cfg['artifacts']['environment'])/'session.json')
    return cfg,images


def test_existing_03_upload_then_fresh_04_contract_handoff(synthetic_training,tmp_path,monkeypatch):
    cfg,images=synthetic_training
    for key in ('PROJECT_REPO','GLAUCOMA_SESSION'):
        monkeypatch.setenv(key,os.environ.get(key,''))
    run=Path(cfg['artifacts']['root']);remote=FakeDrive(tmp_path/'remote')
    originals={str(p.relative_to(run)):p.read_bytes() for p in run.rglob('*') if p.is_file()}
    from glaucoma.training import trainer
    monkeypatch.setattr(trainer,'train_stage',lambda *a,**k:pytest.fail('No retraining'))
    upload_existing_training_run(run,repo_dir=ROOT,dataset_root=images,transport=remote)
    fresh=start_notebook('04',{},repo_dir=ROOT,dataset_root=images,artifact_root=tmp_path/'fresh',transport=remote)
    result=fresh.verify_training_handoff()
    assert set(result)=={'mobilenet_v2','efficientnet_b0','resnet50'}
    for name,content in originals.items():
        if name!='environment/session.json':assert (fresh.run/name).read_bytes()==content
    assert fresh.cfg['drive_handoff']['notebook']=='03'
    assert Path(fresh.cfg['metadata']['output']).read_bytes()==Path(cfg['metadata']['output']).read_bytes()


@pytest.mark.parametrize('kind',['missing_checkpoint','contract','split','selection'])
def test_actual_provenance_mismatches_stop_import(synthetic_training,tmp_path,kind):
    cfg,images=synthetic_training;run=Path(cfg['artifacts']['root'])
    if kind=='missing_checkpoint':
        (run/'checkpoints/core/resnet50/stage2/last.keras').unlink()
    elif kind=='contract':
        p=run/'checkpoints/core/resnet50/stage2/contract.json';data=json.loads(p.read_text());data['seed']=99;p.write_text(json.dumps(data))
    elif kind=='split':
        p=Path(cfg['metadata']['output']);p.write_bytes(p.read_bytes().replace(b',train',b',test',1))
    else:
        p=run/'metrics/resnet50/selection.json';data=json.loads(p.read_text());data['epoch']=999;p.write_text(json.dumps(data))
    remote=FakeDrive(tmp_path/'remote')
    with pytest.raises((FileNotFoundError,ValueError)):
        upload_existing_training_run(run,repo_dir=ROOT,dataset_root=images,transport=remote)
    assert not remote.calls


def test_secrets_outside_output_permissions_and_sanitized_rclone_error(tmp_path,monkeypatch):
    import glaucoma.utils.drive_handoff as module
    secret='[gdrive]\ntype = drive\ntoken = {"access_token":"DO_NOT_LOG_TOKEN"}\n'
    monkeypatch.setattr(module.shutil,'which',lambda binary:'/fake/rclone')
    seen=[]
    def invoke(args,**kwargs):
        config=Path(args[args.index('--config')+1]);listing=Path(args[args.index('--files-from-raw')+1])
        assert os.stat(config).st_mode & 0o777==0o600
        assert not config.is_relative_to(ROOT) and 'DO_NOT_LOG_TOKEN' in config.read_text()
        assert listing.read_text()=='manifests/acrima_metadata.csv\n'
        assert 'sync' not in args and not any(x.startswith('--delete') for x in args)
        seen.append(config)
        return SimpleNamespace(returncode=1,stderr='HTTP 403 signed-url?token=DO_NOT_LOG_TOKEN',stdout='DO_NOT_LOG_TOKEN')
    monkeypatch.setattr(module.subprocess,'run',invoke)
    transport=RcloneTransport(secret_reader=lambda name:secret)
    with pytest.raises(DriveTransferError,match='HTTP status=403') as caught:
        transport.copy(tmp_path,'gdrive:run',['manifests/acrima_metadata.csv'],'upload artifacts')
    assert 'DO_NOT_LOG_TOKEN' not in str(caught.value) and 'signed-url' not in str(caught.value)
    assert seen and all(not p.exists() for p in seen)


@pytest.mark.parametrize('encoded', [False, True])
def test_rclone_uses_copy_and_hash_check_without_remote_deletion(tmp_path,monkeypatch,encoded):
    import glaucoma.utils.drive_handoff as module
    monkeypatch.setattr(module.shutil,'which',lambda binary:'/fake/rclone')
    commands=[]
    def invoke(args,**kw):
        commands.append(args)
        return SimpleNamespace(returncode=0,stderr='',stdout='')
    monkeypatch.setattr(module.subprocess,'run',invoke)
    secret = '[gdrive]\ntype=drive\ntoken=private\n'
    if encoded:
        import base64
        secret = 'base64:' + base64.b64encode(secret.encode()).decode()
    transport=RcloneTransport(secret_reader=lambda name:secret)
    transport.copy(tmp_path,'gdrive:run',['manifests/a.csv'])
    transport.check(tmp_path,'gdrive:run',['manifests/a.csv'])
    assert [args[1] for args in commands]==['copy','check']
    assert '--checksum' in commands[0] and '--one-way' in commands[1]
    assert all('--size-only' not in args and '--delete-excluded' not in args for args in commands)


@pytest.mark.parametrize('secret', ['[gdrive] type = drive token = PRIVATE', 'base64:PRIVATE!'])
def test_invalid_secret_is_sanitized(secret, monkeypatch):
    import glaucoma.utils.drive_handoff as module
    monkeypatch.setattr(module.shutil, 'which', lambda binary: '/fake/rclone')
    with pytest.raises(DriveTransferError, match='check access and format') as caught:
        with RcloneTransport(secret_reader=lambda name: secret)._credentials():
            pytest.fail('Malformed configuration must not be accepted')
    assert 'PRIVATE' not in str(caught.value)


@pytest.mark.parametrize('prefix', ['', 'base64:'])
@pytest.mark.parametrize('wrapped', [False, True])
def test_explicit_base64_secret_preserves_complete_ini(monkeypatch, prefix, wrapped):
    import base64
    import configparser
    import glaucoma.utils.drive_handoff as module
    monkeypatch.setattr(module.shutil, 'which', lambda name: '/fake/rclone')
    original = '[gdrive]\ntype = drive\nclient_id = synthetic\ntoken = {"access_token":"PRIVATE"}\n'
    value = base64.b64encode(original.encode()).decode()
    if wrapped:
        value = '\n'.join(value[i:i+20] for i in range(0, len(value), 20))
    transport = RcloneTransport(secret_reader=lambda name: ' \n' + prefix + value + '\n ', secret_format='base64')
    with transport._credentials() as path:
        parsed = configparser.ConfigParser(interpolation=None)
        parsed.read(path)
        assert parsed['gdrive']['type'] == 'drive'
        assert parsed['gdrive']['client_id'] == 'synthetic'
        assert parsed['gdrive']['token'] == '{"access_token":"PRIVATE"}'
    assert not path.exists()


@pytest.mark.parametrize('failure', ['read', 'decode', 'parse'])
def test_secret_errors_identify_operation_without_credentials(monkeypatch, failure):
    import base64
    import glaucoma.utils.drive_handoff as module
    monkeypatch.setattr(module.shutil, 'which', lambda name: '/fake/rclone')
    def reader(name):
        if failure == 'read':
            raise RuntimeError('PRIVATE')
        if failure == 'decode':
            return 'base64:PRIVATE!'
        return 'base64:' + base64.b64encode(b'[gdrive] PRIVATE').decode()
    transport = RcloneTransport(secret_reader=reader, secret_format='base64')
    with pytest.raises(DriveTransferError, match=f'{failure.title()} Kaggle Secret') as caught:
        with transport._credentials():
            pytest.fail('Invalid secret accepted')
    assert 'PRIVATE' not in str(caught.value)


def test_prepare_rclone_existing_binary_does_not_install(monkeypatch):
    import glaucoma.utils.drive_handoff as module
    monkeypatch.setattr(module.shutil, 'which', lambda name: '/fake/' + name)
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **kw: pytest.fail('No installation needed'))
    module.ensure_rclone(install_if_missing=True)


@pytest.mark.parametrize('failure', [None, 'update', 'install'])
def test_prepare_rclone_installation_and_failure(monkeypatch, failure):
    import glaucoma.utils.drive_handoff as module
    installed = []
    monkeypatch.setattr(module.shutil, 'which', lambda name: '/fake/' + name if name == 'apt-get' or installed else None)
    calls = []
    def execute(args, **kwargs):
        calls.append(args)
        if failure in args:
            return SimpleNamespace(returncode=42)
        if 'install' in args:
            installed.append(True)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess, 'run', execute)
    if failure:
        with pytest.raises(DriveTransferError, match='Install rclone failed'):
            module.ensure_rclone(install_if_missing=True)
    else:
        module.ensure_rclone(install_if_missing=True)
        assert len(calls) == 2


def test_prepare_rclone_installation_requires_opt_in(monkeypatch):
    import glaucoma.utils.drive_handoff as module
    monkeypatch.setattr(module.shutil, 'which', lambda name: None)
    with pytest.raises(DriveTransferError, match='binary missing'):
        module.ensure_rclone()


@pytest.mark.parametrize('notebook', [f'{i:02d}' for i in range(9)])
def test_all_notebooks_prepare_drive_before_loading_predecessor(notebook):
    import ast
    path = next((ROOT / 'notebooks').glob(notebook + '_*.ipynb'))
    book = json.loads(path.read_text())
    startup = next(''.join(c['source']) for c in book['cells']
                   if c['cell_type'] == 'code' and 'KAGGLE_REPO_REVISION =' in ''.join(c['source']))
    assert startup.index('ensure_rclone(RCLONE_BINARY,') < startup.index('_kg_drive = start_notebook(')
    tree = ast.parse(startup)
    settings = {node.targets[0].id: node.value.value for node in tree.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant)}
    assert settings['RUN_KAGGLE_SETUP'] is False
    assert settings['KAGGLE_RUN_NAME'] == 'acrima_chain_v1'
    assert settings['KAGGLE_RCLONE_SECRET'] == 'RCLONE_CONFIG'
    assert settings['KAGGLE_RCLONE_SECRET_FORMAT'] == 'base64'
    assert 'secret_format=KAGGLE_RCLONE_SECRET_FORMAT' in startup
    assert settings['KAGGLE_INSTALL_RCLONE'] is True
    assert 'Stage status:' in ''.join(book['cells'][-1]['source'])


@pytest.mark.parametrize('path',['../x','manifests/../../x','sessions/00/session.json','data/fundus.jpg','environment/rclone.conf','metrics/.env'])
def test_unsafe_artifact_index_rejected(path):
    with pytest.raises(ValueError):_validate_index({path:'a'*64})


def test_stale_observer_cleanup_remains_safe():
    callbacks=[]
    def register(event,fn):callbacks.append(fn)
    def unregister(event,fn):callbacks.remove(fn)
    shell=SimpleNamespace(events=SimpleNamespace(register=register,unregister=unregister))
    ns={'get_ipython':lambda:shell}
    watch_workflow(ns,[]);watch_workflow(ns,[])
    assert len(callbacks)==1
    callbacks.clear();watch_workflow(ns,[])
    assert len(callbacks)==1


def test_current_notebook_diff_preserves_workflow_cells_and_flags():
    import importlib.util
    spec=importlib.util.spec_from_file_location('drive_audit',ROOT/'scripts/verify_drive_notebook_changes.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report=module.audit('HEAD')
    assert len(report)==9
    assert all(row['all_outputs_metadata_order_flags_preserved'] for row in report)


def test_fresh_00_does_not_inherit_an_old_working_manifest(drive_case):
    start,remote,_=drive_case
    context=start('00')
    Path(context.cfg['metadata']['output']).write_text('old working CSV')
    payload=context.finish({'cfg':context.cfg})
    assert payload['drive_handoff']['manifest'] is None
    assert not any(name.startswith('manifests/') for name in payload['drive_handoff']['artifacts'])


def test_rclone_lists_only_training_files_and_reports_failures(tmp_path,monkeypatch):
    import glaucoma.utils.drive_handoff as module
    monkeypatch.setattr(module.shutil,'which',lambda binary:'/fake/rclone')
    results=[SimpleNamespace(returncode=0,stdout='[{"Path":"checkpoints/core/a/best.keras","IsDir":false}]',stderr=''),
             SimpleNamespace(returncode=1,stdout='DO_NOT_LOG',stderr='googleapi: Error 403 token=DO_NOT_LOG')]
    def invoke(args,**kw):
        assert args[1]=='lsjson' and '--files-only' in args and '--recursive' in args
        assert args.count('--include')==3
        return results.pop(0)
    monkeypatch.setattr(module.subprocess,'run',invoke)
    transport=RcloneTransport(secret_reader=lambda key:'[gdrive]\ntype=drive\ntoken=DO_NOT_LOG\n')
    assert transport.list_training_files('gdrive:run')==['checkpoints/core/a/best.keras']
    with pytest.raises(DriveTransferError,match='list prior training artifacts') as caught:
        transport.list_training_files('gdrive:run')
    assert '403' in str(caught.value) and 'DO_NOT_LOG' not in str(caught.value)


def test_kaggle_notebooks_use_drive_with_temporary_staging_not_working_output():
    import inspect
    import glaucoma.utils.drive_handoff as module
    assert module.DEFAULT_LOCAL_ROOT=='/tmp/glaucoma_artifacts'
    assert inspect.signature(module.start_notebook).parameters['artifact_root'].default=='/tmp/glaucoma_artifacts'
    for path in sorted((ROOT/'notebooks').glob('0[0-8]*.ipynb')):
        book=json.loads(path.read_text())
        code='\n'.join(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code')
        assert 'google.colab' not in code and '/content' not in code and 'COLAB_RELEASE_TAG' not in code
        assert '/kaggle/working/glaucoma_artifacts' not in code and '/kaggle/working/artifacts' not in code
        assert 'gdrive:artifacts/runs' in code
        # Every observed completion fingerprint must still refer to a current cell.
        import hashlib
        fingerprints={hashlib.sha256(''.join(c['source']).strip().encode()).hexdigest() for c in book['cells'] if c['cell_type']=='code'}
        assert set(module.WORKFLOW_HASHES[path.name[:2]]) <= fingerprints


def test_target_folder_id_overrides_only_ephemeral_config(monkeypatch):
    import configparser
    import glaucoma.utils.drive_handoff as module
    original='[gdrive]\ntype=drive\nroot_folder_id=old-base\ntoken=DO_NOT_LOG\n'
    monkeypatch.setattr(module.shutil,'which',lambda binary:'/fake/rclone')
    observed=[]
    def invoke(args,**kwargs):
        config=Path(args[args.index('--config')+1])
        parser=configparser.ConfigParser();parser.read(config)
        observed.append(parser['gdrive']['root_folder_id'])
        return SimpleNamespace(returncode=0,stdout='[]',stderr='')
    monkeypatch.setattr(module.subprocess,'run',invoke)
    transport=RcloneTransport(secret_reader=lambda name:original,
        drive_folder_id='1KQv6urPyguduQPK-JNpZNBXS1ivnkero')
    transport.copy('/tmp/local','gdrive:artifacts/runs/run',['manifests/a.csv'])
    transport.check('/tmp/local','gdrive:artifacts/runs/run',['manifests/a.csv'])
    transport.list_training_files('gdrive:artifacts/runs/run')
    assert observed==['1KQv6urPyguduQPK-JNpZNBXS1ivnkero']*3
    assert 'root_folder_id=old-base' in original


def test_all_notebooks_have_same_drive_folder_and_relative_run_root():
    import ast
    for path in sorted((ROOT/'notebooks').glob('0[0-8]*.ipynb')):
        book=json.loads(path.read_text())
        cell=next(c for c in book['cells'] if c['cell_type']=='code')
        tree=ast.parse(''.join(cell['source']))
        values={target.id:node.value.value for node in tree.body if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant) for target in node.targets if isinstance(target,ast.Name)}
        assert values['KAGGLE_DRIVE_FOLDER_ID']=='1KQv6urPyguduQPK-JNpZNBXS1ivnkero'
        assert values['KAGGLE_DRIVE_ROOT']=='gdrive:artifacts/runs'
        assert values['KAGGLE_RUN_NAME']=='acrima_chain_v1'
