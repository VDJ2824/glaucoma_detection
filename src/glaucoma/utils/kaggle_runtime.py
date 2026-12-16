"""Shared explicit notebook startup for Kaggle, Colab and local execution."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
from .notebook_runtime import configure_workspace, load_session, save_session, relocate_frozen_session
from .run_context import bind_session
from .snapshots import restore_snapshot
from glaucoma.training.artifacts import write_json


def platform():
    return 'kaggle' if os.environ.get('KAGGLE_KERNEL_RUN_TYPE') or Path('/kaggle/working').is_dir() else 'colab' if Path('/content').is_dir() else 'local'


def bootstrap(repo_root,image_root,run_name,*,artifact_root=None,snapshot=None,install=False,legacy_session=None):
    repo=Path(repo_root).resolve();images=Path(image_root).expanduser().resolve()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',run_name):raise ValueError('Use a simple RUN_NAME, identical across notebooks and snapshots')
    if not images.is_dir():raise FileNotFoundError('Set ACRIMA_DIR to the explicit attached image directory (not a Dataset parent or ZIP)')
    required={'yaml':'PyYAML','numpy':'numpy','pandas':'pandas','cv2':'opencv-python-headless','sklearn':'scikit-learn'}
    missing=[label for name,label in required.items() if importlib.util.find_spec(name) is None]
    if install:
        subprocess.run([sys.executable,'-m','pip','install','-r',str(repo/'requirements-training.txt')],check=True)
        raise RuntimeError('Installation requested. Restart the kernel, set INSTALL_DEPENDENCIES=False, then bootstrap again.')
    if missing:raise RuntimeError('Missing dependencies: '+', '.join(missing)+'. Explicitly opt into INSTALL_DEPENDENCIES and restart; compatible Kaggle packages are reused otherwise.')
    default=Path('/kaggle/working/glaucoma_artifacts') if platform()=='kaggle' else Path('/content/drive/MyDrive/glaucoma_detection/artifacts') if platform()=='colab' else repo/'artifacts'
    artifacts=Path(artifact_root or default).resolve();root=artifacts/'runs'/run_name
    if platform()=='colab' and str(artifacts).startswith('/content/drive/') and not Path('/content/drive/MyDrive').is_dir():
        raise RuntimeError('Mount Drive explicitly with MOUNT_DRIVE=True, or select a local ARTIFACT_ROOT; unmounted paths are not persistent Drive storage')
    if str(root).startswith('/kaggle/input/'):raise ValueError('/kaggle/input is read-only; select /kaggle/working/glaucoma_artifacts')
    if root.is_relative_to(images) or images.is_relative_to(root):raise ValueError('Run storage and original image storage must be separate')
    if root.is_relative_to(repo) and not root.is_relative_to(repo/'artifacts'):raise ValueError('Private runs inside the repository must stay under ignored artifacts/')
    session=root/'environment/session.json'
    if snapshot:
        cfg=restore_snapshot(snapshot,artifacts,run_name,images)
    elif session.is_file():
        cfg=load_session(session)
        if not (root/'environment/runtime.json').is_file():raise ValueError('Legacy session found without managed run identity. Import the complete original run with scripts/run_snapshot.py import-legacy first.')
        runtime=json.loads((root/'environment/runtime.json').read_text())
        if runtime['run_name']!=run_name or cfg.get('_runtime',{}).get('run_root')!=str(root):raise ValueError('Existing run identity/path conflict; select the explicit snapshot rather than rebinding another run silently')
        if cfg.get('_runtime',{}).get('image_root')!=str(images):
            cfg=bind_session(cfg,root,images,cfg['metadata']['output'])
            save_session(cfg,session)
    elif legacy_session:
        original=load_session(legacy_session)
        if root.exists() and any(root.iterdir()):raise FileExistsError('Import legacy runs into an empty target; never merge ambiguous outputs')
        raise ValueError('Legacy session import requires its complete run directory. Use scripts/run_snapshot.py import-legacy to inventory/copy it before restoring; session.json alone cannot establish recoverability.')
    else:
        if root.exists() and any(root.iterdir()):raise FileExistsError('Nonempty run lacks a session; preserve it and select an explicit snapshot or fresh run name')
        cfg=configure_workspace(repo/'configs/project.yaml',images,artifacts,run_name)
        cfg=bind_session(cfg,root,images)
        write_json(root/'environment/runtime.json',{'run_name':run_name,'run_id':uuid.uuid4().hex})
        write_json(root/'environment/test-ledger.json',{'policy':'new','attempts':{}})
        save_session(cfg,session)
    # Session activation is atomic; scientific provenance in snapshots is left intact.
    if not (root/'environment/source.json').exists():
        commit=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True)
        dirty=subprocess.run(['git','-C',str(repo),'status','--porcelain'],capture_output=True,text=True)
        write_json(root/'environment/source.json',{'revision':commit.stdout.strip() if commit.returncode==0 else 'attached-source',
                   'dirty':bool(dirty.stdout.strip()),'repository':str(repo),
                   'source_archive':json.loads((repo/'SOURCE_PROVENANCE.json').read_text()) if (repo/'SOURCE_PROVENANCE.json').exists() else None})
    # Original source provenance stays immutable; active runtime source is recorded separately.
    active=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True)
    write_json(root/'environment/active-source.json',{'revision':active.stdout.strip() if active.returncode==0 else 'attached-source',
        'archive':json.loads((repo/'SOURCE_PROVENANCE.json').read_text()) if (repo/'SOURCE_PROVENANCE.json').exists() else None})
    if not (root/'environment/project.yaml').exists():
        from glaucoma.training.recovery import atomic_copy
        atomic_copy(repo/'configs/project.yaml',root/'environment/project.yaml')
    return cfg


def report_stages(cfg,names=None,deep=False):
    import copy
    from glaucoma.training.recovery import inspect_stage
    names=names or ['mobilenet_v2','efficientnet_b0','resnet50']
    rows=[]
    for name in names:
        local=copy.deepcopy(cfg);local['model']['selected']=name
        for stage in ('stage1','stage2'):rows.append({'model':name,**inspect_stage(local,stage,deep=deep)})
    return rows


def execute_training_stage(cfg,stage,*,enabled=False,allow_imagenet=False,baseline=False,verbose=1):
    """New -> explicit initialization; interrupted -> resume; complete -> reuse."""
    if enabled is not True:raise PermissionError('Training disabled')
    from glaucoma.training.recovery import inspect_stage
    from glaucoma.training.trainer import train_stage, recover_best_model
    status=inspect_stage(cfg,stage,repair=True)
    if status['status']=='incomplete/corrupt':raise ValueError(str(status))
    if status['status']=='complete':
        model=recover_best_model(cfg,stage)
        del model
        _complete_records(cfg,stage,baseline)
        from glaucoma.training.artifacts import stage_paths
        return {'action':'reused','stage':stage,'status':status,'checkpoint':str(stage_paths(cfg,stage)['best'])}
    resume=status['status']=='resumable'
    if baseline:
        from glaucoma.baselines.workflow import run_stage
        return run_stage(cfg,stage,enabled=True,resume=resume,allow_imagenet_download=allow_imagenet,verbose=verbose)
    model=None
    if stage=='stage1' and not resume:
        if cfg['model']['weights']=='imagenet' and not allow_imagenet:raise PermissionError('New Stage 1 requires ALLOW_IMAGENET_DOWNLOAD=True')
        from glaucoma.models.factory import build_model
        from glaucoma.utils.reproducibility import set_random_seed
        set_random_seed(cfg['seed']);model=build_model(cfg['model']['selected'],weights=cfg['model']['weights'])
    result=train_stage(cfg,stage,model=model,enabled=True,resume=resume,verbose=verbose)
    _complete_records(cfg,stage,False)
    return result


def require_tensorflow():
    if importlib.util.find_spec('tensorflow') is None:
        raise RuntimeError('TensorFlow is missing. Explicitly install requirements-training.txt, restart the kernel and disable installation before execution.')


def _complete_records(cfg,stage,baseline):
    """Recover derived summaries after a crash between finalization and reporting."""
    from glaucoma.training.artifacts import stage_paths,write_json
    from glaucoma.training.trainer import select_best_checkpoint
    from .run_context import translate
    paths=stage_paths(cfg,stage)
    if not paths['metrics'].exists():
        state=json.loads(paths['state'].read_text());contract=json.loads(paths['contract'].read_text())
        runtime=json.loads((paths['directory']/'resume-runtime.json').read_text()) if (paths['directory']/'resume-runtime.json').exists() else contract['runtime']
        index=state['best_epoch']-1
        write_json(paths['metrics'],{'model_name':cfg['model']['selected'],'stage':stage,
            'best_checkpoint':str(paths['best']),'last_checkpoint':str(paths['last']),
            'best_epoch':state['best_epoch'],'completed_epochs':state['completed_epochs'],
            'best_val_loss':state['best_val_loss'],'best_epoch_metrics':{k:v[index] for k,v in state['history'].items()},
            'history_path':str(paths['history']),'contract_hash':state['contract_hash'],
            'tensorflow_version':runtime['tensorflow'],'keras_version':runtime['keras']})
    if not baseline:
        selection=select_best_checkpoint(cfg)
        if selection['complete']:write_json(paths['selection'],translate(selection,cfg,reverse=True))
