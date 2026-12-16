"""Fresh-kernel simulations, private snapshots and tiny CPU epoch recovery."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pandas as pd
import pytest
from glaucoma.utils.kaggle_runtime import bootstrap, execute_training_stage
from glaucoma.utils.notebook_runtime import save_session, load_session
from glaucoma.utils.snapshots import export_snapshot, restore_snapshot, verify_snapshot, reserve_test_attempt, resolve_test_history
from glaucoma.training.artifacts import stage_paths
from glaucoma.training.recovery import inspect_stage, committed

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def run_case(tmp_path,image_factory):
    images=tmp_path/'input/acrima';images.mkdir(parents=True)
    rows=[]
    for split in ['train','validation','test']:
        for i in range(2):
            p=image_factory(f'input/acrima/{split}{i}.png',seed=i)
            rows.append(dict(dataset_name='acrima',image_id=p.name,image_path=str(p),patient_id='',label=i,split=split))
    cfg=bootstrap(ROOT,images,'same-run',artifact_root=tmp_path/'working/glaucoma_artifacts')
    cfg['training']['stage1']['epochs']=2;cfg['training']['stage2']['epochs']=1
    cfg['training']['batch_size']=2;cfg['model']['weights']=None
    pd.DataFrame(rows).to_csv(cfg['metadata']['output'],index=False)
    save_session(cfg,Path(cfg['artifacts']['environment'])/'session.json')
    return cfg,images


def snapshot(cfg,tmp_path,name='run-v1.zip'):
    return Path(export_snapshot(cfg['artifacts']['root'],tmp_path/name)['path'])


def test_readonly_snapshot_integrity_idempotency_conflicts_and_changed_mount(run_case,tmp_path):
    cfg,images=run_case;original_manifest=Path(cfg['metadata']['output']).read_bytes()
    # Unrelated files, raw images and credentials never enter the export.
    root=Path(cfg['artifacts']['root']);(root/'.env').write_text('SECRET=do-not-export')
    (root/'raw.jpg').write_bytes(b'private');(root/'unrelated.json').write_text('{}')
    p=snapshot(cfg,tmp_path);p.chmod(0o444)
    with zipfile.ZipFile(p) as z:assert not any(n.endswith(('.env','raw.jpg','unrelated.json')) for n in z.namelist())
    new_images=tmp_path/'new-input/acrima';shutil.copytree(images,new_images)
    restored=restore_snapshot(p,tmp_path/'fresh-working/artifacts','same-run',new_images)
    assert Path(restored['metadata']['output']).read_bytes()==original_manifest
    assert restored['_runtime']['image_root']==str(new_images)
    assert restore_snapshot(p,tmp_path/'fresh-working/artifacts','same-run',new_images)==restored
    another_mount=tmp_path/'again-input';shutil.copytree(images,another_mount)
    rebound=restore_snapshot(p,tmp_path/'fresh-working/artifacts','same-run',another_mount)
    assert rebound['_runtime']['image_root']==str(another_mount)
    assert Path(rebound['metadata']['output']).read_bytes()==original_manifest
    with pytest.raises(ValueError,match='run name'):restore_snapshot(p,tmp_path/'elsewhere','different',new_images)
    target=tmp_path/'conflict/runs/same-run';target.mkdir(parents=True);(target/'usable.txt').write_text('keep')
    with pytest.raises(FileExistsError):restore_snapshot(p,tmp_path/'conflict','same-run',new_images)
    assert (target/'usable.txt').read_text()=='keep'
    broken=tmp_path/'broken.zip'
    with zipfile.ZipFile(p) as source,zipfile.ZipFile(broken,'w') as dest:
        for name in source.namelist():dest.writestr(name,b'corrupt' if name.endswith('session.json') else source.read(name))
    with pytest.raises(ValueError,match='checksum'):restore_snapshot(broken,tmp_path/'corrupt-target','same-run',new_images)
    assert not (tmp_path/'corrupt-target/runs/same-run').exists()
    with pytest.raises(FileExistsError):export_snapshot(root,p)


def test_older_snapshot_never_silently_reopens_test_gate(run_case,tmp_path):
    cfg,images=run_case;old=snapshot(cfg,tmp_path)
    reserve_test_attempt(cfg,'phase4/frozen-seal')
    with pytest.raises(FileExistsError):reserve_test_attempt(cfg,'phase4/frozen-seal')
    restored=restore_snapshot(old,tmp_path/'lost-working','same-run',images)
    with pytest.raises(PermissionError,match='uncertain'):reserve_test_attempt(restored,'phase4/frozen-seal')
    with pytest.raises(ValueError):resolve_test_history(restored,confirmation='yes',note='short')
    # Explicit human audit is required; this is not automatic proof of freshness.
    resolve_test_history(restored,confirmation='I audited all private run versions and resolved unrecorded test attempts',note='Synthetic test only: independently reviewed all version records.')
    reserve_test_attempt(restored,'phase4/another-protocol')
    newer=snapshot(restored,tmp_path,'newer.zip')
    again=restore_snapshot(newer,tmp_path/'third-working','same-run',images)
    resolve_test_history(again,confirmation='I audited all private run versions and resolved unrecorded test attempts',note='Synthetic continuation with recorded attempt retained.')
    with pytest.raises(FileExistsError):reserve_test_attempt(again,'phase4/another-protocol')


def tiny():
    import tensorflow as tf
    x=tf.keras.Input((224,224,3));y=tf.keras.layers.AveragePooling2D(32)(x);y=tf.keras.layers.Conv2D(2,1)(y)
    backbone=tf.keras.Model(x,y,name='tiny_backbone');outer=tf.keras.Input((224,224,3))
    y=tf.keras.layers.GlobalAveragePooling2D()(backbone(outer,training=False));y=tf.keras.layers.Dropout(.2)(y)
    return tf.keras.Model(outer,tf.keras.layers.Dense(1,activation='sigmoid')(y),name='mobilenet_v2')


def test_midstage_optimizer_resume_completed_reuse_and_failed_commit(run_case,tmp_path,monkeypatch):
    tf=pytest.importorskip('tensorflow')
    from glaucoma.training import trainer,callbacks,recovery
    cfg,images=run_case
    original_callbacks=trainer.make_callbacks
    class Interrupt(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):raise RuntimeError('synthetic kernel loss after committed epoch')
    monkeypatch.setattr(trainer,'make_callbacks',lambda *a,**kw:[*original_callbacks(*a,**kw),Interrupt()])
    with pytest.raises(RuntimeError,match='kernel loss'):trainer.train_stage(cfg,'stage1',model=tiny(),enabled=True,verbose=0)
    status=inspect_stage(cfg,'stage1',deep=True);assert status['status']=='resumable' and status['completed_epochs']==1
    paths=stage_paths(cfg,'stage1');pointer=(paths['directory']/'recovery.json').read_bytes()
    # Simulate a torn compatibility publication: committed generation still recovers.
    paths['last'].write_bytes(b'torn checkpoint');paths['state'].write_text('{bad json')
    archive=snapshot(cfg,tmp_path)
    assert (paths['directory']/'recovery.json').read_bytes()==pointer
    new_images=tmp_path/'new-input';shutil.copytree(images,new_images)
    restored=restore_snapshot(archive,tmp_path/'empty-working','same-run',new_images)
    monkeypatch.setattr(trainer,'make_callbacks',original_callbacks)
    result=trainer.train_stage(restored,'stage1',enabled=True,resume=True,verbose=0)
    assert result['completed_epochs']==2
    model=trainer.recover_best_model(restored,'stage1')
    assert int(model.optimizer.iterations.numpy())>=1
    assert inspect_stage(restored,'stage1')['status']=='complete'
    stage_paths(restored,'stage1')['metrics'].unlink() # failed final report can be rebuilt from measured history
    monkeypatch.setattr(tf.keras.Model,'fit',lambda *a,**kw:pytest.fail('Completed stage must not fit'))
    assert execute_training_stage(restored,'stage1',enabled=True)['action']=='reused'
    assert json.loads(stage_paths(restored,'stage1')['metrics'].read_text())['best_val_loss']==result['best_val_loss']
    assert stage_paths(restored,'stage1')['selection'].is_file()
    # Corrupt snapshot generation checksums are diagnosed, never silently reset.
    base=committed(stage_paths(restored,'stage1'));(base/'last.keras').write_bytes(b'bad')
    assert inspect_stage(restored,'stage1')['status']=='incomplete/corrupt'
    with pytest.raises(ValueError):snapshot(restored,tmp_path,'bad-export.zip')
    assert verify_snapshot(archive)['run_name']=='same-run' # previous good snapshot still usable


def test_phase4_to_phase5_to_gradcam_context_after_fresh_restores(run_case,tmp_path,monkeypatch):
    from glaucoma.evaluation import workflow
    from glaucoma.explainability.workflow import load_analysis_context
    from glaucoma.evaluation.checkpoints import sha256_file
    cfg,images=run_case;directory=workflow.run_directory(cfg,'evaluation')
    manifest=pd.read_csv(cfg['metadata']['output']);val=manifest.query("split == 'validation'")[['dataset_name','image_id','split','label']].reset_index(drop=True)
    for name in ['mobilenet_v2','efficientnet_b0','resnet50']:val[name]=[.1,.9]
    records={name:{'identity':'synthetic'} for name in ['mobilenet_v2','efficientnet_b0','resnet50']}
    monkeypatch.setattr(workflow,'verify_selected_checkpoints',lambda *a,**kw:records)
    individual={n:val[['dataset_name','image_id','split','label',n]].rename(columns={n:'score'}) for n in records}
    monkeypatch.setattr(workflow,'predict_partition',lambda *a,**kw:(val,individual,{n:'graph' for n in records}))
    workflow.run_model_validation(cfg,enabled=True,name='evaluation')
    first=snapshot(cfg,tmp_path,'04.zip')
    new_images=tmp_path/'remounted';shutil.copytree(images,new_images)
    restored=restore_snapshot(first,tmp_path/'kernel05','same-run',new_images)
    workflow.run_ensemble_validation(restored,enabled=True,name='evaluation')
    root=workflow.run_directory(restored,'evaluation')
    frozen_payload=(root/'frozen_ensemble.json').read_bytes()
    second=snapshot(restored,tmp_path,'05.zip')
    restored6=restore_snapshot(second,tmp_path/'kernel06','same-run',new_images)
    root6=workflow.run_directory(restored6,'evaluation')
    aligned,frozen,provenance=load_analysis_context(restored6,restored6['metadata']['output'],root6,'validation',flat_image_root=new_images)
    assert len(aligned)==2 and (root6/'frozen_ensemble.json').read_bytes()==frozen_payload
    assert provenance['source_predictions_sha256']==sha256_file(root6/'validation/aligned_predictions.csv')
    with pytest.raises(PermissionError):workflow.run_final_test(restored6,enabled=True,name='evaluation')


def test_offline_source_bootstrap_and_all_notebook_startups_are_shared(tmp_path):
    import runpy
    api=runpy.run_path(str(ROOT/'scripts/notebook_source.py'))
    source=tmp_path/'source.zip'
    # Minimal actual source tree, no Git/Internet in the restored source path.
    with zipfile.ZipFile(source,'w') as archive:
        for name in ['scripts/notebook_source.py','configs/project.yaml','src/glaucoma/__init__.py']:
            archive.write(ROOT/name,'project/'+name)
    checkout=api['acquire_source'](source,tmp_path/'working/repo',fetch=True)
    assert (checkout/'src/glaucoma').is_dir()
    assert api['acquire_source'](source,tmp_path/'working/repo',fetch=True)==checkout
    with pytest.raises(ValueError,match='40-character'):api['acquire_source']('https://github.com/example/repo.git',tmp_path/'new',revision='main',fetch=True)
    unsafe=tmp_path/'unsafe.zip'
    with zipfile.ZipFile(unsafe,'w') as archive:archive.writestr('../escape.py','bad')
    with pytest.raises(ValueError):api['acquire_source'](unsafe,tmp_path/'other',fetch=True)
    notebooks=[*sorted((ROOT/'notebooks').glob('*.ipynb')),ROOT/'experiments/baselines/01_vgg_baseline.ipynb']
    preludes=[]
    for path in notebooks:
        cells=[c for c in json.loads(path.read_text())['cells'] if c['cell_type']=='code']
        assert all(c['outputs']==[] and c['execution_count'] is None for c in cells)
        preludes.append(''.join(cells[1]['source']))
        text=''.join(cells[0]['source'])
        for key in ['RUN_SETUP','INSTALL_DEPENDENCIES','EXPORT_SNAPSHOT','RESOLVE_TEST_HISTORY']:
            assert key+' = False' in text
    assert all(code==preludes[0] for code in preludes)


def test_explicit_gradcam_bundle_and_credential_rejection(run_case,tmp_path):
    cfg,_=run_case;root=Path(cfg['artifacts']['root'])
    panel=root/'heatmaps/phase5/example/example_000/class_1/comparison.png';panel.parent.mkdir(parents=True);panel.write_bytes(b'synthetic only')
    without=snapshot(cfg,tmp_path)
    with zipfile.ZipFile(without) as archive:assert not any('/heatmaps/' in p for p in archive.namelist())
    included=Path(export_snapshot(root,tmp_path/'with-maps.zip',include_explanations=True)['path'])
    with zipfile.ZipFile(included) as archive:assert 'run/'+panel.relative_to(root).as_posix() in archive.namelist()
    cfg['api_key']='synthetic-secret';save_session(cfg,root/'environment/session.json')
    with pytest.raises(ValueError,match='Credential'):snapshot(cfg,tmp_path,'secret.zip')
    assert not (tmp_path/'secret.zip').exists()
    cfg.pop('api_key');save_session(cfg,root/'environment/session.json')
    (root/'environment/project.yaml').write_text('gemini_api_key: synthetic-secret\n')
    with pytest.raises(ValueError,match='Credential'):snapshot(cfg,tmp_path,'secret-yaml.zip')


def test_legacy_session_artifact_import_and_restore_are_non_destructive(run_case,tmp_path):
    from glaucoma.utils.snapshots import import_legacy_run
    cfg,images=run_case;root=Path(cfg['artifacts']['root']);session=root/'environment/session.json'
    original=session.read_bytes()
    imported=import_legacy_run(root,session,tmp_path/'imported','same-run')
    assert session.read_bytes()==original and (imported/'environment/session.json').read_bytes()==original
    assert json.loads((imported/'environment/runtime.json').read_text())['run_id']==json.loads((root/'environment/runtime.json').read_text())['run_id']
    archive=Path(export_snapshot(imported,tmp_path/'legacy.zip')['path'])
    restored=restore_snapshot(archive,tmp_path/'later','same-run',images)
    assert Path(restored['metadata']['output']).read_bytes()==Path(cfg['metadata']['output']).read_bytes()
    assert json.loads((Path(restored['artifacts']['environment'])/'test-ledger.json').read_text())['policy']=='requires_resolution'


def test_failed_epoch_and_failed_export_leave_previous_commits_intact(run_case,tmp_path,monkeypatch):
    pytest.importorskip('tensorflow')
    from glaucoma.training import trainer,recovery
    cfg,_=run_case;cfg['training']['stage1']['epochs']=1
    save_session(cfg,Path(cfg['artifacts']['environment'])/'session.json')
    trainer.train_stage(cfg,'stage1',model=tiny(),enabled=True,verbose=0)
    paths=stage_paths(cfg,'stage1');before=(paths['directory']/'recovery.json').read_bytes()
    previous=snapshot(cfg,tmp_path)
    class TornSave:
        def save(self,path):Path(path).write_bytes(b'partial');raise OSError('synthetic write failure')
    state=json.loads(paths['state'].read_text())
    with pytest.raises(OSError):recovery.commit_epoch(TornSave(),paths,state,paths['best'])
    assert (paths['directory']/'recovery.json').read_bytes()==before
    assert inspect_stage(cfg,'stage1')['status']=='complete'
    import glaucoma.utils.snapshots as snapshots
    original_hash=snapshots.file_hash;calls={}
    def changing_hash(path):
        value=original_hash(path);key=str(path);calls[key]=calls.get(key,0)+1
        return 'changed' if key.endswith('session.json') and calls[key]>1 else value
    monkeypatch.setattr(snapshots,'file_hash',changing_hash)
    with pytest.raises(ValueError,match='changed during export'):snapshot(cfg,tmp_path,'failed.zip')
    assert not (tmp_path/'failed.zip').exists()
    assert verify_snapshot(previous)['run_name']=='same-run'


def test_standalone_vgg_context_and_optimizer_restore_to_same_run_layout(run_case,tmp_path,monkeypatch):
    tf=pytest.importorskip('tensorflow')
    from glaucoma.baselines import workflow
    from glaucoma.training.trainer import train_stage
    cfg,images=run_case
    fake_frozen={'manifest_sha256':hashlib.sha256(Path(cfg['metadata']['output']).read_bytes()).hexdigest(),
        'seal_sha256':'synthetic','inference_contract':{'preprocessing':cfg['preprocessing'],'seed':cfg['seed'],'batch_size':cfg['training']['batch_size']}}
    monkeypatch.setattr(workflow,'validate_frozen_manifest',lambda path:(None,fake_frozen))
    baseline=workflow.prepare_config(cfg,cfg['metadata']['output'],cfg['artifacts']['root'],'vgg16',images)
    baseline['model']['weights']=None
    baseline['training']['stage1']['epochs']=1;baseline['training']['stage2']['epochs']=1
    save_session(baseline,Path(cfg['artifacts']['environment'])/'baseline-vgg16.json')
    x=tf.keras.Input((224,224,3));y=tf.keras.layers.AveragePooling2D(32)(x);y=tf.keras.layers.Conv2D(2,1)(y)
    backbone=tf.keras.Model(x,y);outer=tf.keras.Input((224,224,3));y=tf.keras.layers.GlobalAveragePooling2D()(backbone(outer))
    y=tf.keras.layers.Dense(128,activation='relu')(y);y=tf.keras.layers.Dropout(.5)(y)
    model=tf.keras.Model(outer,tf.keras.layers.Dense(2,activation='softmax')(y),name='vgg16')
    train_stage(baseline,'stage1',model=model,enabled=True,baseline=True,verbose=0)
    archive=snapshot(cfg,tmp_path,'vgg.zip')
    new_images=tmp_path/'remount-vgg';shutil.copytree(images,new_images)
    restored=restore_snapshot(archive,tmp_path/'new-vgg-working','same-run',new_images)
    new_baseline=workflow.prepare_config(restored,restored['metadata']['output'],restored['artifacts']['root'],'vgg16',new_images)
    assert inspect_stage(new_baseline,'stage1')['status']=='complete'
    assert '/baselines/vgg16/checkpoints/stage1' in str(stage_paths(new_baseline,'stage1')['directory'])
    train_stage(new_baseline,'stage2',enabled=True,baseline=True,verbose=0)
    assert inspect_stage(new_baseline,'stage2')['status']=='complete'


def test_selected_checkpoint_paths_rebind_without_changing_phase4_provenance(run_case,tmp_path,monkeypatch):
    tf=pytest.importorskip('tensorflow')
    from glaucoma.training.trainer import train_stage
    from glaucoma.evaluation import checkpoints
    cfg,images=run_case;cfg['training']['stage1']['epochs']=1
    save_session(cfg,Path(cfg['artifacts']['environment'])/'session.json')
    for name in ('mobilenet_v2','efficientnet_b0','resnet50'):
        local=copy.deepcopy(cfg);local['model']['selected']=name
        prototype=tiny();model=tf.keras.Model(prototype.inputs,prototype.outputs,name=name)
        train_stage(local,'stage1',model=model,enabled=True,verbose=0)
        train_stage(local,'stage2',enabled=True,verbose=0)
    original=checkpoints.verify_selected_checkpoints(cfg,cfg['metadata']['output'])
    archive=snapshot(cfg,tmp_path,'selected.zip')
    new_images=tmp_path/'checkpoint-remount';shutil.copytree(images,new_images)
    restored=restore_snapshot(archive,tmp_path/'checkpoint-working','same-run',new_images)
    actual=checkpoints.verify_selected_checkpoints(restored,restored['metadata']['output'])
    assert original==actual # frozen records still name original paths and contracts
    monkeypatch.setattr(checkpoints,'verify_model_identity',lambda model,name:'synthetic-'+name)
    for name in original:
        model,graph=checkpoints.load_verified_model(restored,name,actual[name])
        assert model.name==name and graph=='synthetic-'+name


def test_shared_cli_help_and_default_execution_guards(tmp_path):
    import subprocess,sys
    for script in ['train_core.py','train_baseline.py','evaluate.py','run_snapshot.py']:
        result=subprocess.run([sys.executable,str(ROOT/'scripts'/script),'--help'],cwd=tmp_path,capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        assert 'usage:' in result.stdout
    before=set(tmp_path.rglob('*'))
    commands=[['train_core.py','--model','mobilenet_v2'],['train_baseline.py','--stage','stage1'],['evaluate.py','--stage','models']]
    for command in commands:
        result=subprocess.run([sys.executable,str(ROOT/'scripts'/command[0]),*command[1:]],cwd=tmp_path,capture_output=True,text=True)
        assert result.returncode!=0 and ('disabled' in result.stderr.lower() or 'deliberate' in result.stderr.lower())
    assert set(tmp_path.rglob('*'))==before
