"""Offline synthetic Notebook 11 checks; no pretrained download or retinal/test evaluation."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from glaucoma.segmentation import segformer_data as data
from glaucoma.segmentation import segformer_workflow as workflow
from glaucoma.segmentation.rimone import DERIVED, SESSION
from glaucoma.utils.drive_handoff import sha256_file
from test_unet_segmentation import handoff, references
from test_kaggle_session_chain import FakeDrive


@pytest.fixture
def prepared(handoff,tmp_path):
    run,manifest,_=handoff
    valid=manifest.loc[manifest.valid]
    images=tmp_path/'images';masks=tmp_path/'masks';images.mkdir();masks.mkdir()
    disc,cup=references();image=np.zeros((*disc.shape,3),np.uint8);image[:,:,0]=100
    for row in valid.to_dict('records'):
        cv2.imwrite(str(images/row['image_path']),image)
        cv2.imwrite(str(masks/row['disc_mask_path']),disc);cv2.imwrite(str(masks/row['cup_mask_path']),cup)
    settings=copy.deepcopy(workflow.DEFAULT_SETTINGS);settings.update(input_size=[64,64],epochs=1)
    config,frame=workflow.prepare(run,images,masks,settings=settings,accept_exclusions=True,source_revision='synthetic')
    return run,images,masks,config,frame


def test_independent_split_paths_and_training_only_cutoff(prepared,monkeypatch):
    run,images,masks,config,frame=prepared
    p=workflow.paths(run)
    assert not (run/'sessions/10').exists() and not (run/'manifests/unet_v1').exists()
    assert config['source_notebook']=='09' and 'source_session10_sha256' not in config
    assert frame.split.value_counts().to_dict()=={'train':260,'test':173,'validation':47}
    assert config['small_cup']['training_count']==260
    original=data.load_sample;seen=[]
    def read(row,*args):
        assert row['split']=='train';seen.append(row['image_id']);return original(row,*args)
    monkeypatch.setattr(data,'load_sample',read)
    result=data.small_cup_cutoff(frame,images,masks,[64,64])
    assert len(seen)==260 and result==config['small_cup']
    manifest=pd.read_csv(run/DERIVED[0])
    official_test=set(manifest.loc[manifest.valid & manifest.split.eq('test'),'image_id'])
    assert set(frame.loc[frame.split.eq('test'),'image_id'])==official_test
    assert frame.loc[frame.split.isin(['train','validation']),'official_split'].eq('train').all()
    original_bytes=p['splits'].read_bytes()
    changed=pd.read_csv(p['splits']);changed.loc[changed.split.eq('train').idxmax(),'split']='test';changed.to_csv(p['splits'],index=False)
    with pytest.raises(ValueError,match='splits changed'):workflow.verify(run)
    p['splits'].write_bytes(original_bytes)
    (images/frame.iloc[0].image_path).unlink()
    with pytest.raises(FileNotFoundError,match='attachment path'):
        data.preparation_source(run,images,masks,accept_exclusions=True)


def test_rerun_reuses_saved_assignments_without_split_or_cutoff(prepared,monkeypatch):
    run,images,masks,config,frame=prepared
    p=workflow.paths(run);before={k:p[k].read_bytes() for k in ('config','splits','excluded')}
    # First-time generation is reproducible in a distinct namespace, independently of any U-Net.
    other_config,other=workflow.prepare(run,images,masks,experiment='segformer_b0_repro',settings=config['settings'],accept_exclusions=True)
    assert workflow.paths(run,'segformer_b0_repro')['splits'].read_bytes()==before['splits']
    def forbidden(*args,**kwargs):pytest.fail('Rerun regenerated saved data')
    monkeypatch.setattr(workflow,'split_training',forbidden)
    monkeypatch.setattr(workflow,'small_cup_cutoff',forbidden)
    again,saved=workflow.prepare(run,images,masks,settings=config['settings'],accept_exclusions=True)
    assert again==config
    pd.testing.assert_frame_equal(saved,frame)
    assert all(p[k].read_bytes()==v for k,v in before.items())
    altered=copy.deepcopy(config['settings']);altered['validation_fraction']=0.2
    with pytest.raises(ValueError,match='configuration/source differs'):
        workflow.prepare(run,images,masks,settings=altered,accept_exclusions=True)
    assert p['splits'].read_bytes()==before['splits']


def test_legacy_notebook10_config_preserved_and_source09_tamper_rejected(prepared):
    run,images,masks,config,frame=prepared;p=workflow.paths(run)
    before=p['config'].read_bytes();legacy=dict(config,schema=1,source_experiment='unet_v1')
    data.write_json(p['config'],legacy);legacy_bytes=p['config'].read_bytes()
    with pytest.raises(ValueError,match='Earlier Notebook-10-dependent'):
        workflow.prepare(run,images,masks,settings=config['settings'],accept_exclusions=True)
    assert p['config'].read_bytes()==legacy_bytes
    p['config'].write_bytes(before)
    path=run/DERIVED[1];path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='09 source artifact changed'):workflow.verify(run)


def test_normalization_classes_restoration_and_empty_predictions():
    from glaucoma.segmentation.unet_data import mask_classes,letterbox,inverse_classes
    disc,cup=references();classes=mask_classes(disc,cup)
    rgb=np.full((*disc.shape,3),255,np.uint8)
    x,y,t=letterbox(rgb,classes,(24,40))
    normalized=data.normalize_rgb(x)
    np.testing.assert_allclose(normalized[:,0,0],(1-np.array(data.MEAN))/data.STD,rtol=1e-6)
    assert normalized.shape==(3,24,40) and set(np.unique(y))=={0,1,2}
    assert np.array_equal(inverse_classes(y,t),classes)
    result=data.measure(classes,classes,1.0)
    assert result['disc_dice']==result['cup_dice']==result['cup_precision']==result['cup_recall']==result['cup_area_ratio']==1
    assert result['vcdr_absolute_error']==0
    empty=data.measure(classes,np.zeros_like(classes),1.0)
    summary=data.aggregate([result,empty])
    assert summary['all']['vcdr_mae_denominator']==1 and summary['all']['unusable_vcdr']==1
    assert summary['small_cup']['count']==2
    with pytest.raises(ValueError,match='RGB floats'):data.normalize_rgb(x*255)


def test_optional_cleanup_is_contained_and_deterministic():
    x=np.zeros((20,20),np.uint8);x[3:16,3:16]=1;x[6:10,6:10]=2;x[0,0]=2
    clean=data.cleanup_classes(x)
    assert clean[0,0]==0 and (clean==2).sum()==16
    assert set(np.unique(clean))=={0,1,2}


def test_paired_torch_dataset_no_validation_augmentation(prepared,monkeypatch):
    torch=pytest.importorskip('torch')
    from glaucoma.segmentation import segformer_model as model
    run,images,masks,config,frame=prepared;calls=[]
    original=model.augment_pair
    def augment(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(model,'augment_pair',augment)
    train=model.FundusDataset(frame,images,masks,config['settings'],split='train',augment=True)
    x,y=train[0];x2,y2=train[0]
    assert torch.equal(x,x2) and torch.equal(y,y2) and y.dtype==torch.int64
    assert len(calls)==2
    validation=model.FundusDataset(frame,images,masks,config['settings'],split='validation')
    validation[0];assert len(calls)==2
    with pytest.raises(ValueError,match='only for TRAIN'):
        model.FundusDataset(frame,images,masks,config['settings'],split='test',augment=True)


def test_logits_resized_before_loss_argmax_and_finite_backward():
    torch=pytest.importorskip('torch')
    from glaucoma.segmentation.segformer_model import segmentation_loss,resize_logits
    logits=torch.randn(2,3,4,5,requires_grad=True);target=torch.randint(0,3,(2,16,20))
    loss=segmentation_loss(logits,target);loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    resized=resize_logits(logits,(16,20));assert resized.argmax(1).shape==target.shape
    ce=segmentation_loss(logits,target,mode='ce')
    assert torch.allclose(ce,torch.nn.functional.cross_entropy(resized,target))


def test_pretrained_failure_never_falls_back(monkeypatch):
    pytest.importorskip('torch');hub=pytest.importorskip('huggingface_hub')
    from glaucoma.segmentation.segformer_model import build_pretrained
    def fail(*args,**kwargs):raise OSError('offline')
    monkeypatch.setattr(hub.HfApi,'model_info',fail)
    with pytest.raises(RuntimeError,match='No random fallback'):build_pretrained()


@pytest.mark.parametrize('key_container',[list,tuple,set])
def test_encoder_loaded_and_new_head_verified_offline(monkeypatch,tmp_path,key_container):
    pytest.importorskip('torch');transformers=pytest.importorskip('transformers');hub=pytest.importorskip('huggingface_hub')
    from glaucoma.segmentation.segformer_model import build_pretrained,encoder_digest
    encoder=transformers.SegformerModel(transformers.SegformerConfig())
    before=encoder_digest(encoder)
    monkeypatch.setattr(hub.HfApi,'model_info',lambda *a,**k:SimpleNamespace(sha='a'*40))
    keys=key_container(['classifier.weight','classifier.bias'])
    monkeypatch.setattr(transformers.SegformerModel,'from_pretrained',lambda *a,**k:(encoder,dict(missing_keys=[],unexpected_keys=keys,mismatched_keys=[],error_msgs=[])))
    monkeypatch.setattr(transformers.SegformerImageProcessor,'from_pretrained',lambda *a,**k:SimpleNamespace(image_mean=data.MEAN,image_std=data.STD,do_reduce_labels=False))
    model,record=build_pretrained()
    assert model.config.num_labels==3 and model.segformer is encoder
    assert record['encoder_sha256']==before and record['resolved_revision']=='a'*40
    assert record['ignored_classification_keys']==['classifier.bias','classifier.weight']
    state=tmp_path/'metrics/smoke/training.json'
    data.write_json(state,dict(pretrained=record,status='incomplete'))
    assert json.loads(state.read_text())['pretrained']==record


def test_source_restore_and_verified_publish_allowlist(prepared,tmp_path):
    run,images,masks,config,frame=prepared
    drive=FakeDrive(tmp_path/'drive');remote=f'gdrive:artifacts/runs/{run.name}'
    files=[r.relative_to(run).as_posix() for r in run.rglob('*') if r.is_file()]
    drive.copy(run,remote,files)
    fresh=tmp_path/'fresh'/run.name
    drive.calls.clear()
    data.restore_frozen_source(fresh,drive,'gdrive:artifacts/runs')
    assert {name for _,names in drive.calls for name in names}==set(DERIVED)|{SESSION}
    assert (fresh/DERIVED[0]).read_bytes()==(run/DERIVED[0]).read_bytes()
    assert not (fresh/'sessions/10').exists() and not (fresh/'manifests/unet_v1').exists()
    assert not (fresh/'checkpoints').exists()
    (run/'metrics/segformer_b0_v1/private.png').parent.mkdir(parents=True,exist_ok=True)
    (run/'metrics/segformer_b0_v1/private.png').write_bytes(b'not allowed')
    session=workflow.publish(run,drive)
    assert session['stage_status']=='prepared' and not any(r.endswith('.png') for r in session['artifacts'])
    workflow.restore(fresh,drive)
    assert workflow.paths(fresh)['splits'].read_bytes()==workflow.paths(run)['splits'].read_bytes()
    assert not (fresh/'metrics/segformer_b0_v1/private.png').exists()


def test_official_test_cannot_move_into_training_even_with_updated_assignment_hash(prepared):
    run,images,masks,config,frame=prepared;p=workflow.paths(run)
    altered=frame.copy()
    test_index=altered.index[altered.split.eq('test')][0]
    train_index=altered.index[altered.split.eq('train')][0]
    altered.loc[test_index,'split']='train'
    altered.loc[train_index,'split']='test'
    altered.to_csv(p['splits'],index=False)
    data.write_json(p['config'],dict(config,assignments_sha256=sha256_file(p['splits'])))
    with pytest.raises(ValueError,match='assignment/reference mismatch'):workflow.verify(run)


def test_failed_artifact_upload_does_not_publish_session(prepared,tmp_path):
    run,*_=prepared
    class Broken(FakeDrive):
        def copy(self,source,destination,files,operation=''):
            if operation=='upload SegFormer artifacts':raise RuntimeError('mock transfer failed')
            return super().copy(source,destination,files,operation)
    drive=Broken(tmp_path/'drive')
    with pytest.raises(RuntimeError,match='mock transfer'):workflow.publish(run,drive)
    assert json.loads(workflow.paths(run)['session'].read_text())['transfer']=='pending'
    assert not list((tmp_path/'drive').rglob('session.json'))


def test_output_namespaces_and_independent_results(prepared):
    run,images,masks,config,frame=prepared
    p=workflow.paths(run)
    assert p['checkpoint']!=run/'checkpoints/segmentation/unet_v1/best.keras'
    for artifact in workflow._allowed(p):assert artifact.resolve().is_relative_to(run)
    assert p['session']==run/'sessions/11/segformer_b0_v1/session.json'
    assert not any('unet' in path.name or path.name=='comparison.json' for path in workflow._allowed(p))
    with pytest.raises(ValueError,match='separate segformer'):
        workflow.prepare(run,images,masks,experiment='unet_v1',accept_exclusions=True)


def test_notebook_setup_default_idle_and_valid_syntax(monkeypatch):
    repo=Path(__file__).resolve().parents[1]
    notebook=json.loads((repo/'notebooks/11_segformer_b0_segmentation.ipynb').read_text())
    namespace={}
    import subprocess
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:pytest.fail('Default notebook started an external operation'))
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            assert cell['outputs']==[] and cell['execution_count'] is None
            source=''.join(cell['source']);ast.parse(source);exec(source,namespace)
    assert namespace['RUN_STAGE']=='setup' and not namespace['_ACTIVE']
    assert namespace['SETTINGS']['class_weights'] is None


@pytest.mark.parametrize('stage',['smoke','train','validate','test'])
def test_notebook_exactly_one_stage_dispatch(stage,monkeypatch):
    import sys,types
    repo=Path(__file__).resolve().parents[1]
    notebook=json.loads((repo/'notebooks/11_segformer_b0_segmentation.ipynb').read_text())
    calls=[]
    ns=dict(_ACTIVE=True,RUN_STAGE=stage,RUN_DIR=Path('/tmp/synthetic'),image_root='images',mask_root='masks',
            EXPERIMENT_NAME='segformer_b0_v1',COMPARE_CLEANUP=False,SHOW_PRIVATE_OVERLAYS=False,
            display=lambda *args:None)
    monkeypatch.setattr(data,'metric_table',lambda *args,**kwargs:[])
    ns['fit']=lambda *a,**k:calls.append(('smoke' if k.get('smoke') else 'train'))
    ns['evaluate']=lambda *a,**k:calls.append('validate' if k['split']=='validation' else 'test')
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            source=''.join(cell['source'])
            if source.startswith("if _ACTIVE and RUN_STAGE =="):exec(source,ns)
    assert calls==[stage]


def test_synthetic_fit_selected_checkpoint_validation_and_onnx(prepared,monkeypatch):
    torch=pytest.importorskip('torch');transformers=pytest.importorskip('transformers')
    pytest.importorskip('onnx');pytest.importorskip('onnxruntime')
    from glaucoma.segmentation import segformer_model as factory
    from glaucoma.segmentation.segformer_export import check_export
    torch.set_num_threads(1)
    run,images,masks,config,frame=prepared
    real_verify=workflow.verify
    # Small synthetic-only subset; real frozen CSV and its fingerprints remain unchanged.
    subset=pd.concat([frame.loc[frame.split.eq(s)].head(2) for s in ('train','validation')])
    def verify_subset(*args,**kwargs):
        p,c,_=real_verify(*args,**kwargs);return p,c,subset
    monkeypatch.setattr(workflow,'verify',verify_subset)
    def tiny_factory(*args):
        cfg=transformers.SegformerConfig(num_labels=3,hidden_sizes=[8,16,20,32],depths=[1,1,1,1],
            num_attention_heads=[1,2,4,4],decoder_hidden_size=16,sr_ratios=[4,2,2,1])
        model=transformers.SegformerForSemanticSegmentation(cfg)
        return model,dict(encoder_verified=True,resolved_revision='synthetic_only',model_id='synthetic')
    monkeypatch.setattr(factory,'build_pretrained',tiny_factory)
    original=workflow.load_sample
    def read(row,*args):
        assert row['split']!='test';return original(row,*args)
    monkeypatch.setattr(workflow,'load_sample',read)
    result=workflow.fit(run,images,masks)
    assert result['status']=='complete' and result['optimizer_updates']==1
    model,p,c,rows,state=workflow.load_selected(run,device='cpu')
    assert state['best_sha256']==sha256_file(p['checkpoint'])
    with pytest.raises(FileExistsError):workflow.fit(run,images,masks)
    metrics=workflow.evaluate(run,images,masks,cleanup=True)
    assert metrics['raw']['all']['count']==2 and metrics['cleaned']['all']['count']==2
    # Export helper uses the selected checkpoint and validation rows only.
    report=check_export(run,images,masks,examples=1,repeats=1)
    assert report['status']=='passed',report
    assert report['file_bytes']>0 and not report['browser_tested']
    assert len(report['examples'])==1
    # An export failure cannot change the measured training/selection record.
    before=p['state'].read_bytes()
    import glaucoma.segmentation.segformer_export as export
    failed=p['exports'].with_name('synthetic_export_failure')
    original_selected=export.load_selected
    def selected(*args,**kwargs):
        m,p1,c,f,s=original_selected(*args,**kwargs);return m,dict(p1,exports=failed),c,f,s
    monkeypatch.setattr(export,'load_selected',selected)
    monkeypatch.setattr(torch.onnx,'export',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('synthetic export failure')))
    assert export.check_export(run,images,masks,examples=1,repeats=1)['status']=='failed'
    assert p['state'].read_bytes()==before


def test_smoke_namespace_has_no_validation_or_test_access(prepared,monkeypatch):
    torch=pytest.importorskip('torch');transformers=pytest.importorskip('transformers')
    from glaucoma.segmentation import segformer_model as factory
    run,images,masks,config,frame=prepared
    def tiny(*args):
        cfg=transformers.SegformerConfig(num_labels=3,hidden_sizes=[8,16,20,32],depths=[1,1,1,1],
            num_attention_heads=[1,2,4,4],decoder_hidden_size=16,sr_ratios=[4,2,2,1])
        return transformers.SegformerForSemanticSegmentation(cfg),dict(encoder_verified=True)
    monkeypatch.setattr(factory,'build_pretrained',tiny)
    original=workflow.load_sample;seen=[]
    def read(row,*args):
        assert row['split']=='train';seen.append(row['image_id']);return original(row,*args)
    monkeypatch.setattr(workflow,'load_sample',read)
    monkeypatch.setattr(workflow,'show_overlay',lambda *a,**k:None)
    result=workflow.fit(run,images,masks,smoke=True)
    assert result['smoke'] and len(set(seen))==4 and result['optimizer_updates']==1
    assert not workflow.paths(run)['checkpoint'].exists()
    assert workflow.paths(run,'segformer_b0_v1_smoke')['checkpoint'].is_file()


def test_notebook_unknown_mode_and_test_comparison_conflict():
    repo=Path(__file__).resolve().parents[1]
    notebook=json.loads((repo/'notebooks/11_segformer_b0_segmentation.ipynb').read_text())
    settings=''.join(next(c for c in notebook['cells'] if c['cell_type']=='code')['source'])
    with pytest.raises(ValueError,match='Unknown RUN_STAGE'):
        exec(settings.replace("RUN_STAGE = 'setup'","RUN_STAGE = 'invalid'"),{})
    source=settings.replace("RUN_STAGE = 'setup'","RUN_STAGE = 'test'").replace('COMPARE_CLEANUP = False','COMPARE_CLEANUP = True')
    with pytest.raises(ValueError,match='Final test must be isolated'):exec(source,{})
