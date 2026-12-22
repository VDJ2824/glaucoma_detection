"""TRAIN-only diagnostic isolation and odd-padding geometry with synthetic sources."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
import pytest

from test_unet_segmentation import handoff, settings
from glaucoma.segmentation.rimone import DERIVED, SESSION
from glaucoma.segmentation.unet_data import mask_classes
from glaucoma.segmentation.unet_workflow import paths,prepare_experiment
from glaucoma.segmentation import unet_diagnostics as diagnostic
from glaucoma.utils.drive_handoff import sha256_file


@pytest.fixture
def prepared(handoff,tmp_path):
    run,frame,summary=handoff
    config=settings();config['input_size']=[64,64];config['smoke_epochs']=1
    images=tmp_path/'images';masks=tmp_path/'masks';images.mkdir();masks.mkdir()
    # Off-center non-square ellipse, noninteger scaling and asymmetric padding.
    disc=np.zeros((73,119),np.uint8);cup=np.zeros_like(disc)
    cv2.ellipse(disc,(74,37),(31,22),0,0,360,255,-1)
    cv2.ellipse(cup,(74,37),(13,10),0,0,360,255,-1)
    from glaucoma.segmentation.rimone import reference_vcdr
    ratio=reference_vcdr(disc,cup)[0]
    frame.loc[frame.valid,'reference_vcdr']=ratio
    frame.to_csv(run/DERIVED[0],index=False)
    payload=json.loads((run/SESSION).read_text());payload['artifacts'][DERIVED[0]]=sha256_file(run/DERIVED[0]);(run/SESSION).write_text(json.dumps(payload))
    assignments,saved=prepare_experiment(run,config,accept_exclusions=True)
    cohort=assignments.loc[assignments.split.eq('train')].sample(n=6,random_state=42)
    classes=mask_classes(disc,cup)
    image=np.repeat((classes*100)[...,None],3,axis=-1)
    for row in cohort.to_dict('records'):
        cv2.imwrite(str(images/row['image_path']),image)
        cv2.imwrite(str(masks/row['disc_mask_path']),disc)
        cv2.imwrite(str(masks/row['cup_mask_path']),cup)
    # Untouched original weights/history placeholders prove no diagnostic overwrites them.
    p=paths(run);p['checkpoints'].mkdir(parents=True);(p['checkpoints']/'best.keras').write_bytes(b'preserve-full-model')
    sp=paths(run,'unet_v1_smoke');sp['checkpoints'].mkdir(parents=True);(sp['checkpoints']/'smoke.keras').write_bytes(b'preserve-old-smoke-model')
    sp['state'].parent.mkdir(parents=True,exist_ok=True)
    sp['state'].write_text(json.dumps(dict(smoke=True,config_sha256=sha256_file(p['config']),assignments_sha256=sha256_file(p['splits']),image_ids=cohort.image_id.tolist())))
    return run,images,masks,assignments,cohort


def snapshot(run):
    return {p:p.read_bytes() for p in run.rglob('*') if p.is_file() and 'diagnostics' not in p.parts}


def test_perfect_target_roundtrip_real_loader_and_noninteger_geometry(prepared,monkeypatch):
    run,images,masks,frame,cohort=prepared
    import glaucoma.segmentation.unet as unet
    source=diagnostic.load_sample
    accessed=[]
    def read(row,*args):
        accessed.append(row['image_id']);assert row['split']=='train'
        return source(row,*args)
    monkeypatch.setattr(diagnostic,'load_sample',read);monkeypatch.setattr(unet,'load_sample',read)
    inverse=diagnostic.inverse_classes;calls=[]
    def restore(classes,t):
        calls.append(t.copy());return inverse(classes,t)
    monkeypatch.setattr(diagnostic,'inverse_classes',restore)
    before=snapshot(run)
    report=diagnostic.roundtrip(run,images,masks,show=False)
    assert report['image_id']==cohort.iloc[0].image_id
    assert report['cup_retained'] and report['target_ids']==[0,1,2]
    assert report['image_dtype']=='float32' and report['target_dtype']=='int32'
    assert report['transform']['original_width']==119 and report['transform']['original_height']==73
    assert report['transform']['resized_height']==39
    assert report['metrics']['disc_dice']>0.94 and report['metrics']['cup_dice']>0.88
    assert report['metrics']['vcdr_absolute_error']<0.08
    assert report['transform']['pad_top']==12 and report['pad_bottom']==13
    assert calls and set(accessed)=={report['image_id']}
    assert all(p.read_bytes()==value for p,value in before.items())
    diagnostic.roundtrip(run,images,masks,show=False)  # idempotent report, no source writes


def test_training_only_and_explicit_review_gate(prepared):
    run,images,masks,frame,cohort=prepared
    for split in ('validation','test'):
        image_id=frame.loc[frame.split.eq(split),'image_id'].iloc[0]
        with pytest.raises(ValueError,match='valid frozen TRAIN'):
            diagnostic.roundtrip(run,images,masks,image_id=image_id,show=False)
    with pytest.raises(ValueError,match='ROUNDTRIP_REVIEWED'):
        diagnostic.fit_debug(run,images,masks,show=False)
    with pytest.raises(FileNotFoundError,match='round-trip'):
        diagnostic.fit_debug(run,images,masks,roundtrip_reviewed=True,show=False)


def test_diagnostic_fit_keeps_loss_model_and_original_artifacts(prepared,monkeypatch):
    run,images,masks,frame,cohort=prepared
    import glaucoma.segmentation.unet as unet
    original_factory=unet.build_unet;builds=[]
    def build(*args):
        model=original_factory(*args)
        builds.append((model.name,model.loss.__name__,type(model.optimizer).__name__))
        return model
    monkeypatch.setattr(unet,'build_unet',build)
    before=snapshot(run)
    diagnostic.roundtrip(run,images,masks,show=False)
    one=diagnostic.fit_debug(run,images,masks,epochs=1,roundtrip_reviewed=True,show=False)
    assert len(one['per_image'])==1 and one['per_image'][0]['image_id']==cohort.iloc[0].image_id
    assert np.isfinite(one['initial_loss']) and np.isfinite(one['final_loss'])
    assert builds==[('rimone_small_unet','segmentation_loss','Adam')]
    row=one['per_image'][0]
    assert sum(row['predicted_counts'].values())==64*64
    assert 0<=row['model_disc_dice']<=1 and 0<=row['model_cup_dice']<=1
    root=run/'diagnostics/unet_v1/debug_v1'
    # Synthetic gate fixtures test both branches without assuming actual convergence.
    path=root/'one_image/report.json';evidence=json.loads(path.read_text())
    evidence['both_model_dice_target_met']=False;path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError,match='has not passed both'):
        diagnostic.fit_debug(run,images,masks,kind='six_image',epochs=1,roundtrip_reviewed=True,show=False)
    evidence['both_model_dice_target_met']=True;path.write_text(json.dumps(evidence))
    six=diagnostic.fit_debug(run,images,masks,kind='six_image',epochs=1,roundtrip_reviewed=True,show=False)
    assert six['image_ids']==cohort.image_id.tolist() and six['cohort_source']=='existing_smoke_record'
    assert len(six['per_image'])==6 and len(builds)==2
    with pytest.raises(FileExistsError):
        diagnostic.fit_debug(run,images,masks,epochs=1,roundtrip_reviewed=True,show=False)
    assert all(p.read_bytes()==value for p,value in before.items())


def test_roundtrip_panels_show_correct_coordinate_shapes(prepared,monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run,images,masks,_,_=prepared
    figures=[];monkeypatch.setattr(plt,'show',lambda:figures.append(plt.gcf()))
    diagnostic.roundtrip(run,images,masks,show=True)
    assert len(figures)==1 and len(figures[0].axes)==3
    assert [a.images[0].get_array().shape[:2] for a in figures[0].axes]==[(73,119),(64,64),(73,119)]
    plt.close('all')


def test_notebook_preserves_original_smoke_full_test_and_handoff_cells():
    root=Path(__file__).resolve().parents[1]
    path='notebooks/10_unet_segmentation.ipynb'
    old=json.loads(subprocess.check_output(['git','show',f'f303a46:{path}'],cwd=root,text=True))
    new=json.loads((root/path).read_text())
    originals={c['id']:c for c in old['cells']}
    retained=[c for c in new['cells'] if c['id'] in originals]
    assert [c['id'] for c in retained]==[c['id'] for c in old['cells']]
    for cell in retained:
        before=originals[cell['id']]
        assert {k:v for k,v in before.items() if k!='source'}=={k:v for k,v in cell.items() if k!='source'}
        if cell['id'] not in {'rimone-10-01','rimone-10-05'}:
            assert before['source']==cell['source']
    debug=[c for c in new['cells'] if c['id'] not in originals]
    assert len(debug)==4
    last=next(i for i,c in enumerate(new['cells']) if c['id']=='unet-debug-six-images')
    assert new['cells'][last+1]['id']=='rimone-10-09'


def test_tiny_cup_lost_by_downsampling_is_reported_and_blocks_fit(handoff,tmp_path):
    from glaucoma.segmentation.rimone import reference_vcdr
    run,frame,_=handoff
    disc=np.zeros((80,200),np.uint8);disc[20:60,10:190]=255
    cup=np.zeros_like(disc);cup[41,91]=255
    frame.loc[frame.valid,'reference_vcdr']=reference_vcdr(disc,cup)[0]
    frame.to_csv(run/DERIVED[0],index=False)
    payload=json.loads((run/SESSION).read_text());payload['artifacts'][DERIVED[0]]=sha256_file(run/DERIVED[0]);(run/SESSION).write_text(json.dumps(payload))
    config=settings();config['input_size']=[8,8]
    assignments,_=prepare_experiment(run,config,accept_exclusions=True)
    row=assignments.loc[assignments.split.eq('train')].sample(n=6,random_state=42).iloc[0]
    images=tmp_path/'images';masks=tmp_path/'masks';images.mkdir();masks.mkdir()
    cv2.imwrite(str(images/row.image_path),np.zeros((80,200,3),np.uint8))
    cv2.imwrite(str(masks/row.disc_mask_path),disc);cv2.imwrite(str(masks/row.cup_mask_path),cup)
    report=diagnostic.roundtrip(run,images,masks,show=False)
    assert not report['cup_retained'] and report['transformed_counts']['cup']==0
    with pytest.raises(ValueError,match='no cup pixels'):
        diagnostic.fit_debug(run,images,masks,roundtrip_reviewed=True,show=False)


@pytest.mark.parametrize('unsafe_flag',['RUN_FINAL_TEST','SHOW_TEST_OVERLAYS','RUN_FULL_TRAINING','RUN_SMOKE_TEST','PUBLISH_TO_DRIVE'])
def test_debug_cell_rejects_non_debug_execution(unsafe_flag):
    root=Path(__file__).resolve().parents[1]
    notebook=json.loads((root/'notebooks/10_unet_segmentation.ipynb').read_text())
    ns={}
    exec(''.join(notebook['cells'][1]['source']),ns)
    ns['RUN_TARGET_ROUNDTRIP']=True;ns[unsafe_flag]=True
    source=next(''.join(c['source']) for c in notebook['cells'] if c['id']=='unet-debug-roundtrip')
    with pytest.raises(ValueError,match='isolated diagnostics'):
        exec(source,ns)


def test_lower_lr_trial_is_isolated_recorded_and_cannot_overwrite(prepared,monkeypatch):
    run,images,masks,_,_=prepared
    import glaucoma.segmentation.unet as unet
    original_factory=unet.build_unet;rates=[]
    def build(*args):
        model=original_factory(*args)
        rates.append(float(model.optimizer.learning_rate.numpy()))
        return model
    monkeypatch.setattr(unet,'build_unet',build)
    before=snapshot(run)
    tag='debug_lr_0p1'
    diagnostic.roundtrip(run,images,masks,tag=tag,show=False)
    result=diagnostic.fit_debug(run,images,masks,tag=tag,epochs=1,
        roundtrip_reviewed=True,learning_rate_scale=0.1,show=False)
    assert np.isclose(rates[0],0.0001)
    assert result['original_learning_rate']==0.001 and result['effective_learning_rate']==0.0001
    saved=json.loads((run/f'diagnostics/unet_v1/{tag}/one_image/settings.json').read_text())
    assert saved['settings']['learning_rate']==0.0001 and saved['learning_rate_scale']==0.1
    assert all(path.read_bytes()==value for path,value in before.items())
    with pytest.raises(FileExistsError,match='NEW DEBUG_TAG'):
        diagnostic.fit_debug(run,images,masks,tag=tag,epochs=1,
            roundtrip_reviewed=True,learning_rate_scale=0.1,show=False)
    # Synthetic passed gate: a six-image comparison cannot silently switch back to LR 1x.
    report=run/f'diagnostics/unet_v1/{tag}/one_image/report.json'
    gate=json.loads(report.read_text());gate['both_model_dice_target_met']=True;report.write_text(json.dumps(gate))
    with pytest.raises(ValueError,match='must match'):
        diagnostic.fit_debug(run,images,masks,tag=tag,kind='six_image',epochs=1,
            roundtrip_reviewed=True,learning_rate_scale=1.0,show=False)


@pytest.mark.parametrize('scale',[0,-1,float('nan'),float('inf'),True,'0.1'])
def test_invalid_debug_lr_scale_is_rejected_before_any_work(scale):
    with pytest.raises(ValueError,match='DEBUG_LR_SCALE'):
        diagnostic.fit_debug('/unused','/unused','/unused',learning_rate_scale=scale,show=False)
