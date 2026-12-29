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
def prepared(handoff,tmp_path,request):
    run,frame,summary=handoff
    config=settings();config['input_size']=[64,64];config['smoke_epochs']=1
    config.update(getattr(request,'param',{}))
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
    old=json.loads(subprocess.check_output(['git','show',f'3730835:{path}'],cwd=root,text=True))
    new=json.loads((root/path).read_text())
    additions={'unet-weighted-preflight-guide','unet-weighted-preflight'}
    retained=[c for c in new['cells'] if c['id'] not in additions]
    assert [c['id'] for c in retained]==[c['id'] for c in old['cells']]
    for before,cell in zip(old['cells'],retained):
        assert {k:v for k,v in before.items() if k!='source'}=={k:v for k,v in cell.items() if k!='source'}
        if cell['cell_type']=='code' and cell['id'] not in {'rimone-10-01','rimone-10-05','rimone-10-07'}:
            source=''.join(cell['source'])
            if cell['id']=='unet-debug-roundtrip':
                source=source.replace('PUBLISH_TO_DRIVE, RUN_PREFLIGHT','PUBLISH_TO_DRIVE')
            assert source==''.join(before['source'])
    headings=[line for c in new['cells'] if c['cell_type']=='markdown'
              for line in ''.join(c['source']).splitlines() if line.startswith('## ')]
    assert [h.split('.')[0] for h in headings]==[f'## {i}' for i in range(1,9)]
    original_settings={};current_settings={}
    exec(''.join(old['cells'][1]['source']),original_settings)
    exec(''.join(new['cells'][1]['source']),current_settings)
    old_defaults=original_settings['SETTINGS'].copy();new_defaults=current_settings['SETTINGS'].copy()
    old_defaults.pop('source_revision');new_defaults.pop('source_revision')
    assert new_defaults.pop('loss_mode')=='baseline'
    assert new_defaults.pop('class_weights') is None
    assert old_defaults==new_defaults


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


def test_post_update_output_is_the_only_source_for_metrics_and_panels(prepared,monkeypatch):
    import tensorflow as tf
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import hashlib
    import glaucoma.segmentation.unet as unet
    run,images,masks,_,_=prepared
    calls=[];panels=[];factory=unet.build_unet
    def build(*args):
        model=factory(*args);original_call=model.call
        def invoke(inputs,*a,**kw):
            value=original_call(inputs,*a,**kw)
            if not tf.inside_function():
                calls.append((int(model.optimizer.iterations.numpy()),hashlib.sha256(inputs.numpy().tobytes()).hexdigest(),value.numpy().copy(),id(model)))
            return value
        model.call=invoke
        model.evaluate=lambda *a,**kw:pytest.fail('No second final evaluation forward allowed')
        return model
    monkeypatch.setattr(unet,'build_unet',build)
    monkeypatch.setattr(tf.keras.models,'load_model',lambda *a,**kw:pytest.fail('Diagnostic must not reload a checkpoint'))
    overlay=diagnostic._overlay
    def plot(axis,image,labels,title):
        if title=='Model grid: prediction':panels.append(labels.copy())
        return overlay(axis,image,labels,title)
    monkeypatch.setattr(diagnostic,'_overlay',plot);monkeypatch.setattr(plt,'show',lambda:None)
    diagnostic.roundtrip(run,images,masks,tag='postupdate',show=False)
    result=diagnostic.fit_debug(run,images,masks,tag='postupdate',epochs=2,roundtrip_reviewed=True,show=True)
    assert [c[0] for c in calls]==[0,1,2]  # initial loss, then exactly one forward after each update
    audit=result['post_update_audit']
    assert audit['optimizer_iteration']==2 and audit['same_fitted_model_instance'] and not audit['checkpoint_reloaded']
    assert audit['input_tensor_sha256']==calls[-1][1] and audit['model_object_id']==str(calls[-1][3])
    labels=np.argmax(calls[-1][2][0],axis=-1)
    assert np.array_equal(panels[0],labels)
    report=result['per_image'][0]
    assert report['predicted_counts']['cup']==int(np.count_nonzero(labels==2))
    trace=pd.read_csv(run/'diagnostics/unet_v1/postupdate/one_image/post_update_hard_dice.csv')
    assert trace.optimizer_iteration.tolist()==[1,2]
    assert np.isclose(trace.iloc[-1].hard_disc_dice,report['model_disc_dice'])
    assert np.isclose(trace.iloc[-1].hard_cup_dice,report['model_cup_dice'])
    assert audit['max_manual_keras_dice_difference']<1e-6
    plt.close('all')


def test_weighted_ce_math_and_serialization():
    import tensorflow as tf
    from glaucoma.segmentation.unet_debug_losses import WeightedSparseCE
    target=tf.constant([[[0,1,2]]],tf.int32)
    probabilities=tf.constant([[[[.8,.1,.1],[.1,.8,.1],[.45,.45,.1]]]],tf.float32)
    loss=WeightedSparseCE([1,1,4])
    expected=(-2*np.log(.8)-4*np.log(.1))/6
    assert np.isclose(float(loss(target,probabilities)),expected)
    copied=tf.keras.losses.deserialize(tf.keras.losses.serialize(loss))
    assert copied.class_weights==(1.,1.,4.)
    assert np.isclose(float(copied(target,probabilities)),expected)


def test_weighted_trial_uses_same_initial_weights_only_after_failed_audited_fit(prepared,monkeypatch):
    import tensorflow as tf
    run,images,masks,_,_=prepared
    before=snapshot(run)
    diagnostic.roundtrip(run,images,masks,tag='weighted_trial',show=False)
    root=run/'diagnostics/unet_v1/weighted_trial'
    baseline=diagnostic.fit_debug(run,images,masks,tag='weighted_trial',epochs=1,roundtrip_reviewed=True,show=False)
    gate=root/'one_image/report.json'
    # Synthetic eligibility fixtures exercise the guard independently of random convergence.
    trial=dict(baseline);trial['both_model_dice_target_met']=True;gate.write_text(json.dumps(trial))
    with pytest.raises(ValueError,match='failed audited baseline'):
        diagnostic.fit_debug(run,images,masks,tag='weighted_trial',epochs=1,roundtrip_reviewed=True,show=False,loss_mode='cup_weighted_ce')
    trial['both_model_dice_target_met']=False;gate.write_text(json.dumps(trial))
    weighted=diagnostic.fit_debug(run,images,masks,tag='weighted_trial',epochs=1,roundtrip_reviewed=True,show=False,loss_mode='cup_weighted_ce')
    assert weighted['initial_weights_sha256']==baseline['initial_weights_sha256']
    assert weighted['post_update_audit']['input_tensor_sha256']==baseline['post_update_audit']['input_tensor_sha256']
    assert weighted['class_weights']==[1,1,4] and weighted['loss_mode']=='cup_weighted_ce'
    assert (root/'one_image_weighted/post_update_hard_dice.csv').is_file()
    restored=tf.keras.models.load_model(root/'one_image_weighted/model.keras')
    assert type(restored.loss).__name__=='WeightedSparseCE'
    assert all(path.read_bytes()==value for path,value in before.items())
    passed=dict(weighted);passed['both_model_dice_target_met']=True
    (root/'one_image_weighted/report.json').write_text(json.dumps(passed))
    with pytest.raises(ValueError,match='weights must match'):
        diagnostic.fit_debug(run,images,masks,tag='weighted_trial',kind='six_image',epochs=1,roundtrip_reviewed=True,show=False,loss_mode='cup_weighted_ce',class_weights=[1,1,5])


@pytest.mark.parametrize('prepared',[{'batch_size':4}],indirect=True)
def test_weighted_six_worst_epoch_checkpoint_and_update_exposure_accounting(prepared,monkeypatch):
    import tensorflow as tf
    run,images,masks,_,cohort=prepared
    source='passed_weighted'
    diagnostic.roundtrip(run,images,masks,tag=source,show=False)
    baseline=diagnostic.fit_debug(run,images,masks,tag=source,epochs=1,roundtrip_reviewed=True,learning_rate_scale=0.1,show=False)
    root=run/f'diagnostics/unet_v1/{source}'
    gate=dict(baseline);gate['both_model_dice_target_met']=False
    (root/'one_image/report.json').write_text(json.dumps(gate))
    weighted=diagnostic.fit_debug(run,images,masks,tag=source,epochs=1,roundtrip_reviewed=True,learning_rate_scale=0.1,loss_mode='cup_weighted_ce',show=False)
    # Synthetic passed source fixture; actual diagnostic metrics remain measured, not fabricated.
    gate=dict(weighted);gate['both_model_dice_target_met']=True
    (root/'one_image_weighted/report.json').write_text(json.dumps(gate))
    before=snapshot(run);captured=[];measure=diagnostic._measure
    def inspect(rows,ir,samples,probabilities,show=False):
        captured.append((np.stack([sample[0] for sample in samples]),probabilities.copy()))
        return measure(rows,ir,samples,probabilities,show=show)
    monkeypatch.setattr(diagnostic,'_measure',inspect)
    # Tiny synthetic budget: two updates/epoch, report at 4 updates / 2 exposures.
    result=diagnostic.fit_debug(run,images,masks,tag='six_budget',source_tag=source,kind='six_image',epochs=3,
        roundtrip_reviewed=True,learning_rate_scale=0.1,loss_mode='cup_weighted_ce',show=False,
        select_best_epoch=True,require_recorded_smoke=True,comparison_updates=4)
    destination=run/'diagnostics/unet_v1/six_budget/six_image_weighted'
    per_epoch=pd.read_csv(destination/'epoch_per_image.csv')
    selection=result['epoch_selection']
    worst=per_epoch.groupby('epoch')[['disc_dice','cup_dice']].min().min(axis=1)
    assert selection['selected_epoch']==int(worst.idxmax())
    assert np.isclose(selection['worst_image_mask_dice'],worst.max())
    assert selection['updates_per_epoch']==2
    assert selection['comparison']['epoch']==2 and selection['comparison']['optimizer_updates']==4
    assert selection['comparison']['exposures_per_image']==2
    assert selection['total_optimizer_updates']==selection['completed_epochs']*2
    assert selection['all_six_both_masks_same_epoch']==bool(worst.max()>=0.9)
    assert result['image_ids']==cohort.image_id.tolist() and result['cohort_source']=='existing_smoke_record'
    restored=tf.keras.models.load_model(destination/'best.keras',compile=False)
    np.testing.assert_allclose(restored(captured[-1][0],training=False).numpy(),captured[-1][1],atol=1e-6)
    # Public wrapper: 300-update comparison is epoch 150 with this exact batch size.
    wrapped=diagnostic.weighted_six_debug(run,images,masks,source_tag=source,tag='strict_six',epochs=1,roundtrip_reviewed=True,show=False)
    assert wrapped['epoch_selection']['planned_comparison_epoch']==150
    assert wrapped['epoch_selection']['comparison_update_budget']==300
    assert wrapped['class_weights']==weighted['class_weights'] and wrapped['effective_learning_rate']==0.0001
    assert all(path.read_bytes()==value for path,value in before.items())
    state=paths(run,'unet_v1_smoke')['state'];original=state.read_bytes();state.unlink()
    try:
        with pytest.raises(FileNotFoundError,match='Exact original smoke IDs required'):
            diagnostic.weighted_six_debug(run,images,masks,source_tag=source,tag='no_reconstructed_ids',epochs=1,roundtrip_reviewed=True,show=False)
    finally:state.write_bytes(original)
    with pytest.raises(ValueError,match='separate'):
        diagnostic.weighted_six_debug(run,images,masks,source_tag=source,tag=source,epochs=1,show=False)


def test_attached_evidence_is_staged_without_changing_bytes(prepared,tmp_path):
    run,_,_,_,cohort=prepared
    _,_,_,_,proof=diagnostic._context(run,'unet_v1','imported_tag')
    attached=tmp_path/'input';attached.mkdir()
    report=attached/'downloaded_report.json'
    report.write_text(json.dumps(dict(**proof,loss_mode='cup_weighted_ce',both_model_dice_target_met=True,
        post_update_audit=dict(verified=True),image_ids=[cohort.iloc[0].image_id],learning_rate_scale=0.1)))
    original=report.read_bytes()
    missing=diagnostic.stage_weighted_six_evidence(run,source_tag='imported_tag',one_image_report=report)
    destination=run/'diagnostics/unet_v1/imported_tag/one_image_weighted/report.json'
    assert destination.read_bytes()==original and report.read_bytes()==original
    assert len(missing)==1 and missing[0].endswith('roundtrip.json')  # original smoke record exists in fixture
    trip=attached/'original_roundtrip.json'
    trip.write_text(json.dumps(dict(**proof,image_id=cohort.iloc[0].image_id,cup_retained=True)))
    smoke=attached/'original_smoke.json';smoke.write_bytes(paths(run,'unet_v1_smoke')['state'].read_bytes())
    assert diagnostic.stage_weighted_six_evidence(run,source_tag='imported_tag',roundtrip_report=trip,smoke_record=smoke)==[]
    assert (run/'diagnostics/unet_v1/imported_tag/roundtrip.json').read_bytes()==trip.read_bytes()
    report.write_text(json.dumps(dict(**proof,loss_mode='cup_weighted_ce',both_model_dice_target_met=True,
        post_update_audit=dict(verified=True),image_ids=[cohort.iloc[1].image_id],learning_rate_scale=0.1)))
    with pytest.raises(FileExistsError,match='Existing evidence differs'):
        diagnostic.stage_weighted_six_evidence(run,source_tag='imported_tag',one_image_report=report)
    assert destination.read_bytes()==original
    invalid=attached/'wrong_run.json';invalid.write_text(json.dumps(dict(config_sha256='wrong')))
    with pytest.raises(ValueError,match='different frozen'):
        diagnostic.stage_weighted_six_evidence(run,source_tag='bad_import',one_image_report=invalid)
    assert not (run/'diagnostics/unet_v1/bad_import').exists()


def test_weighted_one_report_restore_from_drive_is_verified_and_does_not_invent_evidence(prepared,tmp_path):
    from test_kaggle_session_chain import FakeDrive
    run,_,_,_,cohort=prepared
    _,_,_,_,proof=diagnostic._context(run,'unet_v1','drive_tag')
    remote=FakeDrive(tmp_path/'drive')
    relative='metrics/diagnostic_reports/unet_v1/drive_tag/one_image_weighted/report.json'
    source=remote.path('gdrive:artifacts/runs/rimone_seg_v1')/relative
    source.parent.mkdir(parents=True)
    report=dict(**proof,loss_mode='cup_weighted_ce',both_model_dice_target_met=True,
        post_update_audit=dict(verified=True),image_ids=[cohort.iloc[0].image_id],learning_rate_scale=0.1)
    source.write_text(json.dumps(report))
    before=snapshot(run)
    destination=diagnostic.restore_weighted_one_report(run,remote,source_tag='drive_tag')
    assert destination==run/'diagnostics/unet_v1/drive_tag/one_image_weighted/report.json'
    assert destination.read_bytes()==source.read_bytes()
    assert not (destination.parent.parent/'roundtrip.json').exists()
    assert all(path.read_bytes()==value for path,value in before.items())
    assert [operation for operation,_ in remote.calls][:2]==['restore weighted one-image report','verify restored weighted one-image report']
    with pytest.raises(FileNotFoundError,match='report is missing on Drive'):
        diagnostic.restore_weighted_one_report(run,remote,source_tag='missing_tag')
    source.write_text(json.dumps({**report,'config_sha256':'wrong'}))
    with pytest.raises(ValueError,match='different frozen'):
        diagnostic.restore_weighted_one_report(run,remote,source_tag='drive_tag')
    assert json.loads(destination.read_text())==report


@pytest.mark.parametrize('mode', ['off','roundtrip','one_image','weighted_one_image','six_image','weighted_six_image'])
def test_notebook_selects_only_one_diagnostic(mode,tmp_path,monkeypatch):
    from types import SimpleNamespace
    import importlib
    notebook=json.loads((Path(__file__).resolve().parents[1]/'notebooks/10_unet_segmentation.ipynb').read_text())
    cells={c['id']:''.join(c['source']) for c in notebook['cells']}
    ns={}
    exec(cells['rimone-10-01'].replace("DIAGNOSTIC = 'off'",f'DIAGNOSTIC = {mode!r}'),ns)
    internal=['RUN_TARGET_ROUNDTRIP','RUN_ONE_IMAGE_OVERFIT','RUN_WEIGHTED_ONE_IMAGE','RUN_DEBUG_SIX_IMAGE','RUN_WEIGHTED_SIX_IMAGE']
    assert sum(ns[f] for f in internal)==(mode!='off')
    calls=[]
    def record(name):
        def called(*args,**kwargs):
            calls.append((name,kwargs));return {'diagnostic':name}
        return called
    stub=SimpleNamespace(roundtrip=record('roundtrip'),fit_debug=record('fit'),weighted_six_debug=record('weighted_six'))
    monkeypatch.setattr(importlib,'reload',lambda module:stub)
    monkeypatch.setattr(diagnostic,'stage_weighted_six_evidence',lambda *a,**k:[])
    report=tmp_path/'diagnostics/unet_v1/source/one_image_weighted/report.json'
    report.parent.mkdir(parents=True);report.write_text('{}')
    ns.update(Path=Path,RUN_DIR=tmp_path,image_root=tmp_path/'images',mask_root=tmp_path/'masks',
              WEIGHTED_ONE_IMAGE_TAG='source',DEBUG_TAG='new',DEBUG_LR_SCALE=0.1,
              ROUNDTRIP_REVIEWED=True,DEBUG_IMAGE_ID='fixed_train_id',DEBUG_EPOCHS=300)
    for cell in notebook['cells']:
        if cell['cell_type']=='code' and cell['id'].startswith('unet-debug-'):
            exec(''.join(cell['source']),ns)
    assert len(calls)==(mode!='off')
    if mode=='off':return
    name,kwargs=calls[0]
    if mode=='roundtrip':assert name=='roundtrip' and kwargs['image_id']=='fixed_train_id'
    elif mode=='weighted_six_image':
        assert name=='weighted_six' and kwargs['source_tag']=='source' and kwargs['tag']=='new' and kwargs['epochs']==300
    else:
        assert name=='fit' and kwargs['image_id']=='fixed_train_id'
        assert kwargs['learning_rate_scale']==0.1 and kwargs['epochs']==300
        assert kwargs['kind']==('six_image' if mode=='six_image' else 'one_image')
        if mode=='weighted_one_image':assert kwargs['loss_mode']=='cup_weighted_ce'


@pytest.mark.parametrize('mode',['roundtrip','one_image','weighted_one_image','six_image','weighted_six_image'])
@pytest.mark.parametrize('flag',['RUN_SMOKE_TEST','RUN_FULL_TRAINING','RUN_FINAL_TEST','SHOW_TEST_OVERLAYS','SHOW_PRIVATE_OVERLAYS','SHOW_HISTORY','PUBLISH_TO_DRIVE'])
def test_notebook_settings_reject_conflicts_before_restore(mode,flag):
    notebook=json.loads((Path(__file__).resolve().parents[1]/'notebooks/10_unet_segmentation.ipynb').read_text())
    source=''.join(notebook['cells'][1]['source']).replace("DIAGNOSTIC = 'off'",f'DIAGNOSTIC = {mode!r}')
    source=source.replace(f'{flag} = False',f'{flag} = True')
    with pytest.raises(ValueError,match='isolated diagnostics'):
        exec(source,{})


def test_notebook_unknown_diagnostic_rejected_before_restore():
    notebook=json.loads((Path(__file__).resolve().parents[1]/'notebooks/10_unet_segmentation.ipynb').read_text())
    source=''.join(notebook['cells'][1]['source']).replace("DIAGNOSTIC = 'off'","DIAGNOSTIC = 'typo'")
    with pytest.raises(ValueError,match='Unknown DIAGNOSTIC'):
        exec(source,{})
