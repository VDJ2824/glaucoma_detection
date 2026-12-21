"""Synthetic segmentation tests: no real retinal training, test inference or Drive writes."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from glaucoma.segmentation.unet_data import (
    EXCLUSIONS, REASON, apply_exclusion_policy, augment_pair, inverse_classes,
    letterbox, mask_classes, restore_preparation, split_training,
)
from glaucoma.segmentation.unet_workflow import (
    SESSION10, evaluate_test, load_best, paths, prepare_experiment, publish_experiment,
    restore_experiment, score_prediction, train_experiment,
)
from glaucoma.segmentation.rimone import DERIVED, SESSION
from glaucoma.utils.drive_handoff import sha256_file
from test_kaggle_session_chain import FakeDrive


def settings():
    return dict(input_size=[16,24], base_filters=2, batch_size=2, learning_rate=0.001,
                epochs=1, patience=2, seed=42, validation_fraction=0.15,
                smoke_epochs=2, smoke_dice_target=0.9,
                augmentation=dict(flip_probability=0.5, rotation_degrees=10))


def references():
    disc = np.zeros((12,20), np.uint8); disc[2:10,3:17] = 255
    cup = np.zeros_like(disc); cup[4:8,7:13] = 255
    return disc,cup


def original_manifest():
    rows=[]
    for split, count in [('train',307),('test',173)]:
        for i in range(count):
            name=f'{split}_{i:03d}'
            rows.append(dict(image_id=name, split=split, valid=True, errors='', reference_vcdr=0.5,
                             image_path=name+'.png', disc_mask_path=name+'-1-Disc-T.png', cup_mask_path=name+'-1-Cup-T.png'))
    rows.extend(dict(image_id=name,split=split,valid=False,errors=REASON,reference_vcdr=np.nan,
                     image_path=name+'.png',disc_mask_path=name+'-1-Disc-T.png',cup_mask_path=name+'-1-Cup-T.png')
                for name,split in EXCLUSIONS.items())
    frame=pd.DataFrame(rows)
    summary=dict(total=485,valid=480,invalid=5,invalid_cases=[dict(image_id=k,split=v,errors=REASON) for k,v in EXCLUSIONS.items()])
    return frame,summary


@pytest.fixture
def handoff(tmp_path):
    run=tmp_path/'source/runs/rimone_seg_v1'
    frame,summary=original_manifest()
    for relative in (*DERIVED,SESSION): (run/relative).parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(run/DERIVED[0],index=False)
    (run/DERIVED[1]).write_text(json.dumps(summary))
    payload=dict(notebook='09',run_name=run.name,transfer='verified',stage_status='needs_review',split_variant='partitioned_by_hospital',
                 artifacts={r:sha256_file(run/r) for r in DERIVED})
    (run/SESSION).write_text(json.dumps(payload))
    return run,frame,summary


def test_exact_exclusions_and_reproducible_split():
    frame,summary=original_manifest()
    with pytest.raises(ValueError,match='Explicitly'):
        apply_exclusion_policy(frame,summary)
    valid,excluded=apply_exclusion_policy(frame,summary,accept=True)
    assert set(excluded.image_id)==set(EXCLUSIONS)
    first=split_training(valid)
    pd.testing.assert_frame_equal(first,split_training(valid.sample(frac=1,random_state=3)))
    assert first.split.value_counts().to_dict()=={'train':260,'test':173,'validation':47}
    assert set(first.loc[first.split.eq('test'),'image_id'])==set(valid.loc[valid.split.eq('test'),'image_id'])
    assert first.loc[first.split.eq('validation'),'official_split'].eq('train').all()
    changed=frame.copy();changed.loc[changed.image_id.eq('r2_Im347'),'errors']='other issue'
    with pytest.raises(ValueError,match='Unexpected exclusions'):
        apply_exclusion_policy(changed,summary,accept=True)


def test_verified_patient_split_and_official_test_isolation():
    frame=pd.DataFrame(dict(image_id=[f'i{i}' for i in range(22)],split=['train']*20+['test']*2))
    patients=pd.DataFrame(dict(image_id=frame.image_id,patient_id=[f'p{i//2}' for i in range(22)]))
    with pytest.raises(ValueError,match='verified'):
        split_training(frame,patients=patients)
    result=split_training(frame,patients=patients,patients_verified=True)
    assert result.groupby('patient_id').split.nunique().max()==1
    patients.loc[21,'patient_id']='p0'
    with pytest.raises(ValueError,match='overlaps official'):
        split_training(frame,patients=patients,patients_verified=True)


def test_class_conversion_letterbox_inverse_and_vcdr():
    disc,cup=references();classes=mask_classes(disc,cup)
    assert np.array_equal(classes>0,disc>0) and np.array_equal(classes==2,cup>0)
    image=np.repeat((classes*100)[...,None],3,axis=-1)
    resized,labels,transform=letterbox(image,classes,(24,40))
    restored=inverse_classes(labels,transform)
    assert np.array_equal(restored,classes)
    metrics=score_prediction(classes,restored)
    assert metrics['disc_dice']==metrics['cup_dice']==1.0
    assert metrics['reference_vcdr']==0.5 and metrics['vcdr_absolute_error']==0
    assert resized.dtype==np.float32 and 0<=resized.min()<=resized.max()<=1
    empty=score_prediction(classes,np.zeros_like(classes))
    assert empty['empty_cup'] and empty['empty_disc'] and empty['unusable_vcdr']
    assert empty['reference_vcdr']==0.5 and empty['predicted_vcdr'] is None
    assert empty['disc_dice']==empty['cup_dice']==0
    damaged=cup.copy();damaged[0,0]=255
    with pytest.raises(ValueError,match='contained'):
        mask_classes(disc,damaged)
    with pytest.raises(ValueError,match='Prediction shape'):
        inverse_classes(classes,transform)


def test_paired_flip_and_rotation_preserve_classes():
    disc,cup=references();classes=mask_classes(disc,cup)
    image=np.repeat(classes[...,None],3,axis=-1).astype(np.float32)
    flipped,targets=augment_pair(image,classes,np.random.default_rng(42),flip_probability=1,rotation_degrees=0)
    assert np.array_equal(flipped[...,0],targets)
    assert np.array_equal(targets,classes[:,::-1])
    a,b=augment_pair(image,classes,np.random.default_rng(42))
    c,d=augment_pair(image,classes,np.random.default_rng(42))
    assert np.array_equal(a,c) and np.array_equal(b,d) and set(np.unique(b))<={0,1,2}


def test_restore_original09_integrity_and_new_split_records(handoff,tmp_path):
    source,_,_=handoff;remote=FakeDrive(tmp_path/'drive')
    destination=remote.path('gdrive:artifacts/runs/rimone_seg_v1')
    for relative in (*DERIVED,SESSION):
        (destination/relative).parent.mkdir(parents=True,exist_ok=True)
        (destination/relative).write_bytes((source/relative).read_bytes())
    run=tmp_path/'runtime/runs/rimone_seg_v1'
    restore_preparation(run,remote)
    original=(run/DERIVED[0]).read_bytes()
    frame,config=prepare_experiment(run,settings(),accept_exclusions=True)
    assert (run/DERIVED[0]).read_bytes()==original
    assert (paths(run)['excluded']).is_file()
    prepare_experiment(run,settings(),accept_exclusions=True)
    different=settings();different['validation_fraction']=0.2
    with pytest.raises(ValueError,match='differ'):
        prepare_experiment(run,different,accept_exclusions=True)
    (destination/DERIVED[0]).write_text('tampered')
    with pytest.raises(ValueError,match='hash mismatch'):
        restore_preparation(tmp_path/'fresh/runs/rimone_seg_v1',remote)


def test_missing09_reports_exact_drive_path(tmp_path):
    remote=FakeDrive(tmp_path/'empty-drive')
    with pytest.raises(FileNotFoundError,match='rimone_seg_v1/sessions/09/session.json'):
        restore_preparation(tmp_path/'runs/rimone_seg_v1',remote)


def test_prepared_publish_failure_no10_and_retry_no_raw_files(handoff,tmp_path):
    run,_,_=handoff;prepare_experiment(run,settings(),accept_exclusions=True)
    (run/'raw.png').write_bytes(b'not transferable')
    remote=FakeDrive(tmp_path/'drive');remote.fail.add('verify U-Net artifacts')
    with pytest.raises(Exception,match='synthetic network failure'):
        publish_experiment(run,remote)
    target=remote.path('gdrive:artifacts/runs/rimone_seg_v1')
    assert not (target/SESSION10).exists()
    remote.fail.clear();record=publish_experiment(run,remote)
    assert record['stage_status']=='prepared' and not record['training_completed']
    assert not any(p.suffix=='.png' for p in target.rglob('*'))
    recovered=tmp_path/'recovered/runs/rimone_seg_v1'
    for relative in (*DERIVED,SESSION):
        (recovered/relative).parent.mkdir(parents=True,exist_ok=True)
        (recovered/relative).write_bytes((run/relative).read_bytes())
    restore_experiment(recovered,remote)
    assert (recovered/paths(run)['splits'].relative_to(run)).read_bytes()==paths(run)['splits'].read_bytes()


def test_unet_loss_metrics_serialization_and_finite_training(tmp_path):
    import tensorflow as tf
    from glaucoma.segmentation.unet import build_unet, segmentation_loss, mean_disc_cup_dice
    model=build_unet((16,24),base_filters=2)
    x=np.random.default_rng(42).random((2,16,24,3),dtype=np.float32)
    y=np.zeros((2,16,24),np.int32);y[:,3:13,4:20]=1;y[:,6:10,8:16]=2
    prediction=model(x)
    assert prediction.shape==(2,16,24,3)
    np.testing.assert_allclose(prediction.numpy().sum(-1),1,atol=1e-6)
    assert np.isfinite(segmentation_loss(y,prediction).numpy()).all()
    before=[w.numpy().copy() for w in model.trainable_weights]
    result=model.train_on_batch(x,y,return_dict=True)
    assert all(np.isfinite(value) for value in result.values())
    assert any(not np.array_equal(old,new.numpy()) for old,new in zip(before,model.trainable_weights))
    perfect=tf.one_hot(y,3)
    np.testing.assert_allclose(mean_disc_cup_dice(y,perfect),[1,1])
    checkpoint=tmp_path/'synthetic.keras';model.save(checkpoint)
    loaded=tf.keras.models.load_model(checkpoint)
    np.testing.assert_allclose(loaded(x),model(x),atol=1e-6)
    tf.keras.backend.clear_session()


def test_loader_partial_batches_validation_determinism_and_test_guard(monkeypatch):
    import glaucoma.segmentation.unet as module
    accessed=[]
    def sample(row,*args):
        accessed.append(row['split'])
        assert row['split']!='test'
        return np.zeros((16,24,3),np.float32),np.zeros((16,24),np.uint8),{},None
    monkeypatch.setattr(module,'load_sample',sample)
    frame=pd.DataFrame(dict(image_id=['a','b','c','d'],split=['validation']*3+['test']))
    monkeypatch.setattr(module,'augment_pair',lambda *a,**kw:pytest.fail('Validation must never augment'))
    data=module.make_dataset(frame,'unused','unused',settings(),'validation')
    assert [len(x) for x,y in data]==[2,1]
    assert [len(x) for x,y in data]==[2,1]
    assert set(accessed)=={'validation'}
    with pytest.raises(ValueError,match='test partition'):
        module.make_dataset(frame,'unused','unused',settings(),'test')


def test_synthetic_full_fit_smoke_isolation_and_no_test_reads(handoff,monkeypatch,tmp_path):
    import tensorflow as tf
    import glaucoma.segmentation.unet as model_module
    import glaucoma.segmentation.unet_workflow as workflow
    from glaucoma.segmentation.unet_data import letterbox
    run,_,_=handoff
    prepare_experiment(run,settings(),accept_exclusions=True)
    disc,cup=references();classes=mask_classes(disc,cup)
    accessed=[]
    def sample(row,*args):
        accessed.append(row['split'])
        assert row['split']!='test'
        image=np.repeat((classes*100)[...,None],3,axis=-1)
        return (*letterbox(image,classes,(16,24)),classes)
    monkeypatch.setattr(workflow,'load_sample',sample)
    monkeypatch.setattr(model_module,'load_sample',sample)
    original_loader=model_module.make_dataset
    def tiny(frame,ir,mr,config,split,**kw):
        subset=frame.loc[frame.split.eq(split)].head(2)
        return original_loader(subset,ir,mr,config,split,**kw)
    monkeypatch.setattr(model_module,'make_dataset',tiny)
    state=train_experiment(run,'unused','unused')
    assert state['status']=='complete' and state['best_epoch']==1
    model,_,_=load_best(run)
    assert model.output_shape[-1]==3
    with pytest.raises(FileExistsError,match='already exist'):
        train_experiment(run,'unused','unused')
    smoke=train_experiment(run,'unused','unused',smoke=True,smoke_count=4)
    assert smoke['status']=='smoke_complete' and len(smoke['image_ids'])==4
    assert paths(run,'unet_v1_smoke')['history'].is_file()
    assert (paths(run)['checkpoints']/'best.keras').is_file()
    assert set(accessed)<={'train','validation'}
    remote=FakeDrive(tmp_path/'trained-drive')
    payload=publish_experiment(run,remote)
    assert payload['stage_status']=='trained' and not payload['test_evaluated']
    assert not any('_smoke' in relative for relative in payload['artifacts'])
    recovered=tmp_path/'fresh/runs/rimone_seg_v1'
    for relative in (*DERIVED,SESSION):
        (recovered/relative).parent.mkdir(parents=True,exist_ok=True)
        (recovered/relative).write_bytes((run/relative).read_bytes())
    prepare_experiment(recovered,settings(),accept_exclusions=True)
    with pytest.raises(ValueError,match='Protecting completed remote'):
        publish_experiment(recovered,remote)
    restore_experiment(recovered,remote)
    restored,_,_=load_best(recovered)
    assert restored.output_shape[-1]==3
    tf.keras.backend.clear_session()


def test_final_evaluation_original_geometry_empty_count_and_denominator(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import glaucoma.segmentation.unet_workflow as workflow
    run=tmp_path/'runs/rimone_seg_v1';p=paths(run)
    p['checkpoints'].mkdir(parents=True);(p['checkpoints']/'best.keras').write_bytes(b'synthetic checkpoint hash fixture')
    frame=pd.DataFrame(dict(image_id=[str(i) for i in range(173)],split=['test']*173))
    disc,cup=references();classes=mask_classes(disc,cup)
    image=np.repeat((classes*100)[...,None],3,axis=-1)
    rgb,labels,transform=letterbox(image,classes,(24,40))
    calls=[]
    def sample(row,*args):
        calls.append(row['image_id'])
        return rgb,labels,transform,classes
    class Model:
        count=0
        def __call__(self,x,training=False):
            predicted=np.zeros_like(labels) if self.count==0 else labels
            self.count+=1
            return SimpleNamespace(numpy=lambda:np.eye(3,dtype=np.float32)[predicted][None])
    config=dict(settings=dict(input_size=[24,40]),official_test_coverage=dict(included=173,official=174,excluded=1))
    monkeypatch.setattr(workflow,'load_best',lambda *a:(Model(),config,frame))
    monkeypatch.setattr(workflow,'load_sample',sample)
    result=evaluate_test(run,'unused','unused')
    assert len(calls)==173 and result['vcdr_mae_denominator']==172
    assert result['no_usable_vcdr']==result['empty_disc_predictions']==result['empty_cup_predictions']==1
    assert result['vcdr_mae']==0 and result['coverage']['official']==174
    assert np.isclose(result['disc_dice_mean'],172/173)
    with pytest.raises(FileExistsError,match='already evaluated'):
        evaluate_test(run,'unused','unused')


def test_notebook_disabled_defaults_no_side_effects(tmp_path,monkeypatch):
    import ast
    repo=Path(__file__).resolve().parents[1]
    notebook=json.loads((repo/'notebooks/10_unet_segmentation.ipynb').read_text())
    monkeypatch.chdir(repo)
    namespace={}
    before={p for p in tmp_path.rglob('*')}
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            assert not cell['outputs'] and cell['execution_count'] is None
            ast.parse(''.join(cell['source']))
            exec(''.join(cell['source']),namespace)
    for flag in ('RUN_KAGGLE_SETUP','RESTORE_SESSION09','RESTORE_TRAINED_RUN','ACCEPT_REFERENCE_EXCLUSIONS',
                 'PREPARE_EXPERIMENT','RUN_SMOKE_TEST','RUN_FULL_TRAINING','RUN_FINAL_TEST','PUBLISH_TO_DRIVE'):
        assert namespace[flag] is False
    assert namespace['SETTINGS']['input_size']==[512,512]
    assert before=={p for p in tmp_path.rglob('*')}
