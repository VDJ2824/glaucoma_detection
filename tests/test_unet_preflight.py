"""Weighted full-run preflight: synthetic only; no real training or Drive writes."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from test_unet_segmentation import handoff,settings
from test_segformer_segmentation import prepared as segformer_prepared
from test_kaggle_session_chain import FakeDrive
from glaucoma.segmentation import unet_workflow as workflow
from glaucoma.segmentation import unet_preflight as checks
from glaucoma.segmentation.segformer_workflow import paths as segformer_paths,publish as publish_segformer
from glaucoma.utils.drive_handoff import sha256_file

EXPERIMENT='unet_cup_weighted_v1'


@pytest.fixture
def weighted(segformer_prepared):
    run,images,masks,_,frame=segformer_prepared
    options=settings();options.update(loss_mode='cup_weighted_ce',class_weights=[1,1,4],learning_rate=0.0001)
    assignments,config=workflow.prepare_experiment(run,options,experiment=EXPERIMENT,
        accept_exclusions=True,assignments_source='segformer_b0_v1')
    return run,images,masks,assignments,config


def test_weighted_loss_and_exact_source_assignments_are_recorded(weighted,monkeypatch):
    run,images,masks,frame,config=weighted;p=workflow.paths(run,EXPERIMENT);source=segformer_paths(run)
    assert p['splits'].read_bytes()==source['splits'].read_bytes()
    assert config['loss']['mode']=='cup_weighted_ce' and config['loss']['class_weights']==[1,1,4]
    assert config['assignment_source']['assignments_sha256']==sha256_file(source['splits'])
    assert frame.split.value_counts().to_dict()=={'train':260,'validation':47,'test':173}
    monkeypatch.setattr(workflow,'split_training',lambda *a,**k:pytest.fail('Weighted preparation must never resplit'))
    workflow.prepare_experiment(run,config['settings'],experiment=EXPERIMENT,accept_exclusions=True,assignments_source='segformer_b0_v1')
    assert not workflow.paths(run)['config'].exists()  # no original baseline config was created/changed
    with pytest.raises(ValueError,match='before launching'):
        workflow.train_experiment(run,images,masks,experiment=EXPERIMENT)
    assert not p['checkpoints'].exists()


def test_compiled_checkpoint_roundtrip_is_synthetic_and_zero_update(weighted,monkeypatch):
    run,images,masks,_,config=weighted
    monkeypatch.setattr(workflow,'load_sample',lambda *a,**k:pytest.fail('Preflight read retinal pixels'))
    report=checks.preflight(run,EXPERIMENT)
    assert report['status']=='passed' and report['checkpoint_save_reload'] and report['all_weights_identical']
    assert report['optimizer_updates']==0 and not report['training_started']
    assert report['assignments_sha256']==report['source_assignments_sha256']
    assert report['loss']==config['loss']
    p=workflow.paths(run,EXPERIMENT)
    assert not p['checkpoints'].exists() and not p['state'].exists()
    assert checks.require_preflight(run,EXPERIMENT)==report
    stored=p['run']/f'metrics/{EXPERIMENT}/preflight.json'
    report['loss']['class_weights']=[1,1,2]
    workflow._write(stored,report)
    with pytest.raises(ValueError,match='no longer matches'):checks.require_preflight(run,EXPERIMENT)


def test_weighted_full_path_uses_registered_loss_and_scoped_handoff(weighted,tmp_path,monkeypatch):
    import tensorflow as tf
    from glaucoma.segmentation import unet
    from glaucoma.segmentation.unet_debug_losses import WeightedSparseCE
    run,images,masks,frame,config=weighted
    checks.preflight(run,EXPERIMENT)
    original=unet.make_dataset
    def tiny_dataset(frame,*args,**kwargs):
        subset=frame.groupby('split',group_keys=False).head(2)
        return original(subset,*args,**kwargs)
    monkeypatch.setattr(unet,'make_dataset',tiny_dataset)
    state=workflow.train_experiment(run,images,masks,experiment=EXPERIMENT)
    assert state['loss']==config['loss'] and state['status']=='complete'
    model,_,_=workflow.load_best(run,EXPERIMENT)
    assert isinstance(model.loss,WeightedSparseCE) and model.loss.class_weights==(1,1,4)
    drive=FakeDrive(tmp_path/'drive')
    baseline=drive.path(f'gdrive:artifacts/runs/{run.name}/sessions/10/session.json')
    baseline.parent.mkdir(parents=True);baseline.write_text('baseline sentinel')
    payload=workflow.publish_experiment(run,drive,experiment=EXPERIMENT)
    assert payload['stage_status']=='trained' and baseline.read_text()=='baseline sentinel'
    assert drive.path(f'gdrive:artifacts/runs/{run.name}/sessions/10/{EXPERIMENT}/session.json').is_file()
    assert f'metrics/{EXPERIMENT}/preflight.json' in payload['artifacts']
    # Source preparation/SegFormer metadata are restored separately, as in Notebook 10.
    from glaucoma.segmentation.rimone import DERIVED,SESSION
    source=segformer_paths(run)
    source_files=[SESSION,*DERIVED,*[source[k].relative_to(run).as_posix() for k in ('config','splits','excluded')]]
    remote=f'gdrive:artifacts/runs/{run.name}'
    drive.copy(run,remote,source_files)
    recovered=tmp_path/'recovered'/run.name
    drive.copy(remote,recovered,source_files)
    restored=workflow.restore_experiment(recovered,drive,experiment=EXPERIMENT)
    loaded,_,_=workflow.load_best(recovered,EXPERIMENT)
    assert restored['experiment']==EXPERIMENT and isinstance(loaded.loss,WeightedSparseCE)
    assert loaded.loss.class_weights==(1,1,4)


def test_restore_only_assignment_metadata_and_reject_loss_mismatch(segformer_prepared,tmp_path):
    import tensorflow as tf
    run,images,masks,config,frame=segformer_prepared
    drive=FakeDrive(tmp_path/'drive');remote=f'gdrive:artifacts/runs/{run.name}'
    publish_segformer(run,drive)
    fresh=tmp_path/'fresh'/run.name
    from glaucoma.segmentation.unet_data import restore_preparation
    from glaucoma.segmentation.rimone import DERIVED,SESSION
    drive.copy(run,remote,[*DERIVED,SESSION]);restore_preparation(fresh,drive)
    checks.restore_assignment_source(fresh,drive)
    assert segformer_paths(fresh)['splits'].read_bytes()==segformer_paths(run)['splits'].read_bytes()
    assert not (fresh/'checkpoints').exists()
    opts=settings();opts.update(loss_mode='cup_weighted_ce',class_weights=[1,1,4])
    model=checks.build_for_settings(opts)
    with pytest.raises(ValueError,match='compiled loss'):
        checks.check_model_loss(model,dict(class_weights=[1,1,2]))
