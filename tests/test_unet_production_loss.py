"""Production loss selection and fresh-process reload on synthetic data only."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from test_unet_segmentation import handoff,settings,references
from glaucoma.segmentation import unet_workflow as workflow
from glaucoma.segmentation import unet_preflight as loss_helpers

EXPERIMENT='unet_weighted_ce_v2'


@pytest.mark.parametrize('weights',[[1,1,4],(1,2,0.5),[1,1,1]])
def test_prepare_validates_and_records_positive_finite_weights(handoff,weights):
    run,_,_=handoff;options=settings();options.update(loss_mode='cup_weighted_ce',class_weights=weights)
    before=copy.deepcopy(options)
    frame,config=workflow.prepare_experiment(run,options,experiment=EXPERIMENT,accept_exclusions=True)
    assert options==before
    assert config['settings']['loss_mode']=='cup_weighted_ce'
    assert config['settings']['class_weights']==list(weights)
    assert frame.split.value_counts().to_dict()=={'train':260,'validation':47,'test':173}
    assert 'assignment_source' not in config and not (run/'environment/segformer_b0_v1').exists()
    saved=json.loads(workflow.paths(run,EXPERIMENT)['config'].read_text())
    assert saved['settings']['loss_mode']=='cup_weighted_ce' and saved['settings']['class_weights']==list(weights)


@pytest.mark.parametrize('mode,weights',[
    ('invalid',None),('cup_weighted_ce',None),('cup_weighted_ce',[1,4]),
    ('cup_weighted_ce',[1,1,0]),('cup_weighted_ce',[1,-1,4]),
    ('cup_weighted_ce',[1,float('nan'),4]),('cup_weighted_ce',[1,1,float('inf')]),
    ('cup_weighted_ce',[1,1,4,5]),('cup_weighted_ce',1),('baseline',[1,1,4]),
])
def test_prepare_rejects_invalid_loss_configuration_before_writing(handoff,mode,weights):
    run,_,_=handoff;options=settings();options.update(loss_mode=mode,class_weights=weights)
    with pytest.raises(ValueError):
        workflow.prepare_experiment(run,options,experiment=EXPERIMENT,accept_exclusions=True)
    assert not workflow.paths(run,EXPERIMENT)['config'].exists()


def test_baseline_defaults_saved_and_legacy_config_not_rewritten(handoff):
    from glaucoma.segmentation.unet import segmentation_loss
    run,_,_=handoff;options=settings()
    _,config=workflow.prepare_experiment(run,options,accept_exclusions=True)
    assert config['settings']['loss_mode']=='baseline' and config['settings']['class_weights'] is None
    assert loss_helpers.build_for_settings(config['settings']).loss is segmentation_loss
    legacy=copy.deepcopy(config)
    legacy['settings'].pop('loss_mode');legacy['settings'].pop('class_weights')
    path=workflow.paths(run)['config'];workflow._write(path,legacy);before=path.read_bytes()
    _,again=workflow.prepare_experiment(run,options,accept_exclusions=True)
    assert again==legacy and path.read_bytes()==before
    verified,_=workflow._verify_records(workflow.paths(run))
    assert loss_helpers.build_for_settings(verified['settings']).loss is segmentation_loss


@pytest.fixture
def standalone(handoff,tmp_path,monkeypatch):
    run,_,_=handoff;options=settings();options.update(loss_mode='cup_weighted_ce',class_weights=[1,1,4],smoke_epochs=1)
    monkeypatch.setattr(loss_helpers,'source_records',lambda *a,**k:pytest.fail('Ordinary weighted mode requires no SegFormer source'))
    frame,config=workflow.prepare_experiment(run,options,experiment=EXPERIMENT,accept_exclusions=True)
    images=tmp_path/'images';masks=tmp_path/'masks';images.mkdir();masks.mkdir()
    disc,cup=references();rgb=np.full((*disc.shape,3),100,np.uint8)
    for row in frame.loc[frame.split.ne('test')].to_dict('records'):
        cv2.imwrite(str(images/row['image_path']),rgb)
        cv2.imwrite(str(masks/row['disc_mask_path']),disc);cv2.imwrite(str(masks/row['cup_mask_path']),cup)
    return run,images,masks,frame,config


def test_weighted_smoke_really_uses_registered_loss(standalone,monkeypatch):
    import tensorflow as tf
    from glaucoma.segmentation.unet_debug_losses import WeightedSparseCE
    run,images,masks,frame,config=standalone
    original=loss_helpers.build_for_settings;built=[]
    def build(options):
        model=original(options)
        assert isinstance(model.loss,WeightedSparseCE) and model.loss.class_weights==(1,1,4)
        built.append(model);return model
    monkeypatch.setattr(loss_helpers,'build_for_settings',build)
    state=workflow.train_experiment(run,images,masks,experiment=EXPERIMENT,smoke=True,smoke_count=4)
    assert state['smoke'] and state['loss']['class_weights']==[1,1,4]
    assert int(built[0].optimizer.iterations.numpy())>0
    checkpoint=workflow.paths(run,EXPERIMENT+'_smoke')['checkpoints']/'smoke.keras'
    reloaded=tf.keras.models.load_model(checkpoint,compile=True)
    assert isinstance(reloaded.loss,WeightedSparseCE) and reloaded.loss.class_weights==(1,1,4)
    assert not (workflow.paths(run,EXPERIMENT)['checkpoints']/'best.keras').exists()


def test_best_checkpoint_normal_evaluation_path_in_fresh_process(standalone,monkeypatch,tmp_path):
    from glaucoma.segmentation import unet
    run,images,masks,frame,config=standalone
    original=unet.make_dataset
    def tiny(frame,*args,**kwargs):
        return original(frame.groupby('split',group_keys=False).head(2),*args,**kwargs)
    monkeypatch.setattr(unet,'make_dataset',tiny)
    state=workflow.train_experiment(run,images,masks,experiment=EXPERIMENT)
    assert state['status']=='complete' and state['loss']['mode']=='cup_weighted_ce'
    selected,_,_=workflow.load_best(run,EXPERIMENT)
    x=np.full((1,*config['settings']['input_size'],3),0.25,np.float32)
    expected=tmp_path/'expected.npy';np.save(expected,selected(x,training=False).numpy())
    program='''
import json,sys
import numpy as np
from glaucoma.segmentation.unet_workflow import load_best
model,config,_=load_best(sys.argv[1],sys.argv[2])
x=np.full((1,*config['settings']['input_size'],3),0.25,np.float32)
actual=model(x,training=False).numpy();expected=np.load(sys.argv[3])
np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
assert model.loss.__class__.__name__=='WeightedSparseCE'
assert list(model.loss.class_weights)==[1,1,4]
print('RELOAD_RESULT='+json.dumps(dict(loss=model.loss.__class__.__name__,weights=list(model.loss.class_weights),max_absolute_difference=float(np.max(np.abs(actual-expected))))))
'''
    repo=Path(__file__).resolve().parents[1]
    env=dict(os.environ,PYTHONPATH=str(repo/'src'),CUDA_VISIBLE_DEVICES='',TF_CPP_MIN_LOG_LEVEL='3',
             TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',OMP_NUM_THREADS='1')
    child=subprocess.run([sys.executable,'-c',program,str(run),EXPERIMENT,str(expected)],
                         capture_output=True,text=True,env=env,timeout=120)
    assert child.returncode==0,child.stderr[-2000:]
    result=json.loads(next(line.split('=',1)[1] for line in child.stdout.splitlines() if line.startswith('RELOAD_RESULT=')))
    assert result['loss']=='WeightedSparseCE' and result['weights']==[1,1,4]
    assert result['max_absolute_difference']<=1e-6
