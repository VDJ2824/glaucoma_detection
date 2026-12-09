"""Standalone VGG verification; only synthetic data, never ImageNet downloads."""
import ast
import copy
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest
from glaucoma.models.baselines import BASELINE_HEAD, build_baseline
from glaucoma.models.registry import CORE_APPLICATIONS
from glaucoma.training.artifacts import stage_paths
from glaucoma.training.classification import glaucoma_scores
from glaucoma.training.data import make_dataset, load_training_metadata
from glaucoma.training.trainer import configure_stage, train_stage, recover_best_model, layer_trainability
from glaucoma.utils.notebook_runtime import configure_workspace, save_session
from glaucoma.baselines import workflow

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/'experiments/baselines/01_vgg_baseline.ipynb'
tf=pytest.importorskip('tensorflow')


@pytest.fixture(autouse=True)
def clear_models():
    tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(42)
    yield
    tf.keras.backend.clear_session()


@pytest.mark.parametrize('name,count,start,convs',[('vgg16',19,0,13),('vgg19',22,2,15)])
def test_actual_vgg_heads_preprocessing_and_trainable_layers_offline(name,count,start,convs):
    from glaucoma.data.preprocessing import normalize
    from glaucoma.models.factory import get_backbone
    model=build_baseline(name,weights=None)
    assert model.output_shape==(None,2) and model.input_shape==(None,224,224,3)
    head=model.layers[-4:]
    assert isinstance(head[0],tf.keras.layers.GlobalAveragePooling2D)
    assert head[1].units==128 and head[1].activation==tf.keras.activations.relu
    assert head[2].rate==.5 and head[3].activation==tf.keras.activations.softmax
    assert not any(isinstance(l,tf.keras.layers.Rescaling) for l in model.layers)
    image=np.random.default_rng(42).integers(0,256,(224,224,3),dtype=np.uint8)
    expected=getattr(tf.keras.applications,name).preprocess_input(image.astype(np.float32))
    np.testing.assert_array_equal(normalize(image,name),expected)
    result=model(normalize(image,name)[None],training=False).numpy()
    assert glaucoma_scores(result,units=2).shape==(1,)
    configure_stage(model,'stage1',classifier='softmax')
    assert not get_backbone(model).trainable
    configure_stage(model,'stage2',classifier='softmax')
    listing=layer_trainability(model)
    assert listing['layer_count']==count and listing['last_20_start_index']==start
    assert [row['index'] for row in listing['layers'] if row['trainable']]==list(range(start,count))
    assert sum(isinstance(l,tf.keras.layers.Conv2D) and l.trainable for l in get_backbone(model).layers)==convs
    assert name not in CORE_APPLICATIONS


def test_class_one_extraction_core_compatibility_and_invalid_softmax():
    np.testing.assert_array_equal(glaucoma_scores([[.9,.1],[.2,.8],[.5,.5]],2),[.1,.8,.5])
    np.testing.assert_array_equal(glaucoma_scores([[.1],[.8]]),[.1,.8])
    for values in [[[.7,.7]],[[np.nan,0]],[[1.1,-.1]],[[.2]],[]]:
        with pytest.raises(ValueError):glaucoma_scores(values,2)


def tiny_baseline():
    inputs=tf.keras.Input((224,224,3))
    features=tf.keras.layers.AveragePooling2D(32)(inputs)
    features=tf.keras.layers.Conv2D(2,1)(features)
    backbone=tf.keras.Model(inputs,features,name='tiny_vgg')
    backbone.trainable=False
    outer=tf.keras.Input((224,224,3))
    features=tf.keras.layers.GlobalAveragePooling2D()(backbone(outer,training=False))
    features=tf.keras.layers.Dense(128,activation='relu')(features)
    features=tf.keras.layers.Dropout(.5)(features)
    return tf.keras.Model(outer,tf.keras.layers.Dense(2,activation='softmax')(features),name='vgg16')


@pytest.fixture
def synthetic_case(tmp_path):
    image_root=tmp_path/'images';image_root.mkdir()
    cfg=configure_workspace(ROOT/'configs/project.yaml',image_root,tmp_path/'artifacts','synthetic')
    cfg['model'].update(selected='vgg16',weights=None,head=copy.deepcopy(BASELINE_HEAD))
    cfg['baseline']={'flat_image_root':None,'source_manifest_sha256':'synthetic-only'}
    cfg['training']['batch_size']=2
    for stage in ['stage1','stage2']:cfg['training'][stage]['epochs']=1
    rows=[]
    for split,count in [('train',3),('validation',2)]:
        for i in range(count):
            path=image_root/f'{split}{i}.png'
            assert cv2.imwrite(str(path),np.full((21,39,3),80+i*30,np.uint8))
            rows.append(dict(image_id=path.name,image_path=str(path),dataset_name='acrima',patient_id='',label=i%2,split=split))
    rows.append(dict(image_id='test.png',image_path=str(image_root/'test.png'),dataset_name='acrima',patient_id='',label=1,split='test'))
    manifest=Path(cfg['metadata']['output']);pd.DataFrame(rows).to_csv(manifest,index=False)
    return cfg,manifest


def test_sparse_batches_loss_and_class1_metrics(synthetic_case):
    cfg,path=synthetic_case
    metadata=load_training_metadata(path,cfg)
    batches=list(make_dataset(metadata,cfg,'train',label_format='sparse').as_numpy_iterator())
    assert [len(y) for _,y in batches]==[2,1]
    assert all(y.dtype==np.int32 and y.ndim==1 for _,y in batches)
    legacy=list(make_dataset(metadata,cfg,'train').as_numpy_iterator())
    assert legacy[-1][1].shape==(1,1) and legacy[-1][1].dtype==np.float32
    from glaucoma.training.softmax_metrics import ClassOnePrecision,ClassOneRecall,ClassOneAUC
    labels=tf.constant([0,1,1,0],tf.int32)
    outputs=tf.constant([[.9,.1],[.2,.8],[.8,.2],[.3,.7]])
    assert float(tf.keras.losses.SparseCategoricalCrossentropy()(labels,outputs))==pytest.approx(-np.log([.9,.8,.2,.3]).mean())
    for cls,expected in [(ClassOnePrecision,.5),(ClassOneRecall,.5),(ClassOneAUC,.75)]:
        metric=cls();metric.update_state(labels,outputs)
        assert float(metric.result())==pytest.approx(expected)


def test_shared_training_recovery_and_best_stage1_restoration(synthetic_case,monkeypatch):
    cfg,path=synthetic_case
    original=path.read_bytes()
    # Test path is nonexistent: training must never decode or stat it.
    model=tiny_baseline()
    with pytest.raises(ValueError,match='core training excludes VGG'):
        train_stage(cfg,'stage1',model=model,enabled=True,verbose=0)
    first=train_stage(cfg,'stage1',model=model,enabled=True,baseline=True,verbose=0)
    assert first['completed_epochs']==1
    loader=tf.keras.models.load_model;loads=[]
    def tracked(path,*args,**kwargs):
        loads.append(Path(path));return loader(path,*args,**kwargs)
    monkeypatch.setattr(tf.keras.models,'load_model',tracked)
    second=train_stage(cfg,'stage2',enabled=True,baseline=True,verbose=0)
    assert stage_paths(cfg,'stage1')['best'] in loads
    assert second['completed_epochs']==1
    restored=recover_best_model(cfg)
    assert restored.output_shape==(None,2)
    values=restored.test_on_batch(np.zeros((2,224,224,3),np.float32),np.array([0,1],np.int32),return_dict=True)
    assert all(np.isfinite(x) for x in values.values())
    selection=workflow.selected_checkpoint(cfg)
    assert selection['val_loss']==min(first['best_val_loss'],second['best_val_loss'])
    assert selection['threshold']==.5
    changed=copy.deepcopy(cfg);changed['preprocessing']['pad_value']=123
    with pytest.raises(ValueError,match='requested settings'):
        workflow.selected_checkpoint(changed)
    assert path.read_bytes()==original and not (path.parent.parent.parent/'images/test.png').exists()
    assert stage_paths(cfg,'stage2')['directory'].joinpath('trainability.json').is_file()
    assert '/vgg16/checkpoints/' in str(stage_paths(cfg,'stage1')['best'])
    assert not (Path(cfg['checkpoints']['core'])/'vgg16').exists()


def test_test_optin_loads_selected_softmax_and_reports_comparison(synthetic_case,monkeypatch):
    cfg,path=synthetic_case
    train_stage(cfg,'stage1',model=tiny_baseline(),enabled=True,baseline=True,verbose=0)
    train_stage(cfg,'stage2',enabled=True,baseline=True,verbose=0)
    image=Path(cfg['datasets']['acrima']['root'])/'test.png'
    assert cv2.imwrite(str(image),np.full((29,17,3),100,np.uint8))
    monkeypatch.setattr(workflow,'validate_frozen_manifest',lambda p:None) # synthetic fixture only
    with pytest.raises(PermissionError):workflow.evaluate_test(cfg)
    measured=workflow.evaluate_test(cfg,enabled=True)
    assert measured['n']==1 and measured['roc_auc'] is None # no fabricated single-class AUC
    root=stage_paths(cfg,'stage1')['metrics'].parent/'test'
    assert (root/'complete.json').exists()
    assert json.loads((root/'resnet50_comparison.json').read_text())['resnet50_archived']['n']==106
    assert (root/'private_predictions.csv').is_file()
    with pytest.raises(FileExistsError):workflow.evaluate_test(cfg,enabled=True)


def test_original_manifest_hash_is_required_and_model_execution_is_optin(tmp_path):
    path=tmp_path/'not-the-original.csv';path.write_text('image_id,label,split\nnew,0,test\n')
    with pytest.raises(ValueError,match='exact frozen core'):
        workflow.validate_frozen_manifest(path)
    with pytest.raises(PermissionError):workflow.run_stage({},'stage1')
    with pytest.raises(PermissionError):workflow.evaluate_test({})


def test_original_counts_validation_and_portable_config_are_readonly(synthetic_case,monkeypatch,tmp_path):
    cfg,path=synthetic_case
    original=path.read_bytes()
    reference=json.loads((ROOT/workflow.protocol()['reference_frozen']).read_text())
    # Test config/protocol orchestration without substituting a real dataset.
    monkeypatch.setattr(workflow,'validate_frozen_manifest',lambda p:(None,reference))
    cfg['training']['batch_size']=16
    cfg['model']['selected']='mobilenet_v2'
    cfg['model']['head']={'pooling':'global_average','dropout':.2,'units':1,'activation':'sigmoid'}
    untouched=copy.deepcopy(cfg)
    baseline=workflow.prepare_config(cfg,path,tmp_path/'outputs','vgg19',tmp_path/'images')
    assert cfg==untouched and path.read_bytes()==original
    assert baseline['model']['head']==BASELINE_HEAD and baseline['model']['selected']=='vgg19'
    assert baseline['checkpoints']['core']==cfg['checkpoints']['core']
    assert not (tmp_path/'outputs').exists()


def test_baseline_notebook_is_outputfree_disabled_and_syntactically_valid(tmp_path,monkeypatch):
    cfg=configure_workspace(ROOT/'configs/project.yaml',tmp_path/'missing',tmp_path/'artifacts')
    session=save_session(cfg,tmp_path/'session.json');monkeypatch.setenv('GLAUCOMA_SESSION',str(session))
    def forbidden(*a,**kw):raise AssertionError('Default baseline notebook must not process or construct')
    from glaucoma.models import baselines
    for name in ['prepare_config','run_stage','evaluate_test','selected_checkpoint','save_history_plot']:
        monkeypatch.setattr(workflow,name,forbidden)
    monkeypatch.setattr(baselines,'offline_smoke',forbidden)
    book=json.loads(NOTEBOOK.read_text());scope={};before=set(tmp_path.rglob('*'))
    for cell in book['cells']:
        if cell['cell_type']=='code':
            assert cell['outputs']==[] and cell['execution_count'] is None
            source=''.join(cell['source']);ast.parse(source);exec(compile(source,str(NOTEBOOK),'exec'),scope)
    flags=['RUN_PLATFORM_SETUP','CLONE_REPOSITORY','INSTALL_DEPENDENCIES','VERIFY_FROZEN_MANIFEST','RUN_OFFLINE_SMOKE',
           'ALLOW_IMAGENET_DOWNLOAD','RUN_STAGE1','RESUME_STAGE1','RUN_STAGE2','RESUME_STAGE2','SHOW_SELECTION','SAVE_HISTORY_PLOT','RUN_TEST']
    assert all(scope[name] is False for name in flags)
    assert scope['cfg'] is None and scope['BASELINE_MODEL']=='vgg16'
    assert set(tmp_path.rglob('*'))==before


def test_baseline_and_core_prediction_callers_and_partial_batch(synthetic_case):
    from glaucoma.evaluation.inference import predict_model
    cfg,path=synthetic_case
    frame=load_training_metadata(path,cfg).query("split == 'train'").copy()
    frame['_physical_path']=frame.image_path
    calls=[]
    def two_outputs(x,training=False):
        assert training is False;calls.append(len(x));return np.tile([.25,.75],(len(x),1))
    with pytest.raises(ValueError):predict_model(two_outputs,frame,cfg,'vgg16','validation')
    frame['split']='validation'
    result=predict_model(two_outputs,frame,cfg,'vgg16','validation',allow_baseline=True)
    assert calls==[2,1]
    np.testing.assert_array_equal(result.score,[.75]*3)
    def one_output(x,training=False):return np.full((len(x),1),.25)
    legacy=predict_model(one_output,frame,cfg,'resnet50','validation')
    np.testing.assert_array_equal(legacy.score,[.25]*3)


def test_flat_physical_lookup_preserves_original_csv_and_does_not_touch_test(synthetic_case):
    cfg,path=synthetic_case
    table=pd.read_csv(path,keep_default_na=False)
    table['image_path']=['/original/unmounted/'+Path(p).name for p in table.image_path]
    table.to_csv(path,index=False);original=path.read_bytes()
    frame=load_training_metadata(path,cfg,flat_image_root=cfg['datasets']['acrima']['root'])
    assert set(frame.split)=={'train','validation'}
    assert all(Path(p).is_file() for p in frame.image_path)
    assert path.read_bytes()==original


def test_frozen_counts_and_labels_checked_even_with_matching_fingerprint(tmp_path,monkeypatch):
    reference=json.loads((ROOT/workflow.protocol()['reference_frozen']).read_text())
    monkeypatch.setattr(workflow,'sha256_file',lambda p:reference['manifest_sha256'])
    rows=[]
    for split,count in [('train',493),('validation',106),('test',106)]:
        for i in range(count):
            rows.append(dict(dataset_name='acrima',image_id=f'{split}-{i}',image_path='/never/read.png',patient_id='',label=i%2,split=split))
    path=tmp_path/'metadata.csv';frame=pd.DataFrame(rows);frame.to_csv(path,index=False)
    actual,_=workflow.validate_frozen_manifest(path)
    assert len(actual)==705
    frame.iloc[:-1].to_csv(path,index=False)
    with pytest.raises(ValueError,match='493 train'):workflow.validate_frozen_manifest(path)
    frame.loc[0,'label']=2;frame.to_csv(path,index=False)
    with pytest.raises(ValueError,match='labels'):workflow.validate_frozen_manifest(path)


def test_fresh_baseline_seeds_before_imagenet_model_construction(synthetic_case,monkeypatch):
    cfg,_=synthetic_case;cfg['model']['weights']='imagenet';events=[]
    monkeypatch.setattr(workflow,'validate_frozen_manifest',lambda p:None)
    monkeypatch.setattr(workflow,'set_random_seed',lambda seed:events.append(('seed',seed)))
    def build(name,weights):
        events.append(('build',weights));assert events[0]==('seed',42);return object()
    monkeypatch.setattr(workflow,'build_baseline',build)
    monkeypatch.setattr(workflow,'train_stage',lambda *a,**kw:{'synthetic_orchestration':'passed'})
    with pytest.raises(PermissionError):workflow.run_stage(cfg,'stage1',enabled=True)
    assert not events
    workflow.run_stage(cfg,'stage1',enabled=True,allow_imagenet_download=True)
    assert events==[('seed',42),('build','imagenet')]
