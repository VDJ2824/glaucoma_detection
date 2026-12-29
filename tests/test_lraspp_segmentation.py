"""LR-ASPP synthetic checks; no retinal fit, test inference or pretrained downloads."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_unet_segmentation import handoff
from test_segformer_segmentation import prepared as segformer_prepared
from test_kaggle_session_chain import FakeDrive
from glaucoma.segmentation import lraspp_data as data
from glaucoma.segmentation import lraspp_workflow as workflow
from glaucoma.segmentation import lraspp_handoff as handoffs
from glaucoma.segmentation.segformer_data import write_json
from glaucoma.segmentation.segformer_workflow import paths as source_paths,publish as publish_source
from glaucoma.segmentation.rimone import DERIVED,SESSION
from glaucoma.utils.drive_handoff import sha256_file


@pytest.fixture
def source(segformer_prepared):
    run,images,masks,config,frame=segformer_prepared
    # Synthetic source metadata models the user's already-frozen real cutoff.
    config=copy.deepcopy(config);config['small_cup']['cutoff']=data.SMALL_CUP_CUTOFF
    write_json(source_paths(run)['config'],config)
    return run,images,masks,config,frame


@pytest.fixture
def prepared(source):
    run,images,masks,_,_=source
    config,frame=data.prepare(run,images,masks,accept_exclusions=True,source_revision='synthetic')
    return run,images,masks,config,frame


def test_exact_assignment_bytes_ids_cutoff_recipe_and_no_resplit(source,monkeypatch):
    import glaucoma.segmentation.unet_data as shared
    run,images,masks,source_config,frame=source;src=source_paths(run)
    monkeypatch.setattr(shared,'split_training',lambda *a,**k:pytest.fail('LR-ASPP must not split'))
    config,actual=data.prepare(run,images,masks,accept_exclusions=True)
    p=data.paths(run)
    assert p['splits'].read_bytes()==src['splits'].read_bytes()
    assert config['small_cup']==source_config['small_cup'] and config['small_cup']['cutoff']==0.08727388641313731
    assert config['counts']=={'train':260,'validation':47,'test':173}
    assert config['settings']=={k:source_config['settings'][k] for k in data.RECIPE_KEYS}
    before={k:p[k].read_bytes() for k in ('config','splits','excluded')}
    data.prepare(run,images,masks,accept_exclusions=True)
    assert all(p[k].read_bytes()==v for k,v in before.items())


def test_local_csv_requires_saved_hash_and_checks_ids(source,tmp_path):
    run,images,masks,source_config,frame=source
    csv=tmp_path/'existing.csv';csv.write_bytes(source_paths(run)['splits'].read_bytes())
    config,_=data.prepare(run,images,masks,experiment='lraspp_mobilenetv3_local',assignments_csv=csv,
        source_config=tmp_path/'missing-config.json',expected_hash=source_config['assignments_sha256'],accept_exclusions=True)
    assert config['source_config_sha256'] is None and 'config unavailable' in config['recipe_provenance']
    with pytest.raises(FileNotFoundError,match='pin its saved assignments'):
        data.prepare(run,images,masks,experiment='lraspp_mobilenetv3_missing',assignments_csv=csv,
                     source_config=tmp_path/'missing-config.json',accept_exclusions=True)
    changed=frame.copy();index=changed.index[changed.split.eq('test')][0];changed.loc[index,'split']='train'
    changed.to_csv(csv,index=False)
    with pytest.raises(ValueError,match='CSV hash differs'):
        data.prepare(run,images,masks,experiment='lraspp_mobilenetv3_bad',assignments_csv=csv,accept_exclusions=True)
    with pytest.raises(ValueError,match='assignment/reference mismatch|Expected 260'):
        data.prepare(run,images,masks,experiment='lraspp_mobilenetv3_semantic',assignments_csv=csv,
            source_config=tmp_path/'missing-config.json',expected_hash=sha256_file(csv),accept_exclusions=True)


def test_source_hash_cutoff_and_output_tampering_rejected(source,prepared):
    run,images,masks,config,frame=prepared;p=data.paths(run)
    text=p['splits'].read_bytes();p['splits'].write_bytes(text+b'\n')
    with pytest.raises(ValueError,match='splits changed'):data.verify(run)
    p['splits'].write_bytes(text)
    source_file=source_paths(run)['config'];src=json.loads(source_file.read_text());src['small_cup']['cutoff']=0.1;write_json(source_file,src)
    with pytest.raises(ValueError,match='cutoff differs'):
        data.prepare(run,images,masks,experiment='lraspp_mobilenetv3_cutoff',accept_exclusions=True)


def test_pretrained_identifier_and_backbone_verification_offline(monkeypatch):
    torch=pytest.importorskip('torch');tv=pytest.importorskip('torchvision')
    from glaucoma.segmentation import lraspp_model as model
    original=tv.models.segmentation.lraspp_mobilenet_v3_large;captured={}
    def fake(**kwargs):
        assert kwargs['weights'] is None and kwargs['num_classes']==3
        assert kwargs['weights_backbone']==tv.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
        network=original(weights=None,weights_backbone=None,num_classes=3);captured['network']=network
        return network
    def state(self,**kwargs):
        assert kwargs['check_hash'] is True
        return {'features.'+k:v.clone() for k,v in captured['network'].backbone.state_dict().items()}
    monkeypatch.setattr(tv.models.segmentation,'lraspp_mobilenet_v3_large',fake)
    monkeypatch.setattr(tv.models.MobileNet_V3_Large_Weights,'get_state_dict',state)
    network,record=model.build_pretrained()
    assert record['backbone_verified'] and record['weights_identifier']==model.WEIGHTS_ID
    assert record['torchvision_version']==tv.__version__ and record['torch_version']==str(torch.__version__)
    json.dumps(record)
    def failed(**kwargs):raise OSError('offline')
    monkeypatch.setattr(tv.models.segmentation,'lraspp_mobilenet_v3_large',failed)
    with pytest.raises(RuntimeError,match='no random fallback'):model.build_pretrained()


@pytest.mark.parametrize('size',[64,512])
def test_synthetic_forward_backward_checkpoint_reload(tmp_path,size):
    torch=pytest.importorskip('torch');pytest.importorskip('torchvision')
    from glaucoma.segmentation.lraspp_model import architecture
    from glaucoma.segmentation.segformer_model import segmentation_loss
    torch.set_num_threads(1);model=architecture();x=torch.rand(2,3,size,size);target=torch.randint(0,3,(2,size,size))
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0001)
    logits=model(pixel_values=x).logits;assert logits.shape==(2,3,size,size)
    loss=segmentation_loss(logits,target);loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step();model.eval()
    with torch.no_grad():expected=model(pixel_values=x).logits
    checkpoint=tmp_path/'weights.pt';torch.save(model.state_dict(),checkpoint)
    reloaded=architecture();reloaded.load_state_dict(torch.load(checkpoint,weights_only=True));reloaded.eval()
    with torch.no_grad():torch.testing.assert_close(reloaded(pixel_values=x).logits,expected)


@pytest.fixture
def fake_pretrained(monkeypatch):
    torch=pytest.importorskip('torch');tv=pytest.importorskip('torchvision')
    from glaucoma.segmentation import lraspp_model
    torch.set_num_threads(1)
    def build(*args):
        return lraspp_model.architecture(),dict(backbone_verified=True,weights_identifier=lraspp_model.WEIGHTS_ID,
            torch_version=str(torch.__version__),torchvision_version=tv.__version__,synthetic_only=True)
    monkeypatch.setattr(lraspp_model,'build_pretrained',build)


def test_smoke_has_one_update_reload_and_only_train_access(prepared,fake_pretrained,monkeypatch):
    from glaucoma.segmentation import segformer_workflow as shared
    from glaucoma.segmentation import segformer_model
    run,images,masks,config,frame=prepared
    monkeypatch.setattr(shared,'show_overlay',lambda *a,**k:None)
    original=shared.load_sample;seen=[]
    def read(row,*args):
        assert row['split']=='train';seen.append(row['image_id']);return original(row,*args)
    monkeypatch.setattr(shared,'load_sample',read)
    state=workflow.fit(run,images,masks,smoke=True)
    assert state['smoke'] and state['optimizer_updates']==1 and state['checkpoint_reload_verified']
    assert len(set(seen))==4 and not data.paths(run)['checkpoint'].exists()
    with pytest.raises(FileExistsError):workflow.fit(run,images,masks,smoke=True)


@pytest.fixture
def trained(prepared,fake_pretrained,monkeypatch):
    run,images,masks,config,frame=prepared
    actual_verify=workflow.verify
    subset=pd.concat([frame.loc[frame.split.eq(s)].head(2) for s in ('train','validation')])
    def verify(*args,**kwargs):
        p,c,_=actual_verify(*args,**kwargs);return p,c,subset
    monkeypatch.setattr(workflow,'verify',verify)
    state=workflow.fit(run,images,masks)
    summary=workflow.evaluate(run,images,masks)
    return run,images,masks,config,frame,state,summary


def test_validation_metrics_and_explicit_test_review_gate(trained):
    run,images,masks,config,frame,state,summary=trained
    assert summary['raw']['all']['count']==2 and 'small_cup' in summary['raw']
    assert all(k in summary['raw']['all'] for k in ('cup_precision','cup_recall','cup_area_ratio','vcdr_mae_denominator','unusable_vcdr'))
    with pytest.raises(ValueError,match='Review validation'):
        workflow.evaluate(run,images,masks,split='test')
    assert not (data.paths(run)['metrics']/'test_started.json').exists()


def test_metadata_restore_publish_and_failed_upload_order(prepared,tmp_path):
    run,images,masks,config,frame=prepared;drive=FakeDrive(tmp_path/'drive');remote=f'gdrive:artifacts/runs/{run.name}'
    publish_source(run,drive);drive.copy(run,remote,[SESSION,*DERIVED])
    fresh=tmp_path/'fresh'/run.name;handoffs.restore_source(fresh,drive,'gdrive:artifacts/runs')
    assert source_paths(fresh)['splits'].read_bytes()==source_paths(run)['splits'].read_bytes()
    assert not (fresh/'checkpoints').exists()
    private=data.paths(run)['exports']/'reference_segformer';private.mkdir(parents=True);(private/'model.onnx').write_bytes(b'private cached reference')
    payload=handoffs.publish(run,drive)
    assert payload['stage_status']=='prepared' and not any('reference_segformer' in f for f in payload['artifacts'])
    handoffs.restore(fresh,drive)
    assert data.paths(fresh)['splits'].read_bytes()==data.paths(run)['splits'].read_bytes()
    # A new failed upload never publishes a verified handoff.
    failing=FakeDrive(tmp_path/'failed');failing.fail.add('upload LR-ASPP artifacts')
    with pytest.raises(Exception,match='synthetic network failure'):handoffs.publish(run,failing)
    assert not failing.path(remote+'/sessions/12/lraspp_mobilenetv3_v1/session.json').exists()


def test_onnx_parity_and_lraspp_only_timing_when_reference_unavailable(trained):
    pytest.importorskip('onnx');pytest.importorskip('onnxruntime')
    from glaucoma.segmentation.lraspp_export import check_export
    run,images,masks,config,frame,state,summary=trained
    report=check_export(run,images,masks,threads=1,warmup=1,repeats=1,examples=1)
    assert report['feasibility']['status']=='passed',report
    assert report['feasibility']['file_bytes']>0 and report['feasibility']['onnx_cpu_ms']>0
    assert report['comparison']['status']=='unavailable'
    # Failed optional export is independent of native training success.
    import torch
    original=data.paths(run)['state'].read_bytes()
    from unittest.mock import patch
    with patch.object(torch.onnx,'export',side_effect=RuntimeError('synthetic export failure')):
        failed=check_export(run,images,masks,export_tag='onnx_failure',threads=1,warmup=0,repeats=1,examples=1)
    assert failed['feasibility']['status']=='failed' and data.paths(run)['state'].read_bytes()==original


def test_notebook_default_idle_syntax_and_stages(monkeypatch):
    repo=Path(__file__).resolve().parents[1];n=json.loads((repo/'notebooks/12_lraspp_mobilenetv3_segmentation.ipynb').read_text())
    import subprocess
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:pytest.fail('Default notebook launched external work'))
    namespace={}
    for cell in n['cells']:
        if cell['cell_type']=='code':
            assert cell['outputs']==[] and cell['execution_count'] is None
            ast.parse(''.join(cell['source']));exec(''.join(cell['source']),namespace)
    assert namespace['RUN_STAGE']=='setup' and not namespace['_ACTIVE']
    first=''.join(n['cells'][1]['source'])
    with pytest.raises(ValueError,match='Unknown RUN_STAGE'):exec(first.replace("RUN_STAGE = 'setup'","RUN_STAGE = 'bad'"),{})
    with pytest.raises(ValueError,match='Review validation'):exec(first.replace("RUN_STAGE = 'setup'","RUN_STAGE = 'test'").replace('RUN_LOCAL_SETUP = False','RUN_LOCAL_SETUP = True'),{})


def test_verified_reference_restore_and_same_process_benchmark(trained,tmp_path,monkeypatch):
    from glaucoma.segmentation import lraspp_export as export
    run,images,masks,config,frame,state,summary=trained
    first=export.check_export(run,images,masks,threads=1,warmup=1,repeats=1,examples=1)
    assert first['feasibility']['status']=='passed'
    # Synthetic published source uses a known ONNX graph; no real SegFormer weights/results are asserted.
    source=source_paths(run);source['exports'].mkdir(parents=True,exist_ok=True)
    source['exports'].joinpath('model.onnx').write_bytes((data.paths(run)['exports']/'onnx_v1/model.onnx').read_bytes())
    checkpoint_digest='f'*64
    write_json(source['state'],dict(status='complete',smoke=False,config_sha256=sha256_file(source['config']),
        assignments_sha256=config['assignments_sha256'],best_sha256=checkpoint_digest))
    write_json(source['metrics']/'validation.json',dict(assignments_sha256=config['assignments_sha256'],best_sha256=checkpoint_digest))
    write_json(source['exports']/'feasibility.json',dict(status='passed',input_size=config['settings']['input_size'],best_sha256=checkpoint_digest))
    files=[source['config'],source['state'],source['metrics']/'validation.json',source['exports']/'model.onnx',source['exports']/'feasibility.json']
    index={f.relative_to(run).as_posix():sha256_file(f) for f in files}
    index[source['checkpoint'].relative_to(run).as_posix()]=checkpoint_digest
    session=dict(notebook='11',experiment='segformer_b0_v1',run_name=run.name,transfer='verified',stage_status='validated',
        source_session09_sha256=sha256_file(run/SESSION),artifacts=index)
    write_json(source['session'],session)
    drive=FakeDrive(tmp_path/'drive');remote=f'gdrive:artifacts/runs/{run.name}'
    drive.copy(run,remote,[*index,source['session'].relative_to(run).as_posix()])
    receipt=export.restore_reference_export(run,drive)
    assert receipt['status']=='verified'
    calls=[];original=export._time_onnx
    def timing(session,array,warmup,repeats):
        calls.append((tuple(array.shape),warmup,repeats));return original(session,array,warmup,repeats)
    monkeypatch.setattr(export,'_time_onnx',timing)
    measured=export.check_export(run,images,masks,threads=1,warmup=1,repeats=1,examples=1)['comparison']
    assert measured['status']=='measured' and measured['threads']==measured['inter_op_threads']==1
    assert len(calls)==2 and calls[0]==calls[1]
    assert measured['lraspp']['cpu_ms']>0 and measured['segformer']['cpu_ms']>0
    # A changed cached graph cannot inherit the verified result.
    cached=data.paths(run)['exports']/'reference_segformer/model.onnx';cached.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Cached source ONNX'):
        export.check_export(run,images,masks,threads=1,warmup=1,repeats=1,examples=1)


@pytest.mark.parametrize('stage',['setup','smoke','train','validate','test','export','save'])
def test_notebook_one_selected_action(stage,monkeypatch):
    from glaucoma.segmentation import lraspp_export as exports
    import glaucoma.segmentation.segformer_data as metrics
    n=json.loads((Path(__file__).resolve().parents[1]/'notebooks/12_lraspp_mobilenetv3_segmentation.ipynb').read_text())
    calls=[]
    def fit(*args,**kwargs):calls.append('smoke' if kwargs.get('smoke') else 'train');return {}
    def evaluate(*args,**kwargs):calls.append('validate' if kwargs['split']=='validation' else 'test');return {'official_test_coverage':{}}
    def publish(*args,**kwargs):calls.append('save');return {'stage_status':'prepared'}
    def export(*args,**kwargs):calls.append('export');return {}
    monkeypatch.setattr(exports,'check_export',export)
    monkeypatch.setattr(metrics,'metric_table',lambda *a,**k:[])
    ns=dict(_ACTIVE=True,RUN_STAGE=stage,RUN_DIR=Path('/tmp/synthetic'),image_root='images',mask_root='masks',
        EXPERIMENT_NAME=data.EXPERIMENT,SHOW_PRIVATE_OVERLAYS=False,VALIDATION_REVIEWED=True,
        fit=fit,evaluate=evaluate,publish=publish,display=lambda *a:None,ensure_rclone=lambda *a,**k:None,
        RCLONE_BINARY='rclone',_IS_KAGGLE=False,KAGGLE_INSTALL_RCLONE=False,transport=None,KAGGLE_DRIVE_ROOT='gdrive:artifacts/runs',
        RESTORE_REFERENCE_EXPORT=False,EXPORT_TAG='onnx_v1',CPU_THREADS=1,WARMUP=2,TIMING_REPEATS=5)
    for cell in n['cells']:
        if cell['cell_type']=='code' and ''.join(cell['source']).startswith('if _ACTIVE and RUN_STAGE =='):
            exec(''.join(cell['source']),ns)
    assert calls==([] if stage=='setup' else [stage])
