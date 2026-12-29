"""Validation-only ONNX parity and same-process, same-thread CPU comparison."""
import json
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile
import time

import numpy as np

from .lraspp_data import EXPERIMENT,paths as output_paths,RECIPE_KEYS,_source_contract
from .lraspp_workflow import load_selected
from .segformer_data import normalize_rgb,measure,write_json
from .segformer_workflow import paths as source_paths
from .unet_data import load_sample,inverse_classes
from glaucoma.utils.drive_handoff import remote_run_path,sha256_file


def _reference_receipt(run,config,bundle,session):
    """Validate a published Notebook 11 ONNX against its selected checkpoint/validation."""
    p=source_paths(run,config['source_experiment'])
    relative={name:path.relative_to(p['run']).as_posix() for name,path in {
        'config':p['config'],'training':p['state'],'validation':p['metrics']/'validation.json',
        'report':p['exports']/'feasibility.json','onnx':p['exports']/'model.onnx'}.items()}
    if (session.get('notebook')!='11' or session.get('experiment')!=config['source_experiment']
        or session.get('run_name')!=p['run'].name or session.get('transfer')!='verified'
        or session.get('stage_status') not in {'validated','test_evaluated'}
        or session.get('source_session09_sha256')!=config['source_fingerprints']['session09']
        or not set(relative.values())<=set(session.get('artifacts',{}))):
        raise ValueError('Source export is not declared by a matching verified Notebook 11 session')
    for item in relative.values():
        if not (bundle/item).is_file() or sha256_file(bundle/item)!=session['artifacts'][item]:
            raise ValueError('Source ONNX/metadata recorded hash differs: '+item)
    if (config['source_config_sha256'] is not None
        and config['source_config_sha256']!=sha256_file(bundle/relative['config'])):
        raise ValueError('Source export configuration differs from the frozen source config')
    source,recipe,_,_= _source_contract(run,bundle/relative['config'],config['assignments_sha256'])
    if any(config['settings'][k]!=recipe[k] for k in RECIPE_KEYS):raise ValueError('Source comparison recipe differs')
    training=json.loads((bundle/relative['training']).read_text());validation=json.loads((bundle/relative['validation']).read_text())
    report=json.loads((bundle/relative['report']).read_text())
    if (training.get('status')!='complete' or training.get('smoke') or report.get('status')!='passed'
        or report.get('input_size')!=config['settings']['input_size']
        or training['config_sha256']!=sha256_file(bundle/relative['config'])
        or training['assignments_sha256']!=config['assignments_sha256']
        or validation['assignments_sha256']!=config['assignments_sha256']
        or validation['best_sha256']!=training['best_sha256'] or report['best_sha256']!=training['best_sha256']):
        raise ValueError('Source export/selected checkpoint/validation provenance mismatch')
    checkpoint_relative=p['checkpoint'].relative_to(p['run']).as_posix()
    if session['artifacts'].get(checkpoint_relative)!=training['best_sha256']:
        raise ValueError('Source native checkpoint is not declared by the verified session')
    return dict(status='verified',onnx_sha256=sha256_file(bundle/relative['onnx']),
                source_config_sha256=sha256_file(bundle/relative['config']),
                assignments_sha256=config['assignments_sha256'],best_sha256=training['best_sha256']),bundle/relative['onnx']


def restore_reference_export(run,transport,*,experiment=EXPERIMENT,drive_root='gdrive:artifacts/runs'):
    """Optional read-only reference download, cached ONLY under LR-ASPP outputs."""
    from .lraspp_data import verify
    p,config,_=verify(run,experiment);source=source_paths(run,config['source_experiment'])
    remote=remote_run_path(drive_root,p['run'].name);session_relative=source['session'].relative_to(p['run']).as_posix()
    with tempfile.TemporaryDirectory(prefix='lraspp-reference-') as temporary:
        bundle=Path(temporary);transport.copy(remote,bundle,[session_relative],'read SegFormer export session')
        if not (bundle/session_relative).is_file():return dict(status='unavailable',reason='Publish Notebook 11 selected export first')
        transport.check(remote,bundle,[session_relative],'verify SegFormer export session');session=json.loads((bundle/session_relative).read_text())
        files=[source['config'],source['state'],source['metrics']/'validation.json',source['exports']/'feasibility.json',source['exports']/'model.onnx']
        names=[f.relative_to(p['run']).as_posix() for f in files]
        if not set(names)<=set(session.get('artifacts',{})):
            return dict(status='unavailable',reason='Notebook 11 session has no published verified selected ONNX export',required=names)
        transport.copy(remote,bundle,names,'read reference ONNX and metadata');transport.check(remote,bundle,names,'verify reference ONNX and metadata')
        receipt,model=_reference_receipt(run,config,bundle,session)
        cache=p['exports']/'reference_segformer';cache.mkdir(parents=True,exist_ok=True)
        destination=cache/'model.onnx'
        if destination.exists() and sha256_file(destination)!=receipt['onnx_sha256']:raise ValueError('Existing cached reference differs; preserve it')
        shutil.copyfile(model,destination);write_json(cache/'receipt.json',receipt)
    return receipt


def _reference(run,p,config):
    cache=p['exports']/'reference_segformer'
    if (cache/'receipt.json').is_file():
        receipt=json.loads((cache/'receipt.json').read_text());model=cache/'model.onnx'
        if (receipt.get('status')!='verified' or receipt['assignments_sha256']!=config['assignments_sha256']
            or (config['source_config_sha256'] is not None and receipt['source_config_sha256']!=config['source_config_sha256'])
            or not model.is_file() or sha256_file(model)!=receipt['onnx_sha256']):raise ValueError('Cached source ONNX provenance differs')
        return receipt,model
    source=source_paths(run,config['source_experiment'])
    if not source['session'].is_file():return dict(status='unavailable',reason='Need published source sessions/11/<experiment>/session.json plus verified ONNX/metadata, or enable RESTORE_REFERENCE_EXPORT'),None
    try:return _reference_receipt(run,config,p['run'],json.loads(source['session'].read_text()))
    except (ValueError,FileNotFoundError,KeyError) as exc:return dict(status='unavailable',reason=str(exc)),None


def _ort_session(path,threads):
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=threads;options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])


def _time_onnx(session,array,warmup,repeats):
    for _ in range(warmup):session.run(None,{'pixel_values':array})
    started=time.perf_counter()
    for _ in range(repeats):session.run(None,{'pixel_values':array})
    return (time.perf_counter()-started)*1000/repeats


def check_export(run,image_root,mask_root,*,experiment=EXPERIMENT,export_tag='onnx_v1',threads=1,warmup=2,repeats=5,examples=3):
    import torch
    from .segformer_model import GridLogits
    model,p,config,frame,state=load_selected(run,experiment,device='cpu')
    if not (p['metrics']/'validation.json').is_file():raise ValueError('Validate selected LR-ASPP checkpoint before export')
    validation=json.loads((p['metrics']/'validation.json').read_text())
    if (validation['best_sha256']!=state['best_sha256']
        or validation['assignments_sha256']!=config['assignments_sha256']):raise ValueError('Validation/selected checkpoint mismatch')
    if not re.fullmatch(r'onnx_[A-Za-z0-9_-]+',export_tag):raise ValueError('Use a simple onnx_* tag; new tag for export retry')
    if any(type(n)!=int or n<1 for n in (threads,repeats,examples)) or type(warmup)!=int or warmup<0:raise ValueError('Invalid benchmark settings')
    folder=p['exports']/export_tag;report_file=folder/'feasibility.json';onnx_file=folder/'model.onnx'
    selected=frame.loc[frame.split.eq('validation')].sort_values('image_id').head(examples)
    first=selected.iloc[0].to_dict();x,_,_,_=load_sample(first,image_root,mask_root,config['settings']['input_size'])
    array=normalize_rgb(x)[None];tensor=torch.from_numpy(array);wrapper=GridLogits(model,config['settings']['input_size']).eval()
    previous_threads=torch.get_num_threads();torch.set_num_threads(threads)
    try:
        if report_file.is_file():
            report=json.loads(report_file.read_text())
            if (report.get('status')!='passed' or report['best_sha256']!=state['best_sha256']
                or report['onnx_sha256']!=sha256_file(onnx_file)):raise ValueError('Existing export differs/failed; choose a NEW EXPORT_TAG, keep training artifacts')
        else:
            if folder.exists():raise FileExistsError('Incomplete export preserved; choose a NEW EXPORT_TAG')
            folder.mkdir(parents=True)
            report=dict(status='failed',best_sha256=state['best_sha256'],assignments_sha256=config['assignments_sha256'],
                        input_size=config['settings']['input_size'],batch_size=1,browser_tested=False,
                        torch_version=str(torch.__version__),torchvision_version=version('torchvision'),
                        torch_inter_op_threads=torch.get_num_interop_threads())
            try:
                with torch.no_grad():torch.onnx.export(wrapper,(tensor,),str(onnx_file),input_names=['pixel_values'],output_names=['logits'],
                    opset_version=17,dynamo=False,external_data=False)
                session=_ort_session(onnx_file,threads);records=[]
                report['onnxruntime_version']=version('onnxruntime')
                for row in selected.to_dict('records'):
                    x,_,transform,reference=load_sample(row,image_root,mask_root,config['settings']['input_size'])
                    value=normalize_rgb(x)[None]
                    with torch.no_grad():expected=wrapper(torch.from_numpy(value)).numpy()
                    actual=session.run(['logits'],{'pixel_values':value})[0]
                    one=measure(reference,inverse_classes(expected.argmax(1)[0],transform),config['small_cup']['cutoff'])
                    two=measure(reference,inverse_classes(actual.argmax(1)[0],transform),config['small_cup']['cutoff'])
                    a=one['predicted_vcdr'];b=two['predicted_vcdr']
                    records.append(dict(image_id=row['image_id'],logits_close=bool(np.allclose(expected,actual,rtol=1e-3,atol=1e-4)),
                        max_logit_absolute_error=float(np.max(np.abs(expected-actual))),pytorch=one,onnx=two,
                        disc_dice_difference=abs(one['disc_dice']-two['disc_dice']),cup_dice_difference=abs(one['cup_dice']-two['cup_dice']),
                        vcdr_usability_agrees=(a is None)==(b is None),vcdr_difference=abs(a-b) if a is not None and b is not None else None))
                passes=all(r['logits_close'] and r['disc_dice_difference']<=1e-3 and r['cup_dice_difference']<=1e-3
                    and r['vcdr_usability_agrees'] and (r['vcdr_difference'] is None or r['vcdr_difference']<=1e-3) for r in records)
                for _ in range(warmup):
                    with torch.no_grad():wrapper(tensor)
                started=time.perf_counter()
                for _ in range(repeats):
                    with torch.no_grad():wrapper(tensor)
                pytorch_ms=(time.perf_counter()-started)*1000/repeats
                report.update(status='passed' if passes else 'parity_failed',examples=records,file_bytes=onnx_file.stat().st_size,
                    onnx_sha256=sha256_file(onnx_file),pytorch_cpu_ms=pytorch_ms,
                    onnx_cpu_ms=_time_onnx(session,array,warmup,repeats),threads=threads,warmup=warmup,repeats=repeats,
                    tolerances=dict(logit_rtol=1e-3,logit_atol=1e-4,dice_absolute=1e-3,vcdr_absolute=1e-3))
            except Exception as exc:report.update(error_type=type(exc).__name__,error='ONNX export/parity failed; native selected checkpoint is unchanged')
            write_json(report_file,report)
        if report['status']!='passed':return dict(feasibility=report,comparison=dict(status='not_run'))
        receipt,reference=_reference(run,p,config)
        if reference is None:return dict(feasibility=report,comparison=receipt)
        comparison_file=folder/'cpu_comparison.json'
        if comparison_file.exists():return dict(feasibility=report,comparison=json.loads(comparison_file.read_text()))
        # Re-measure BOTH on this machine, same threads, same tensor, warmup and timing scope.
        import onnxruntime as ort
        comparison=dict(status='measured',backend='ONNX Runtime CPUExecutionProvider',
            input_size=config['settings']['input_size'],batch_size=1,threads=threads,inter_op_threads=1,
            input_image_id=first['image_id'],input_tensor_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
            warmup=warmup,repeats=repeats,timing_scope='session.run only; excludes preprocessing, loading and transfer',
            machine=dict(system=platform.system(),release=platform.release(),architecture=platform.machine(),processor=platform.processor(),cpu_count=os.cpu_count()),
            torch_version=str(torch.__version__),onnxruntime_version=str(ort.__version__),
            lraspp=dict(file_bytes=onnx_file.stat().st_size,sha256=sha256_file(onnx_file),cpu_ms=_time_onnx(_ort_session(onnx_file,threads),array,warmup,repeats)),
            segformer=dict(file_bytes=reference.stat().st_size,sha256=sha256_file(reference),cpu_ms=_time_onnx(_ort_session(reference,threads),array,warmup,repeats)),
            browser_tested=False)
        write_json(comparison_file,comparison)
        return dict(feasibility=report,comparison=comparison)
    finally:torch.set_num_threads(previous_threads)
