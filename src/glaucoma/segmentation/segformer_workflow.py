"""Independent SegFormer experiment: frozen-source setup, fitting, scoring and handoff."""
import copy
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from .segformer_data import (CLASSES,MEAN,STD,write_json,frozen_source,small_cup_cutoff,
                             normalize_rgb,measure,aggregate,cleanup_classes)
from .unet_data import load_sample,inverse_classes
from .unet_workflow import paths as unet_paths
from glaucoma.utils.drive_handoff import remote_run_path,sha256_file,_restore

DEFAULT_SETTINGS=dict(input_size=[512,512],batch_size=2,epochs=50,learning_rate=0.0001,
    weight_decay=0.01,patience=8,seed=42,loss='ce_dice',dice_weight=1.0,class_weights=None,
    augmentation=dict(flip_probability=0.5,rotation_degrees=10),encoder_revision='main',
    small_cup_quantile=0.25,final_prediction='raw')


def paths(run,experiment='segformer_b0_v1'):
    run=Path(run).resolve();remote_run_path('gdrive:artifacts/runs',experiment)
    return dict(run=run,experiment=experiment,config=run/f'environment/{experiment}/config.json',
        splits=run/f'manifests/{experiment}/assignments.csv',excluded=run/f'manifests/{experiment}/excluded.csv',
        checkpoint=run/f'checkpoints/segmentation/{experiment}/best.pt',
        state=run/f'metrics/{experiment}/training.json',history=run/f'histories/{experiment}/history.json',
        epochs=run/f'histories/{experiment}/epochs.csv',metrics=run/f'metrics/{experiment}',
        exports=run/f'exports/{experiment}',session=run/f'sessions/11/{experiment}/session.json')


def _validate_settings(settings):
    if set(settings)!=set(DEFAULT_SETTINGS):raise ValueError('Use the documented SegFormer settings keys')
    if len(settings['input_size'])!=2 or any(type(n)!=int or n<32 or n%32 for n in settings['input_size']):
        raise ValueError('Input dimensions must be positive multiples of 32')
    for key in ('batch_size','epochs','patience'):
        if type(settings[key])!=int or settings[key]<1:raise ValueError(f'Positive integer {key} required')
    for key in ('learning_rate','weight_decay','dice_weight'):
        if not np.isfinite(settings[key]) or settings[key]<0:raise ValueError(f'Invalid {key}')
    if settings['learning_rate']==0 or settings['batch_size']<2:raise ValueError('Positive LR and batch_size >= 2 required for decoder BatchNorm')
    if settings['loss'] not in {'ce','ce_dice'} or settings['final_prediction']!='raw':
        raise ValueError('Use ce/ce_dice; final predictions are predefined raw argmax')
    if settings['class_weights'] is not None:
        weights=np.array(settings['class_weights'])
        if weights.shape!=(3,) or not np.isfinite(weights).all() or (weights<=0).any():raise ValueError('Invalid class weights')
    if (not 0<=settings['augmentation']['flip_probability']<=1
        or not 0<=settings['augmentation']['rotation_degrees']<=180):raise ValueError('Invalid augmentation')


def prepare(run,image_root,mask_root,*,experiment='segformer_b0_v1',source_experiment='unet_v1',
            settings=None,accept_exclusions=False,source_revision=None):
    """Copy exact saved assignments; never invoke split_training or prepare_experiment."""
    settings=copy.deepcopy(DEFAULT_SETTINGS if settings is None else settings);_validate_settings(settings)
    p=paths(run,experiment);source=unet_paths(run,source_experiment)
    if experiment==source_experiment or not experiment.startswith('segformer_b0_'):
        raise ValueError('Use a separate segformer_b0_* experiment; never the U-Net output namespace')
    _,frame=frozen_source(run,image_root,mask_root,source_experiment,accept_exclusions=accept_exclusions)
    fingerprints={key:sha256_file(source[key]) for key in ('config','splits','excluded')}
    if p['config'].exists():
        config=json.loads(p['config'].read_text())
        if (config['settings']!=settings or config['source_fingerprints']!=fingerprints
            or config['source_experiment']!=source_experiment):raise ValueError('Existing SegFormer configuration differs; use a new experiment')
        verify(run,experiment);return config,frame
    if p['checkpoint'].parent.exists() or p['splits'].exists():raise FileExistsError('Unrecorded SegFormer artifacts; use a new experiment')
    cutoff=small_cup_cutoff(frame,image_root,mask_root,settings['input_size'],settings['small_cup_quantile'])
    config=dict(schema=1,experiment=experiment,run_name=p['run'].name,settings=settings,classes=CLASSES,
        source_experiment=source_experiment,source_fingerprints=fingerprints,
        source_session09_sha256=sha256_file(p['run']/'sessions/09/session.json'),
        source_session10_sha256=sha256_file(p['run']/'sessions/10/session.json'),
        source_revision=source_revision,normalization=dict(mean=MEAN,std=STD,input='shared letterbox RGB [0,1]; no second rescale'),
        small_cup=cutoff,counts=frame.split.value_counts().to_dict(),
        selection='maximize mean validation original-coordinate raw disc/cup Dice; first maximum',
        cleanup='validation-only comparison: largest disc then largest cup inside disc; final test remains raw',
        official_test_coverage=dict(included=173,official=174,excluded=1))
    for key in ('splits','excluded'):
        p[key].parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source[key],p[key])
    write_json(p['config'],config)
    return config,frame


def verify(run,experiment='segformer_b0_v1'):
    from .unet_workflow import _verify_records
    p=paths(run,experiment);config=json.loads(p['config'].read_text())
    source=unet_paths(run,config['source_experiment']);_verify_records(source)
    if config['experiment']!=experiment or config['run_name']!=p['run'].name or config['classes']!=CLASSES:
        raise ValueError('SegFormer identity/class contract mismatch')
    for key,digest in config['source_fingerprints'].items():
        if sha256_file(source[key])!=digest or (key!='config' and sha256_file(p[key])!=digest):
            raise ValueError(f'Frozen SegFormer source/assignment provenance mismatch: {key}')
    for notebook in ('09','10'):
        if sha256_file(p['run']/f'sessions/{notebook}/session.json')!=config[f'source_session{notebook}_sha256']:
            raise ValueError(f'Source session {notebook} changed')
    return p,config,pd.read_csv(p['splits'],keep_default_na=False)


def evaluate_model(model,frame,image_root,mask_root,config,*,split='validation',cleanup=False,show=0):
    """Deterministic, image-aligned original-coordinate scoring; caller controls test gate."""
    import torch
    from .segformer_model import resize_logits
    if split not in {'train','validation','test'}:raise ValueError('Unknown evaluation split')
    model.eval();device=next(model.parameters()).device;records=[];cleaned=[]
    selected=frame.loc[frame.split.eq(split)].sort_values('image_id')
    if selected.empty:raise ValueError(f'No frozen {split} rows')
    for index,row in enumerate(selected.to_dict('records')):
        x,_,transform,reference=load_sample(row,image_root,mask_root,config['settings']['input_size'])
        tensor=torch.from_numpy(normalize_rgb(x))[None].to(device)
        with torch.no_grad():logits=resize_logits(model(pixel_values=tensor).logits,x.shape[:2])
        if not torch.isfinite(logits).all():raise ValueError('Nonfinite inference logits')
        prediction=inverse_classes(logits.argmax(1)[0].cpu().numpy(),transform)
        cutoff=config['small_cup']['cutoff']
        records.append(dict(image_id=row['image_id'],split=split,transform=transform,**measure(reference,prediction,cutoff)))
        if cleanup:cleaned.append(dict(image_id=row['image_id'],split=split,**measure(reference,cleanup_classes(prediction),cutoff)))
        if index<show:show_overlay(row,image_root,reference,prediction)
    return dict(split=split,coordinate_space='original image',raw=aggregate(records),
                cleaned=aggregate(cleaned) if cleanup else None),records,cleaned


def show_overlay(row,image_root,reference,prediction):
    import cv2
    import matplotlib.pyplot as plt
    image=cv2.cvtColor(cv2.imread(str(Path(image_root)/row['image_path'])),cv2.COLOR_BGR2RGB)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,classes,title in zip(axes,(reference,prediction),('Reference','Prediction')):
        ax.imshow(image)
        for mask,color in ((classes>0,'lime'),(classes==2,'cyan')):
            if mask.any() and not mask.all():ax.contour(mask,levels=[0.5],colors=[color],linewidths=1)
        ax.set_title(f'{row["image_id"]}: {title}');ax.axis('off')
    plt.tight_layout();plt.show()


def fit(run,image_root,mask_root,*,experiment='segformer_b0_v1',smoke=False,smoke_count=4):
    import torch
    from torch.utils.data import DataLoader
    from .segformer_model import build_pretrained,FundusDataset,seed_everything,segmentation_loss
    p,config,frame=verify(run,experiment);settings=config['settings'];seed_everything(settings['seed'])
    out=paths(run,experiment+'_smoke') if smoke else p
    if out['state'].exists() or out['checkpoint'].parent.exists():
        raise FileExistsError('Existing fit, including an incomplete attempt, preserved; use a new experiment')
    chosen=frame.loc[frame.split.eq('train')]
    if smoke:
        if not 2<=smoke_count<=8:raise ValueError('Smoke count must be 2–8 TRAIN images')
        chosen=chosen.sample(n=smoke_count,random_state=settings['seed'])
    # Drop no images: a final singleton uses decoder BN running statistics for that batch.
    dataset=FundusDataset(chosen,image_root,mask_root,settings,split='train',augment=not smoke)
    loader=DataLoader(dataset,batch_size=settings['batch_size'],shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(settings['seed']),drop_last=False)
    model,pretrained=build_pretrained(settings['encoder_revision'],settings['seed'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    state=dict(status='incomplete',smoke=smoke,config_sha256=sha256_file(p['config']),
               assignments_sha256=sha256_file(p['splits']),pretrained=pretrained,device=str(device),
               torch_version=str(torch.__version__),image_ids=chosen.image_id.tolist() if smoke else None)
    write_json(out['state'],state)
    out['checkpoint'].parent.mkdir(parents=True,exist_ok=False)
    rows=[];best=-1.0;wait=0;updates=0
    for epoch in range(1,2 if smoke else settings['epochs']+1):
        dataset.epoch=epoch;model.train();total=0.0;count=0
        for x,y in loader:
            model.train()
            if len(x)==1:
                for layer in model.modules():
                    if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
            x=x.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True)
            loss=segmentation_loss(model(pixel_values=x).logits,y,settings['loss'],settings['dice_weight'],settings['class_weights'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss; incomplete attempt retained')
            loss.backward()
            if any(not torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):
                raise ValueError('Nonfinite gradients; incomplete attempt retained')
            optimizer.step();updates+=1;total+=float(loss.detach())*len(x);count+=len(x)
            if smoke:break
        if smoke:
            summary,records,_=evaluate_model(model,chosen,image_root,mask_root,config,split='train',show=min(3,smoke_count))
        else:summary,records,_=evaluate_model(model,frame,image_root,mask_root,config,split='validation')
        score=(summary['raw']['all']['disc_dice']+summary['raw']['all']['cup_dice'])/2
        row=dict(epoch=epoch,loss=total/count,selection_mean_disc_cup_dice=score,
                 disc_dice=summary['raw']['all']['disc_dice'],cup_dice=summary['raw']['all']['cup_dice'],updates=updates)
        rows.append(row);print(row)
        if score>best:
            best=score;wait=0
            checkpoint=dict(model_state={name:value.detach().cpu() for name,value in model.state_dict().items()},
                            model_config=model.config.to_dict(),pretrained=pretrained,
                            config_sha256=state['config_sha256'],assignments_sha256=state['assignments_sha256'])
            torch.save(checkpoint,out['checkpoint'])
            state.update(best_epoch=epoch,best_score=best,best_sha256=sha256_file(out['checkpoint']))
        else:wait+=1
        write_json(out['history'],rows);out['epochs'].parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(out['epochs'],index=False)
        write_json(out['state'],dict(state,completed_epochs=epoch,optimizer_updates=updates))
        if not smoke and wait>=settings['patience']:break
    state.update(status='complete',completed_epochs=len(rows),optimizer_updates=updates)
    write_json(out['state'],state)
    if smoke:write_json(out['metrics']/'smoke.json',dict(finite_forward_backward=True,summary=summary,records=records))
    return state


def load_selected(run,experiment='segformer_b0_v1',device=None):
    import torch
    from transformers import SegformerConfig,SegformerForSemanticSegmentation
    p,config,frame=verify(run,experiment)
    state=json.loads(p['state'].read_text())
    if (state.get('status')!='complete' or state.get('smoke')
        or state['config_sha256']!=sha256_file(p['config']) or state['assignments_sha256']!=sha256_file(p['splits'])
        or state['best_sha256']!=sha256_file(p['checkpoint']) or not state['pretrained']['encoder_verified']):
        raise ValueError('Selected checkpoint/training provenance mismatch')
    saved=torch.load(p['checkpoint'],map_location='cpu',weights_only=True)
    if any(saved[k]!=state[k] for k in ('config_sha256','assignments_sha256','pretrained')):
        raise ValueError('Checkpoint metadata differs from selection record')
    model=SegformerForSemanticSegmentation(SegformerConfig.from_dict(saved['model_config']))
    model.load_state_dict(saved['model_state'],strict=True)
    if model.config.num_labels!=3:raise ValueError('Selected head is not three-class')
    model.to(device or ('cuda' if torch.cuda.is_available() else 'cpu')).eval()
    return model,p,config,frame,state


def evaluate(run,image_root,mask_root,*,experiment='segformer_b0_v1',split='validation',cleanup=False,show=0):
    if split not in {'validation','test'}:raise ValueError('Choose validation or explicit test')
    model,p,config,frame,state=load_selected(run,experiment)
    destination=p['metrics']/f'{split}.json'
    if destination.exists():raise FileExistsError(f'Evaluation already exists: {destination}; preserve it')
    if split=='test' and not (p['metrics']/'validation.json').is_file():
        raise ValueError('Run validation before explicit final test')
    if split=='test':
        validation=json.loads((p['metrics']/'validation.json').read_text())
        if (validation['best_sha256']!=state['best_sha256']
            or validation['assignments_sha256']!=state['assignments_sha256']):
            raise ValueError('Validation does not belong to the selected checkpoint/frozen assignments')
    if split=='test' and cleanup:raise ValueError('Final test rule is frozen raw argmax; no cleanup tuning')
    # Reservation before accessing test pixels; failed attempts remain recorded.
    if split=='test':
        reservation=p['metrics']/'test_started.json'
        if reservation.exists():raise FileExistsError('Final test already started; preserve prior attempt')
        write_json(reservation,dict(best_sha256=state['best_sha256'],prediction='raw argmax',config_sha256=sha256_file(p['config'])))
    summary,records,cleaned=evaluate_model(model,frame,image_root,mask_root,config,split=split,cleanup=cleanup,show=show)
    summary.update(best_sha256=state['best_sha256'],assignments_sha256=state['assignments_sha256'],small_cup=config['small_cup'])
    if split=='test':summary['official_test_coverage']=config['official_test_coverage']
    pd.DataFrame([{k:v for k,v in r.items() if k!='transform'} for r in records]).to_csv(p['metrics']/f'{split}_per_image.csv',index=False)
    write_json(p['metrics']/f'{split}_transforms.json',[dict(image_id=r['image_id'],**r['transform']) for r in records])
    if cleaned:pd.DataFrame(cleaned).to_csv(p['metrics']/f'{split}_cleaned_per_image.csv',index=False)
    write_json(destination,summary)
    return summary


def compare_unet(run,image_root,mask_root,*,experiment='segformer_b0_v1',cleanup=False):
    """Recompute both setups' validation metrics with identical definitions; never use test."""
    from .unet_workflow import load_best
    p,config,frame=verify(run,experiment);source=unet_paths(run,config['source_experiment'])
    missing=[str(source[k]) for k in ('state','config','splits') if not source[k].is_file()]
    if not (source['checkpoints']/'best.keras').is_file():missing.append(str(source['checkpoints']/'best.keras'))
    if missing:return dict(status='unavailable',required_artifacts=missing,
                           explanation='Need selected full U-Net checkpoint and training/config/split records; diagnostic fits cannot substitute')
    if not (p['metrics']/'validation.json').is_file():raise ValueError('Evaluate SegFormer validation first')
    import tensorflow as tf
    # Keep optional TF comparison off the GPU used by the PyTorch experiment.
    with tf.device('/CPU:0'):
        model,unet_config,unet_frame=load_best(run,config['source_experiment'])
    if sha256_file(source['splits'])!=config['source_fingerprints']['splits']:raise ValueError('U-Net comparison split differs')
    records=[];cleaned=[]
    for row in unet_frame.loc[unet_frame.split.eq('validation')].sort_values('image_id').to_dict('records'):
        x,_,transform,reference=load_sample(row,image_root,mask_root,unet_config['settings']['input_size'])
        with tf.device('/CPU:0'):
            classes=np.argmax(model(x[None],training=False).numpy()[0],axis=-1)
        prediction=inverse_classes(classes,transform)
        records.append(dict(image_id=row['image_id'],**measure(reference,prediction,config['small_cup']['cutoff'])))
        if cleanup:cleaned.append(dict(image_id=row['image_id'],**measure(reference,cleanup_classes(prediction),config['small_cup']['cutoff'])))
    baseline=dict(raw=aggregate(records),cleaned=aggregate(cleaned) if cleanup else None,
                  best_sha256=sha256_file(source['checkpoints']/'best.keras'))
    report=dict(status='measured',description='Comparison of complete setups, including pretrained vs random initialization',
        unet=baseline,segformer=json.loads((p['metrics']/'validation.json').read_text()),
        assignments_sha256=sha256_file(p['splits']))
    pd.DataFrame(records).to_csv(p['metrics']/'unet_validation_per_image.csv',index=False)
    write_json(p['metrics']/'comparison.json',report)
    return report


def _allowed(p):
    fixed=[p[k] for k in ('config','splits','excluded','checkpoint','state','history','epochs')]
    fixed += [p['metrics']/name for name in (
        'validation.json','validation_per_image.csv','validation_transforms.json','validation_cleaned_per_image.csv',
        'test.json','test_per_image.csv','test_transforms.json','test_started.json',
        'unet_validation_per_image.csv','comparison.json')]
    fixed += [p['exports']/name for name in ('model.onnx','feasibility.json')]
    return fixed


def publish(run,transport,*,experiment='segformer_b0_v1',drive_root='gdrive:artifacts/runs'):
    """Explicit fixed-allowlist copy/check; publish and read back session last; retries never fit."""
    p,config,_=verify(run,experiment);status='prepared'
    if p['state'].is_file():
        state=json.loads(p['state'].read_text());status='training_incomplete'
        if state['status']=='complete':
            if (state.get('smoke') or state['config_sha256']!=sha256_file(p['config'])
                or state['assignments_sha256']!=sha256_file(p['splits'])
                or state['best_sha256']!=sha256_file(p['checkpoint'])):raise ValueError('Invalid completed SegFormer selection')
            for key in ('history','epochs'):
                if not p[key].is_file():raise FileNotFoundError(p[key])
            status='trained'
    for stage in ('validation','test'):
        report=p['metrics']/f'{stage}.json'
        if report.is_file():
            data=json.loads(report.read_text())
            if status not in {'trained','validated'} or data['best_sha256']!=sha256_file(p['checkpoint']):
                raise ValueError(f'{stage} metrics differ from selected checkpoint')
            status='validated' if stage=='validation' else 'test_evaluated'
    index={}
    for path in _allowed(p):
        if path.is_file():
            if path.is_symlink() or not path.resolve().is_relative_to(p['run']):raise ValueError('Unsafe SegFormer artifact path')
            index[path.relative_to(p['run']).as_posix()]=sha256_file(path)
    relative=p['session'].relative_to(p['run']).as_posix();remote=remote_run_path(drive_root,p['run'].name)
    with tempfile.TemporaryDirectory(prefix='segformer-prior-') as temporary:
        staged=Path(temporary)
        transport.copy(remote,staged,[relative],'check prior SegFormer handoff')
        if (staged/relative).is_file():
            transport.check(remote,staged,[relative],'verify prior SegFormer handoff')
            previous=json.loads((staged/relative).read_text())
            if previous.get('experiment')!=experiment or previous.get('transfer')!='verified':raise ValueError('Unexpected prior SegFormer handoff')
            rank={'prepared':0,'training_incomplete':1,'trained':2,'validated':3,'test_evaluated':4}
            if (rank[status]<rank[previous['stage_status']]
                or any(index.get(r)!=h for r,h in previous['artifacts'].items())):
                raise ValueError('Remote artifacts differ; restore the saved run instead of overwriting')
    payload=dict(schema=1,notebook='11',run_name=p['run'].name,experiment=experiment,stage_status=status,
        transfer='pending',artifacts=index,source_experiment=config['source_experiment'],
        source_session09_sha256=config['source_session09_sha256'],source_session10_sha256=config['source_session10_sha256'])
    write_json(p['session'],payload)
    transport.copy(p['run'],remote,index,'upload SegFormer artifacts')
    transport.check(p['run'],remote,index,'verify SegFormer artifacts')
    if any(sha256_file(p['run']/r)!=h for r,h in index.items()):raise ValueError('Local files changed during transfer; session not published')
    payload['transfer']='verified';write_json(p['session'],payload)
    transport.copy(p['run'],remote,[relative],'publish Notebook 11 session')
    transport.check(p['run'],remote,[relative],'verify Notebook 11 session')
    with tempfile.TemporaryDirectory(prefix='segformer-readback-') as temporary:
        transport.copy(remote,temporary,[relative],'read back Notebook 11 session')
        if (Path(temporary)/relative).read_bytes()!=p['session'].read_bytes():raise ValueError('Remote session differs; success not verified')
    print(f'Verified SegFormer handoff: {remote}/{relative}; stage_status={status}')
    return payload


def restore(run,transport,*,experiment='segformer_b0_v1',drive_root='gdrive:artifacts/runs'):
    """Restore own artifacts after frozen source restoration, without rerunning work."""
    p=paths(run,experiment);relative=p['session'].relative_to(p['run']).as_posix()
    remote=remote_run_path(drive_root,p['run'].name)
    with tempfile.TemporaryDirectory(prefix='segformer-restore-') as temporary:
        staged=Path(temporary);transport.copy(remote,staged,[relative],'restore Notebook 11 session')
        if not (staged/relative).is_file():raise FileNotFoundError(f'Missing {remote}/{relative}')
        transport.check(remote,staged,[relative],'verify restored Notebook 11 session')
        payload=json.loads((staged/relative).read_text());index=payload.get('artifacts',{})
        allowed={f.relative_to(p['run']).as_posix() for f in _allowed(p)}
        required={p[k].relative_to(p['run']).as_posix() for k in ('config','splits','excluded')}
        if (payload.get('notebook')!='11' or payload.get('experiment')!=experiment
            or payload.get('run_name')!=p['run'].name or payload.get('transfer')!='verified'
            or not required<=set(index)<=allowed
            or any(payload.get(f'source_session{nb}_sha256')!=sha256_file(p['run']/f'sessions/{nb}/session.json') for nb in ('09','10'))):
            raise ValueError('Unexpected SegFormer handoff identity/source/artifacts')
        _restore(transport,remote,p['run'],index)
        if p['session'].exists() and p['session'].read_bytes()!=(staged/relative).read_bytes():raise ValueError('Existing local session differs')
        p['session'].parent.mkdir(parents=True,exist_ok=True);p['session'].write_bytes((staged/relative).read_bytes())
    verify(run,experiment)
    return payload
