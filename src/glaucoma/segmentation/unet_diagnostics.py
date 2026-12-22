"""Opt-in TRAIN-only U-Net diagnostics; never touch full/smoke/checkpoint handoffs."""
import json
import copy
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from glaucoma.segmentation.unet_data import inverse_classes, load_sample
from glaucoma.segmentation.unet_workflow import _verify_records, paths, score_prediction
from glaucoma.utils.drive_handoff import remote_run_path, sha256_file


def _context(run, experiment, tag):
    remote_run_path('gdrive:artifacts/runs', tag)  # reject separators/traversal
    p = paths(run, experiment)
    config, frame = _verify_records(p)
    train = frame.loc[frame.split.eq('train')].copy()
    if train.empty or not train['valid'].eq(True).all() or not train.official_split.eq('train').all():
        raise ValueError('Diagnostics require valid frozen TRAIN assignments only')
    root = p['run']/'diagnostics'/experiment/tag
    if not root.resolve().is_relative_to(p['run']):
        raise ValueError('Diagnostic output escapes run')
    provenance = dict(config_sha256=sha256_file(p['config']), assignments_sha256=sha256_file(p['splits']))
    return p, config, train, root, provenance


def fixed_smoke_rows(p, config, train):
    """Reuse recorded smoke IDs, or reproduce the exact existing seeded selection."""
    state_path = paths(p['run'], config['experiment']+'_smoke')['state']
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        if (state.get('config_sha256') != sha256_file(p['config'])
            or state.get('assignments_sha256') != sha256_file(p['splits']) or not state.get('smoke')):
            raise ValueError('Existing smoke record differs from frozen configuration/assignments')
        ids = state.get('image_ids', [])
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(train.image_id):
            raise ValueError('Smoke record must contain unique valid TRAIN IDs')
        return train.set_index('image_id').loc[ids].reset_index(), 'existing_smoke_record'
    count = int(config['settings'].get('smoke_count', 6))
    return train.sample(n=count, random_state=config['settings']['seed']).copy(), 'existing_seeded_selection'


def _counts(labels):
    return {name:int(np.count_nonzero(labels==key)) for key,name in enumerate(('background','rim','cup'))}


def _components(mask):
    return int(cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0]-1)


def _padding(transform):
    t=transform
    mask=np.ones((t['target_height'],t['target_width']),bool)
    mask[t['pad_top']:t['pad_top']+t['resized_height'],t['pad_left']:t['pad_left']+t['resized_width']]=False
    return mask


def _dump(path, value):
    text=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if path.exists() and path.read_text()!=text:
        raise FileExistsError('Diagnostic report differs; choose a new DEBUG_TAG to preserve earlier evidence')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists(): path.write_text(text)


def _sample(row, image_root, mask_root, settings):
    from glaucoma.segmentation.unet import make_dataset
    image,target,transform,reference=load_sample(row,image_root,mask_root,settings['input_size'])
    # Exercise the real finite training loader, with augmentation explicitly disabled.
    batch=next(iter(make_dataset(pd.DataFrame([row]),image_root,mask_root,settings,'train',augment=False)))
    x,y=(array.numpy() for array in batch)
    if not np.array_equal(x[0],image) or not np.array_equal(y[0],target):
        raise ValueError('Loader and actual training tensor/target differ')
    if y.dtype!=np.int32 or x.dtype!=np.float32 or not set(np.unique(y)) <= {0,1,2}:
        raise ValueError('Sparse loss requires int32 [N,H,W] IDs 0,1,2 and float32 RGB')
    return x[0],y[0],transform,reference


def _original(row, image_root):
    path=(Path(image_root)/row['image_path']).resolve()
    if not path.is_relative_to(Path(image_root).resolve()): raise ValueError('Image escapes root')
    return cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)


def _overlay(axis, image, labels, title):
    axis.imshow(image)
    h,w=labels.shape
    for mask,color in ((labels>0,'lime'),(labels==2,'cyan')):
        if mask.any():
            # Include the outer boundary even for all-foreground/rectangular predictions.
            axis.contour(np.arange(-1,w+1),np.arange(-1,h+1),np.pad(mask,1),levels=[0.5],colors=[color],linewidths=1)
    axis.set_xlim(-0.5,w-0.5);axis.set_ylim(h-0.5,-0.5)
    axis.set_title(title);axis.axis('off')


def roundtrip(run,image_root,mask_root,*,experiment='unet_v1',tag='debug_v1',image_id=None,show=True):
    p,config,train,root,provenance=_context(run,experiment,tag)
    cohort,_=fixed_smoke_rows(p,config,train)
    selected=image_id or cohort.iloc[0].image_id
    match=train.loc[train.image_id.eq(selected)]
    if len(match)!=1: raise ValueError('DEBUG_IMAGE_ID must be a valid frozen TRAIN image')
    row=match.iloc[0].to_dict()
    x,y,transform,reference=_sample(row,image_root,mask_root,config['settings'])
    from glaucoma.segmentation.unet import segmentation_loss
    perfect_probabilities=np.eye(3,dtype=np.float32)[y]
    perfect_loss=float(segmentation_loss(y[None],perfect_probabilities[None]).numpy().mean())
    if not np.isfinite(perfect_loss): raise ValueError('Existing sparse loss failed on perfect target probabilities')
    # Perfect three-channel probabilities -> same argmax labels and restoration as inference.
    perfect=np.argmax(perfect_probabilities,axis=-1).astype(np.uint8)
    restored=inverse_classes(perfect,transform)
    metrics=score_prediction(reference,restored)
    report=dict(image_id=selected,split='train',**provenance,transform=transform,
                pad_bottom=transform['target_height']-transform['resized_height']-transform['pad_top'],
                pad_right=transform['target_width']-transform['resized_width']-transform['pad_left'],
                image_tensor_shape=list(x.shape),image_dtype=str(x.dtype),image_range=[float(x.min()),float(x.max())],
                target_shape=list(y.shape),target_dtype=str(y.dtype),target_ids=np.unique(y).tolist(),
                actual_loss_input_shape=[1,*y.shape],perfect_target_loss=perfect_loss,
                sparse_loss_ids_correct=True,cup_retained=bool(np.any(y==2)),
                original_counts=_counts(reference),transformed_counts=_counts(y),restored_counts=_counts(restored),
                original_cup_components=_components(reference==2),target_cup_components=_components(y==2),
                restored_disc_components=_components(restored>0),restored_cup_components=_components(restored==2),
                vcdr_difference=(metrics['predicted_vcdr']-metrics['reference_vcdr']) if metrics['predicted_vcdr'] is not None else None,
                metrics=metrics)
    _dump(root/'roundtrip.json',report)
    print(json.dumps(report,indent=2))
    if not report['cup_retained']: print('STOP: cup vanished in the training target; review resolution before fitting.')
    if show:
        import matplotlib.pyplot as plt
        figure,axes=plt.subplots(1,3,figsize=(15,5))
        original=_original(row,image_root)
        for axis,img,labels,title in zip(axes,(original,x,original),(reference,y,restored),
                                        ('Original reference','Exact training target','Perfect target restored')):
            _overlay(axis,img,labels,title)
        figure.suptitle(f'{selected}: disc=green, cup=cyan; inspect alignment, clipping and boundaries')
        figure.tight_layout();plt.show()
    return report


def _measure(model,rows,image_root,mask_root,settings,show=False):
    records=[]
    for row in rows.to_dict('records'):
        x,y,t,reference=_sample(row,image_root,mask_root,settings)
        if not np.any(y==2): raise ValueError(f'Cup vanished after resizing: {row["image_id"]}')
        probabilities=model(x[None],training=False).numpy()[0]
        if not np.isfinite(probabilities).all(): raise ValueError('Nonfinite prediction scores')
        predicted=np.argmax(probabilities,axis=-1).astype(np.uint8)
        restored=inverse_classes(predicted,t)
        grid=score_prediction(y,predicted);original=score_prediction(reference,restored)
        record=dict(image_id=row['image_id'],model_disc_dice=grid['disc_dice'],model_cup_dice=grid['cup_dice'],
                    original_disc_dice=original['disc_dice'],original_cup_dice=original['cup_dice'],
                    original_vcdr_absolute_error=original['vcdr_absolute_error'],
                    predicted_counts=_counts(predicted),restored_predicted_counts=_counts(restored),
                    target_counts=_counts(y),foreground_in_padding=int(np.count_nonzero((predicted>0)&_padding(t))),
                    target_cup_components=_components(y==2),
                    predicted_cup_components=_components(predicted==2),
                    mean_cup_probability_on_reference_cup=float(probabilities[...,2][y==2].mean()))
        records.append(record)
        if show:
            import matplotlib.pyplot as plt
            figure,axes=plt.subplots(2,2,figsize=(10,9))
            rgb=_original(row,image_root)
            for axis,img,labels,title in ((axes[0,0],x,y,'Model grid: reference'),
                    (axes[0,1],x,predicted,'Model grid: prediction'),
                    (axes[1,0],rgb,reference,'Original: reference'),(axes[1,1],rgb,restored,'Original: prediction')):
                _overlay(axis,img,labels,title)
            figure.suptitle(f'{row["image_id"]}: grid disc={grid["disc_dice"]:.3f}, cup={grid["cup_dice"]:.3f}')
            figure.tight_layout();plt.show()
    return records


def fit_debug(run,image_root,mask_root,*,experiment='unet_v1',tag='debug_v1',image_id=None,
              kind='one_image',epochs=None,roundtrip_reviewed=False,show=True,learning_rate_scale=1.0):
    """Fresh baseline; optional recorded diagnostic LR scaling; no full-run changes."""
    if kind not in {'one_image','six_image'}: raise ValueError('Use one_image or six_image diagnostics')
    if isinstance(learning_rate_scale,bool) or not isinstance(learning_rate_scale,(int,float)) or not np.isfinite(learning_rate_scale) or learning_rate_scale<=0:
        raise ValueError('DEBUG_LR_SCALE must be a positive finite number')
    learning_rate_scale=float(learning_rate_scale)
    if not roundtrip_reviewed: raise ValueError('Inspect the perfect-target round trip and set ROUNDTRIP_REVIEWED=True first')
    p,config,train,root,provenance=_context(run,experiment,tag)
    report_path=root/'roundtrip.json'
    if not report_path.is_file(): raise FileNotFoundError('Run the round-trip diagnostic first')
    reference_report=json.loads(report_path.read_text())
    selected=image_id or reference_report['image_id']
    if any(reference_report.get(key)!=value for key,value in provenance.items()) or selected!=reference_report['image_id']:
        raise ValueError('Round-trip evidence differs from the fixed image/config/splits')
    if not reference_report['cup_retained']: raise ValueError('Training target has no cup pixels; do not fit')
    rows,cohort_source=fixed_smoke_rows(p,config,train)
    if kind=='one_image':
        rows=train.loc[train.image_id.eq(selected)].copy()
    else:
        one=json.loads((root/'one_image'/'report.json').read_text())
        if (not one.get('both_model_dice_target_met') or one.get('image_ids')!=[selected]
            or any(one.get(key)!=value for key,value in provenance.items())):
            raise ValueError('One-image check has not passed both disc and cup Dice; inspect evidence before six-image fitting')
        if one.get('learning_rate_scale',1.0)!=learning_rate_scale:
            raise ValueError('Six-image DEBUG_LR_SCALE must match the passed one-image diagnostic')
        if len(rows)!=6: raise ValueError('Expected the existing six-image cohort; review its saved smoke IDs')
    if rows.empty or not rows.split.eq('train').all(): raise ValueError('Training-only diagnostics required')
    from glaucoma.segmentation.unet import build_unet,make_dataset,segmentation_loss
    import tensorflow as tf
    settings=copy.deepcopy(config['settings'])
    original_learning_rate=settings['learning_rate']
    settings['learning_rate']=float(original_learning_rate*learning_rate_scale)
    if not np.isfinite(settings['learning_rate']) or settings['learning_rate']<=0:
        raise ValueError('Scaled diagnostic learning rate must be positive and finite')
    epochs=settings['smoke_epochs'] if epochs is None else epochs
    if type(epochs) is not int or epochs<1: raise ValueError('DEBUG_EPOCHS must be a positive integer')
    for row in rows.to_dict('records'):
        _,target,_,_=_sample(row,image_root,mask_root,settings)
        if not np.any(target==2): raise ValueError('Cup missing in a resized training target')
    destination=root/kind
    if destination.exists():
        raise FileExistsError(f'Diagnostic attempt already exists: {destination}. Choose a NEW DEBUG_TAG and rerun/review its round trip; earlier files were preserved.')
    destination.mkdir(parents=True,exist_ok=False)  # never overwrite earlier debug attempts
    rows[['image_id','split']].to_csv(destination/'image_ids.csv',index=False)
    tf.keras.utils.set_random_seed(settings['seed'])
    tf.config.experimental.enable_op_determinism()
    model=build_unet(tuple(settings['input_size']),settings['base_filters'],settings['learning_rate'])
    dataset=make_dataset(rows,image_root,mask_root,settings,'train',augment=False)
    x,y=next(iter(dataset))
    initial_loss=float(tf.reduce_mean(segmentation_loss(y,model(x,training=False))))
    if not np.isfinite(initial_loss): raise ValueError('Initial existing loss is not finite; inspect sparse targets')
    _dump(destination/'settings.json',dict(**provenance,kind=kind,image_ids=rows.image_id.tolist(),
         seed=settings['seed'],epochs=epochs,augmentation=False,settings=settings,
         original_learning_rate=original_learning_rate,learning_rate_scale=learning_rate_scale,
         effective_learning_rate=settings['learning_rate'],
         optimizer=type(model.optimizer).__name__,loss=model.loss.__name__,initial_loss=initial_loss))
    history=model.fit(dataset,epochs=epochs,shuffle=False,verbose=2,
                      callbacks=[tf.keras.callbacks.CSVLogger(str(destination/'epochs.csv'))]).history
    _dump(destination/'history.json',{key:[float(x) for x in values] for key,values in history.items()})
    model.save(destination/'model.keras')
    records=_measure(model,rows,image_root,mask_root,settings,show=show)
    # CSV columns remain scalar and make empty/fragmented cups visible per image.
    flat=[{**{k:v for k,v in r.items() if not isinstance(v,dict)},
           **{'target_'+k+'_pixels':v for k,v in r['target_counts'].items()},
           **{'predicted_'+k+'_pixels':v for k,v in r['predicted_counts'].items()},
           **{'restored_predicted_'+k+'_pixels':v for k,v in r['restored_predicted_counts'].items()}} for r in records]
    pd.DataFrame(flat).to_csv(destination/'per_image.csv',index=False)
    target=settings['smoke_dice_target']
    result=dict(**provenance,kind=kind,image_ids=rows.image_id.tolist(),cohort_source=cohort_source,
                original_learning_rate=original_learning_rate,learning_rate_scale=learning_rate_scale,
                effective_learning_rate=settings['learning_rate'],
                dice_target=target,both_model_dice_target_met=all(r['model_disc_dice']>=target and r['model_cup_dice']>=target for r in records),
                mean_model_disc_dice=float(np.mean([r['model_disc_dice'] for r in records])),
                mean_model_cup_dice=float(np.mean([r['model_cup_dice'] for r in records])),
                per_image=records,initial_loss=initial_loss,
                final_loss=float(model.evaluate(dataset,return_dict=True,verbose=0)['loss']))
    _dump(destination/'report.json',result)
    print(pd.DataFrame(flat).to_string(index=False))
    print('Diagnostic learning rate:',settings['learning_rate'],'(saved baseline:',original_learning_rate,')')
    print('Every image passes BOTH disc/cup targets:',result['both_model_dice_target_met'])
    if show:
        import matplotlib.pyplot as plt
        figure,axes=plt.subplots(1,2,figsize=(11,4))
        axes[0].plot(history['loss'],label='existing loss')
        for key in ('disc_dice','cup_dice'): axes[1].plot(history[key],label=key)
        for axis in axes: axis.legend();axis.set_xlabel('Epoch (zero-based)')
        figure.tight_layout();plt.show()
    return result
