"""Opt-in TRAIN-only U-Net diagnostics; never touch full/smoke/checkpoint handoffs."""
import json
import copy
import hashlib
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


def _measure(rows,image_root,samples,final_probabilities,show=False):
    if len(rows)!=len(samples) or len(rows)!=len(final_probabilities): raise ValueError('Final prediction/sample alignment mismatch')
    records=[]
    for row,sample,probabilities in zip(rows.to_dict('records'),samples,final_probabilities):
        x,y,t,reference=sample
        if not np.any(y==2): raise ValueError(f'Cup vanished after resizing: {row["image_id"]}')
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
              kind='one_image',epochs=None,roundtrip_reviewed=False,show=True,learning_rate_scale=1.0,
              loss_mode='baseline',class_weights=(1.0,1.0,4.0),source_tag=None,
              select_best_epoch=False,require_recorded_smoke=False,comparison_updates=300):
    """Fresh baseline; optional recorded diagnostic LR scaling; no full-run changes."""
    if loss_mode not in {'baseline','cup_weighted_ce'}: raise ValueError('Unknown diagnostic loss mode')
    if loss_mode=='cup_weighted_ce' and (len(class_weights)!=3 or not np.isfinite(class_weights).all() or min(class_weights)<=0 or class_weights[2]<=max(class_weights[:2])):
        raise ValueError('Weighted diagnostic requires three positive finite weights, with cup weighted most')
    if kind not in {'one_image','six_image'}: raise ValueError('Use one_image or six_image diagnostics')
    if isinstance(learning_rate_scale,bool) or not isinstance(learning_rate_scale,(int,float)) or not np.isfinite(learning_rate_scale) or learning_rate_scale<=0:
        raise ValueError('DEBUG_LR_SCALE must be a positive finite number')
    learning_rate_scale=float(learning_rate_scale)
    if not roundtrip_reviewed: raise ValueError('Inspect the perfect-target round trip and set ROUNDTRIP_REVIEWED=True first')
    p,config,train,root,provenance=_context(run,experiment,tag)
    evidence_root=root if source_tag is None else _context(run,experiment,source_tag)[3]
    report_path=evidence_root/'roundtrip.json'
    if not report_path.is_file(): raise FileNotFoundError('Run the round-trip diagnostic first')
    reference_report=json.loads(report_path.read_text())
    selected=image_id or reference_report['image_id']
    if any(reference_report.get(key)!=value for key,value in provenance.items()) or selected!=reference_report['image_id']:
        raise ValueError('Round-trip evidence differs from the fixed image/config/splits')
    if not reference_report['cup_retained']: raise ValueError('Training target has no cup pixels; do not fit')
    rows,cohort_source=fixed_smoke_rows(p,config,train)
    if require_recorded_smoke and cohort_source!='existing_smoke_record':
        raise FileNotFoundError('Exact original smoke IDs required: attach the original metrics/'+experiment+'_smoke/training.json; seeded reconstruction is disabled for this diagnostic')
    if select_best_epoch and (kind!='six_image' or loss_mode!='cup_weighted_ce'):
        raise ValueError('Worst-image selection is restricted to the weighted six-image diagnostic')
    if kind=='one_image':
        rows=train.loc[train.image_id.eq(selected)].copy()
    else:
        one_folder='one_image' if loss_mode=='baseline' else 'one_image_weighted'
        one=json.loads((evidence_root/one_folder/'report.json').read_text())
        if (not one.get('post_update_audit',{}).get('verified') or not one.get('both_model_dice_target_met') or one.get('image_ids')!=[selected]
            or any(one.get(key)!=value for key,value in provenance.items())):
            raise ValueError('One-image check has not passed both disc and cup Dice; inspect evidence before six-image fitting')
        if one.get('learning_rate_scale',1.0)!=learning_rate_scale:
            raise ValueError('Six-image DEBUG_LR_SCALE must match the passed one-image diagnostic')
        if loss_mode=='cup_weighted_ce' and one.get('class_weights')!=list(class_weights):
            raise ValueError('Six-image weights must match passed weighted one-image diagnostic')
        if len(rows)!=6: raise ValueError('Expected the existing six-image cohort; review its saved smoke IDs')
    if kind=='one_image' and loss_mode=='cup_weighted_ce':
        baseline=json.loads((evidence_root/'one_image'/'report.json').read_text())
        if (not baseline.get('post_update_audit',{}).get('verified') or baseline.get('both_model_dice_target_met')
            or baseline.get('image_ids')!=[selected] or baseline.get('learning_rate_scale',1.0)!=learning_rate_scale
            or any(baseline.get(key)!=value for key,value in provenance.items())):
            raise ValueError('Weighted trial requires a failed audited baseline on the same image, seed and LR scale')
    if rows.empty or not rows.split.eq('train').all(): raise ValueError('Training-only diagnostics required')
    from glaucoma.segmentation.unet import build_unet,make_dataset,segmentation_loss
    import tensorflow as tf
    settings=copy.deepcopy(config['settings'])
    original_learning_rate=settings['learning_rate']
    settings['learning_rate']=float(original_learning_rate*learning_rate_scale)
    if not np.isfinite(settings['learning_rate']) or settings['learning_rate']<=0:
        raise ValueError('Scaled diagnostic learning rate must be positive and finite')
    epochs=settings['smoke_epochs'] if epochs is None else epochs
    if select_best_epoch and (type(comparison_updates) is not int or comparison_updates<1): raise ValueError('Positive update comparison required')
    if type(epochs) is not int or epochs<1: raise ValueError('DEBUG_EPOCHS must be a positive integer')
    samples=[_sample(row,image_root,mask_root,settings) for row in rows.to_dict('records')]
    for _,target,_,_ in samples:
        if not np.any(target==2): raise ValueError('Cup missing in a resized training target')
    destination=root/(kind+('_weighted' if loss_mode=='cup_weighted_ce' else ''))
    if destination.exists() and source_tag is not None:
        raise FileExistsError('Weighted-six attempt exists. Choose a NEW WEIGHTED_SIX_TAG; retain the successful WEIGHTED_ONE_IMAGE_TAG.')
    if destination.exists():
        raise FileExistsError(f'Diagnostic attempt already exists: {destination}. Choose a NEW DEBUG_TAG and rerun/review its round trip; earlier files were preserved.')
    destination.mkdir(parents=True,exist_ok=False)  # never overwrite earlier debug attempts
    rows[['image_id','split']].to_csv(destination/'image_ids.csv',index=False)
    tf.keras.utils.set_random_seed(settings['seed'])
    tf.config.experimental.enable_op_determinism()
    model=build_unet(tuple(settings['input_size']),settings['base_filters'],settings['learning_rate'])
    if loss_mode=='cup_weighted_ce':
        from glaucoma.segmentation.unet_debug_losses import WeightedSparseCE
        from glaucoma.segmentation.unet import disc_dice,cup_dice,mean_disc_cup_dice
        model.compile(optimizer=model.optimizer,loss=WeightedSparseCE(class_weights),metrics=[disc_dice,cup_dice,mean_disc_cup_dice])
    initial_weights_sha256=hashlib.sha256(b''.join(weight.numpy().tobytes() for weight in model.weights)).hexdigest()
    if kind=='one_image' and loss_mode=='cup_weighted_ce' and baseline.get('initial_weights_sha256')!=initial_weights_sha256:
        raise ValueError('Weighted comparison must start from the same seeded initial model weights')
    if select_best_epoch and one.get('initial_weights_sha256')!=initial_weights_sha256:
        raise ValueError('Fresh six-image model initialization differs from passed weighted one-image model')
    loss_function=segmentation_loss if loss_mode=='baseline' else model.loss
    x=tf.convert_to_tensor(np.stack([sample[0] for sample in samples]),tf.float32)
    y=tf.convert_to_tensor(np.stack([sample[1] for sample in samples]),tf.int32)
    dataset=make_dataset(rows,image_root,mask_root,settings,'train',augment=False)
    if len(rows)==1:
        # The optimizer and post-update inference receive these exact frozen tensor values.
        dataset=tf.data.Dataset.from_tensors((x,y))
        options=tf.data.Options();options.threading.private_threadpool_size=1
        dataset=dataset.with_options(options)
    initial_loss=float(tf.reduce_mean(loss_function(y,model(x,training=False))))
    if not np.isfinite(initial_loss): raise ValueError('Initial existing loss is not finite; inspect sparse targets')
    _dump(destination/'settings.json',dict(**provenance,kind=kind,image_ids=rows.image_id.tolist(),
         seed=settings['seed'],epochs=epochs,augmentation=False,settings=settings,
         original_learning_rate=original_learning_rate,learning_rate_scale=learning_rate_scale,
         effective_learning_rate=settings['learning_rate'],
         optimizer=type(model.optimizer).__name__,loss=getattr(model.loss,'__name__',type(model.loss).__name__),
         loss_mode=loss_mode,class_weights=list(class_weights) if loss_mode!='baseline' else None,
         initial_weights_sha256=initial_weights_sha256,initial_loss=initial_loss))
    updates_per_epoch=(len(rows)+settings['batch_size']-1)//settings['batch_size']
    comparison_epoch=(comparison_updates+updates_per_epoch-1)//updates_per_epoch
    one_image_updates=one.get('post_update_audit',{}).get('optimizer_iteration') if kind=='six_image' else None
    if select_best_epoch:
        print('Weighted six-image budget:',dict(epochs=epochs,updates_per_epoch=updates_per_epoch,comparison_epoch=comparison_epoch,comparison_updates=comparison_updates,one_image_exposures=one_image_updates))
    # One forward pass after EACH optimizer update. The last output is the sole final prediction.
    trace=[]
    class PostUpdate(tf.keras.callbacks.Callback):
        best_min=-1.0
        first_all_pass_epoch=None
        comparison=None
        def on_epoch_begin(self,epoch,logs=None): self.epoch=epoch+1
        def on_train_batch_end(self,batch,logs=None):
            self.final_probabilities=self.model(x,training=False).numpy()
            if not np.isfinite(self.final_probabilities).all(): raise ValueError('Nonfinite post-update prediction')
            self.iteration=int(self.model.optimizer.iterations.numpy())
            self.fitted_model_id=id(self.model)
            self.scores=[]
            step_rows=[]
            for row,target,probability in zip(rows.to_dict('records'),y.numpy(),self.final_probabilities):
                labels=np.argmax(probability,axis=-1).astype(np.uint8)
                score=score_prediction(target,labels)
                self.scores.append(score)
                step_rows.append(dict(epoch=self.epoch,batch=batch,optimizer_iteration=self.iteration,image_id=row['image_id'],
                    hard_disc_dice=score['disc_dice'],hard_cup_dice=score['cup_dice'],predicted_cup_pixels=int(np.count_nonzero(labels==2))))
            trace.extend(step_rows)
            trace_path=destination/'post_update_hard_dice.csv'
            pd.DataFrame(step_rows).to_csv(trace_path,index=False,mode='a',header=not trace_path.exists())
        def on_epoch_end(self,epoch,logs=None):
            logs['post_update_disc_dice']=float(np.mean([r['disc_dice'] for r in self.scores]))
            logs['post_update_cup_dice']=float(np.mean([r['cup_dice'] for r in self.scores]))
            if select_best_epoch:
                if self.iteration!=self.epoch*updates_per_epoch: raise ValueError('Actual optimizer updates differ from the exposure budget')
                minimum=min(min(r['disc_dice'],r['cup_dice']) for r in self.scores)
                passed=minimum>=settings['smoke_dice_target']
                per_image=[dict(image_id=row['image_id'],epoch=self.epoch,optimizer_updates=self.iteration,
                    exposures_per_image=self.epoch,disc_dice=score['disc_dice'],cup_dice=score['cup_dice'])
                    for row,score in zip(rows.to_dict('records'),self.scores)]
                path=destination/'epoch_per_image.csv'
                pd.DataFrame(per_image).to_csv(path,index=False,mode='a',header=not path.exists())
                summary=dict(epoch=self.epoch,optimizer_updates=self.iteration,exposures_per_image=self.epoch,
                    worst_image_mask_dice=minimum,all_six_both_masks_pass=passed)
                path=destination/'epoch_selection.csv'
                pd.DataFrame([summary]).to_csv(path,index=False,mode='a',header=not path.exists())
                logs['worst_image_mask_dice']=minimum
                if passed and self.first_all_pass_epoch is None:self.first_all_pass_epoch=self.epoch
                if minimum>self.best_min:
                    self.best_min=minimum;self.best_epoch=self.epoch;self.best_iteration=self.iteration
                    self.best_probabilities=self.final_probabilities.copy();self.best_scores=copy.deepcopy(self.scores)
                    self.model.save(destination/'best.keras')
                if self.epoch==comparison_epoch:
                    self.comparison=dict(**summary,per_image=per_image,requested_updates=comparison_updates,
                        one_image_exposures=one_image_updates)
                    _dump(destination/f'comparison_{comparison_updates}_updates.json',self.comparison)
                    print('Update-budget comparison:',summary)
                    print(pd.DataFrame(per_image).to_string(index=False))
                # Always reach the update comparison; continue only while all-mask fit is unmet.
                if self.epoch>=comparison_epoch and self.best_min>=settings['smoke_dice_target']:
                    self.model.stop_training=True

    capture=PostUpdate()
    history=model.fit(dataset,epochs=epochs,shuffle=False,verbose=2,
                      callbacks=[capture,tf.keras.callbacks.CSVLogger(str(destination/'epochs.csv'))]).history
    if capture.fitted_model_id!=id(model) or capture.iteration!=int(model.optimizer.iterations.numpy()):
        raise ValueError('Fitted model/optimizer changed after final captured update')
    training_final_iteration=capture.iteration
    final_probabilities=capture.best_probabilities if select_best_epoch else capture.final_probabilities
    measurement_scores=capture.best_scores if select_best_epoch else capture.scores
    measurement_iteration=capture.best_iteration if select_best_epoch else capture.iteration
    # Check the existing Keras metric definition against independent numpy hard-label scoring.
    from glaucoma.segmentation.unet import disc_dice,cup_dice
    manual=np.array([[r['disc_dice'],r['cup_dice']] for r in measurement_scores])
    keras=np.stack([disc_dice(y,final_probabilities).numpy(),cup_dice(y,final_probabilities).numpy()],axis=-1)
    if not np.allclose(manual,keras,atol=1e-6): raise ValueError('Manual and Keras hard Dice disagree')
    audit=dict(verified=True,same_fitted_model_instance=True,checkpoint_reloaded=False,
               model_object_id=str(id(model)),optimizer_iteration=measurement_iteration,training_final_optimizer_iteration=training_final_iteration,
               input_tensor_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
               target_tensor_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest(),
               final_probabilities_sha256=hashlib.sha256(final_probabilities.tobytes()).hexdigest(),
               max_manual_keras_dice_difference=float(np.max(np.abs(manual-keras))),
               keras_epoch_metric='hard argmax of pre-update forward outputs, aggregated over the epoch',
               final_metric=('hard argmax on cached output from selected worst-image epoch' if select_best_epoch else 'hard argmax on one cached post-final-update forward output'),
               baseline_loss_dice='soft probabilities; not the logged hard Dice metric')
    _dump(destination/'history.json',{key:[float(x) for x in values] for key,values in history.items()})
    if not select_best_epoch: model.save(destination/'model.keras')
    records=_measure(rows,image_root,samples,final_probabilities,show=show)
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
                per_image=records,initial_loss=initial_loss,loss_mode=loss_mode,initial_weights_sha256=initial_weights_sha256,
                class_weights=list(class_weights) if loss_mode!='baseline' else None,post_update_audit=audit,
                final_loss=float(tf.reduce_mean(loss_function(y,tf.convert_to_tensor(final_probabilities)))) )
    if select_best_epoch:
        result['epoch_selection']=dict(criterion='maximize min of all six disc and cup hard Dice; first best tie',selection_coordinate_space='model_input_grid',
            selected_epoch=capture.best_epoch,selected_updates=capture.best_iteration,worst_image_mask_dice=capture.best_min,
            checkpoint='best.keras',checkpoint_sha256=sha256_file(destination/'best.keras'),
            all_six_both_masks_same_epoch=capture.best_min>=target,first_all_pass_epoch=capture.first_all_pass_epoch,
            completed_epochs=len(history['loss']),total_optimizer_updates=training_final_iteration,
            exposures_per_image=len(history['loss']),updates_per_epoch=updates_per_epoch,
            one_image_exposures=one_image_updates,planned_comparison_epoch=comparison_epoch,
            comparison_update_budget=comparison_updates,comparison=capture.comparison)
        result['source_one_image_tag']=source_tag or tag
        result['source_one_image_report_sha256']=sha256_file(evidence_root/one_folder/'report.json')
        print('Selected simultaneous worst-image result:',json.dumps(result['epoch_selection'],indent=2))
    _dump(destination/'report.json',result)
    print(pd.DataFrame(flat).to_string(index=False))
    print(json.dumps(audit,indent=2))
    print('Diagnostic learning rate:',settings['learning_rate'],'(saved baseline:',original_learning_rate,')')
    print('Every image passes BOTH disc/cup targets:',result['both_model_dice_target_met'])
    if show:
        import matplotlib.pyplot as plt
        figure,axes=plt.subplots(1,2,figsize=(11,4))
        axes[0].plot(history['loss'],label=loss_mode)
        for key in ('post_update_disc_dice','post_update_cup_dice'): axes[1].plot(history[key],label=key)
        for axis in axes: axis.legend();axis.set_xlabel('Epoch (zero-based)')
        figure.tight_layout();plt.show()
    return result


def weighted_six_debug(run,image_root,mask_root,*,source_tag,tag='weighted_six_v1',
                       experiment='unet_v1',epochs=300,roundtrip_reviewed=False,show=True):
    """Strict recorded cohort, passed weighted source, 300-update/exposure comparison."""
    if not isinstance(source_tag,str) or not source_tag.strip(): raise ValueError('Name the actual passed weighted one-image source tag')
    if tag==source_tag: raise ValueError('Use a separate weighted-six debug tag')
    if type(epochs) is not int or not 1<=epochs<=300: raise ValueError('Weighted-six epochs must be 1..300')
    _,config,_,source,_=_context(run,experiment,source_tag)
    if not np.isclose(config['settings']['smoke_dice_target'],0.90,rtol=0,atol=1e-12):
        raise ValueError('This comparison requires the 0.90 disc/cup target')
    one=json.loads((source/'one_image_weighted/report.json').read_text())
    if one.get('loss_mode')!='cup_weighted_ce' or one.get('learning_rate_scale')!=0.1:
        raise ValueError('Passed weighted one-image run must use cup_weighted_ce and DEBUG_LR_SCALE=0.1')
    if not np.isclose(config['settings']['learning_rate']*0.1,0.0001,rtol=0,atol=1e-12):
        raise ValueError('Expected effective diagnostic learning rate 0.0001')
    print('Effective loss: class-weighted sparse CE; weights:',one['class_weights'],'; LR: 0.0001; seed:',config['settings']['seed'])
    return fit_debug(run,image_root,mask_root,experiment=experiment,tag=tag,image_id=one['image_ids'][0],
        kind='six_image',epochs=epochs,roundtrip_reviewed=roundtrip_reviewed,show=show,learning_rate_scale=0.1,
        loss_mode='cup_weighted_ce',class_weights=one['class_weights'],source_tag=source_tag,
        select_best_epoch=True,require_recorded_smoke=True,comparison_updates=300)


def stage_weighted_six_evidence(run,*,source_tag,experiment='unet_v1',one_image_report=None,
                                 roundtrip_report=None,smoke_record=None):
    """Copy explicitly attached JSON evidence byte-for-byte to its expected local layout."""
    p,_,train,root,provenance=_context(run,experiment,source_tag)
    targets={'one_image_report':root/'one_image_weighted/report.json',
             'roundtrip_report':root/'roundtrip.json',
             'smoke_record':paths(run,experiment+'_smoke')['state']}
    supplied={'one_image_report':one_image_report,'roundtrip_report':roundtrip_report,'smoke_record':smoke_record}
    pending=[]
    records={}
    for kind,value in supplied.items():
        if value is None:continue
        source=Path(value).expanduser().resolve()
        if not source.is_file():raise FileNotFoundError(f'Attached {kind} does not exist: {source}')
        record=json.loads(source.read_text())
        if any(record.get(key)!=digest for key,digest in provenance.items()):
            raise ValueError(f'{kind} belongs to different frozen config/assignments; original evidence preserved')
        if kind=='one_image_report':
            ids=record.get('image_ids',[])
            if (record.get('loss_mode')!='cup_weighted_ce' or not record.get('both_model_dice_target_met')
                or not record.get('post_update_audit',{}).get('verified') or len(ids)!=1 or ids[0] not in set(train.image_id)
                or record.get('learning_rate_scale')!=0.1):
                raise ValueError('Attach the passed audited weighted-one report at LR scale 0.1')
        elif kind=='roundtrip_report':
            if record.get('image_id') not in set(train.image_id) or not record.get('cup_retained'):
                raise ValueError('Attach a valid TRAIN round-trip report with retained cup')
        else:
            ids=record.get('image_ids',[])
            if not record.get('smoke') or len(ids)!=6 or len(set(ids))!=6 or not set(ids)<=set(train.image_id):
                raise ValueError('Original smoke record must contain the exact six unique valid TRAIN IDs')
        destination=targets[kind]
        if destination.is_symlink() or not destination.resolve().is_relative_to(p['run']):
            raise ValueError('Evidence destination escapes writable run')
        if destination.exists() and destination.read_bytes()!=source.read_bytes():
            raise FileExistsError(f'Existing evidence differs: {destination}; nothing was overwritten')
        records[kind]=record
        pending.append((source,destination))
    for kind,destination in targets.items():
        if kind not in records and destination.is_file():records[kind]=json.loads(destination.read_text())
    if 'one_image_report' in records and 'roundtrip_report' in records:
        if records['one_image_report'].get('image_ids')!=[records['roundtrip_report'].get('image_id')]:
            raise ValueError('One-image and round-trip evidence refer to different TRAIN images')
    # All supplied evidence is validated before any copy. Never fabricate missing files.
    for source,destination in pending:
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():destination.write_bytes(source.read_bytes())
        if destination.read_bytes()!=source.read_bytes():raise ValueError('Evidence staging verification failed')
        print('Verified staged evidence:',destination)
    missing=[str(path) for path in targets.values() if not path.is_file()]
    if missing:print('Still required before weighted-six training:\n'+'\n'.join(missing))
    return missing


def restore_weighted_one_report(run,transport,*,source_tag,experiment='unet_v1',drive_root='gdrive:artifacts/runs'):
    """Restore the exact report-only Drive location from the standalone save snippet."""
    import tempfile
    p,_,_,root,_=_context(run,experiment,source_tag)
    relative=f'metrics/diagnostic_reports/{experiment}/{source_tag}/one_image_weighted/report.json'
    remote=remote_run_path(drive_root,p['run'].name)
    with tempfile.TemporaryDirectory(prefix='weighted-one-drive-') as temporary:
        staged=Path(temporary)
        transport.copy(remote,staged,[relative],'restore weighted one-image report')
        report=staged/relative
        if not report.is_file():
            raise FileNotFoundError(f'Weighted one-image report is missing on Drive: {remote}/{relative}. Run the report-save snippet in the original runtime first, or set WEIGHTED_ONE_REPORT_FILE to an attached copy.')
        transport.check(remote,staged,[relative],'verify restored weighted one-image report')
        stage_weighted_six_evidence(run,source_tag=source_tag,experiment=experiment,one_image_report=report)
        destination=root/'one_image_weighted/report.json'
        if destination.read_bytes()!=report.read_bytes():raise ValueError('Restored weighted report differs; success not verified')
    print('Verified weighted one-image report restored from Drive:',remote+'/'+relative)
    return destination
