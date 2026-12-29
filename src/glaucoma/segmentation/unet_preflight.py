"""Opt-in weighted U-Net configuration and TRAIN-free synthetic checkpoint preflight."""
import json
import copy
from pathlib import Path
import tempfile

import numpy as np

from glaucoma.utils.drive_handoff import remote_run_path, sha256_file, _restore


def normalize_loss_settings(settings):
    """Return a validated copy; old configs without loss fields remain baseline."""
    result=copy.deepcopy(settings)
    mode=result.get('loss_mode','baseline')
    if mode not in ('baseline','cup_weighted_ce'):raise ValueError('Use baseline or cup_weighted_ce')
    if mode=='baseline':
        if result.get('class_weights') is not None:
            raise ValueError('Baseline loss uses class_weights=None')
        weights=None
    else:
        try:array=np.asarray(result.get('class_weights'),dtype=float)
        except (TypeError,ValueError):raise ValueError('Three positive finite background/rim/cup weights required') from None
        if array.shape!=(3,) or not np.isfinite(array).all() or (array<=0).any():
            raise ValueError('Three positive finite background/rim/cup weights required')
        weights=array.tolist()
    result.update(loss_mode=mode,class_weights=weights)
    return result


def loss_contract(settings):
    normalized=normalize_loss_settings(settings)
    if normalized['loss_mode']=='baseline':
        return dict(mode='baseline',class_weights=None,implementation='segmentation_loss')
    return dict(mode='cup_weighted_ce',class_weights=normalized['class_weights'],implementation='WeightedSparseCE',
                normalization='per-image weighted pixel sum divided by pixel-weight sum; no Dice term')


def build_for_settings(settings):
    from .unet import build_unet,disc_dice,cup_dice,mean_disc_cup_dice
    model=build_unet(tuple(settings['input_size']),settings['base_filters'],settings['learning_rate'])
    contract=loss_contract(settings)
    if contract['mode']=='cup_weighted_ce':
        from .unet_debug_losses import WeightedSparseCE
        model.compile(optimizer=model.optimizer,loss=WeightedSparseCE(contract['class_weights']),
                      metrics=[disc_dice,cup_dice,mean_disc_cup_dice])
    return model


def check_model_loss(model,contract):
    from .unet_debug_losses import WeightedSparseCE
    if (not isinstance(model.loss,WeightedSparseCE)
        or list(model.loss.class_weights)!=contract['class_weights']):
        raise ValueError('Checkpoint compiled loss/weights differ from the recorded weighted experiment')


def source_records(run,experiment):
    from .segformer_workflow import verify
    return verify(run,experiment)


def verify_assignment_source(run,config):
    source=config['assignment_source']
    p,_,_=source_records(run,source['experiment'])
    if (sha256_file(p['config'])!=source['config_sha256']
        or sha256_file(p['splits'])!=source['assignments_sha256']
        or config['assignments_sha256']!=source['assignments_sha256']
        or config.get('loss')!=loss_contract(config['settings'])):
        raise ValueError('Weighted U-Net loss or SegFormer frozen-assignment provenance differs')
    return p


def restore_assignment_source(run,transport,source_experiment='segformer_b0_v1',drive_root='gdrive:artifacts/runs'):
    """Read only the selected SegFormer config/assignment/exclusion metadata, not weights."""
    from .segformer_workflow import paths
    p=paths(run,source_experiment);remote=remote_run_path(drive_root,p['run'].name)
    relative=p['session'].relative_to(p['run']).as_posix()
    with tempfile.TemporaryDirectory(prefix='unet-assignment-source-') as temporary:
        staged=Path(temporary);transport.copy(remote,staged,[relative],'restore SegFormer assignment session')
        if not (staged/relative).is_file():raise FileNotFoundError(f'SegFormer must publish {remote}/{relative}')
        transport.check(remote,staged,[relative],'verify SegFormer assignment session')
        session=json.loads((staged/relative).read_text())
        required=[p[k].relative_to(p['run']).as_posix() for k in ('config','splits','excluded')]
        if (session.get('notebook')!='11' or session.get('experiment')!=source_experiment
            or session.get('run_name')!=p['run'].name or session.get('transfer')!='verified'
            or session.get('source_notebook')!='09'
            or session.get('source_session09_sha256')!=sha256_file(p['run']/'sessions/09/session.json')
            or not set(required)<=set(session.get('artifacts',{}))):
            raise ValueError('Unexpected SegFormer assignment-source handoff/provenance')
        _restore(transport,remote,p['run'],{r:session['artifacts'][r] for r in required})
    return source_records(run,source_experiment)


def preflight(run,experiment):
    """Build, save/reload compiled .keras and compare synthetic outputs/loss; never fit."""
    import tensorflow as tf
    from .unet_workflow import paths,_verify_records,_write
    p=paths(run,experiment);config,_=_verify_records(p);contract=loss_contract(config['settings'])
    if contract['mode']!='cup_weighted_ce':raise ValueError('This preflight is for the separate weighted experiment')
    source=verify_assignment_source(run,config) if config.get('assignment_source') else None
    tf.keras.utils.set_random_seed(config['settings']['seed'])
    size=config['settings']['input_size']
    rng=np.random.default_rng(config['settings']['seed'])
    x=rng.random((1,*size,3),dtype=np.float32)
    y=np.zeros((1,*size),np.int32);h,w=size
    y[:,h//4:3*h//4,w//4:3*w//4]=1;y[:,3*h//8:5*h//8,3*w//8:5*w//8]=2
    # CPU-only, synthetic tensors; no fundus or test image is loaded.
    with tf.device('/CPU:0'):
        model=build_for_settings(config['settings']);check_model_loss(model,contract)
        if hasattr(model.optimizer,'build'):model.optimizer.build(model.trainable_variables)
        prediction=model(x,training=False).numpy();loss=float(model.loss(y,prediction).numpy())
        with tempfile.TemporaryDirectory(prefix='unet-weighted-preflight-') as temporary:
            checkpoint=Path(temporary)/'preflight.keras';model.save(checkpoint)
            loaded=tf.keras.models.load_model(checkpoint,compile=True)
            check_model_loss(loaded,contract)
            restored=loaded(x,training=False).numpy();restored_loss=float(loaded.loss(y,restored).numpy())
            np.testing.assert_allclose(prediction,restored,rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(loss,restored_loss,rtol=1e-6,atol=1e-6)
            if len(model.weights)!=len(loaded.weights):raise ValueError('Reloaded weight count differs')
            for before,after in zip(model.weights,loaded.weights):np.testing.assert_array_equal(before.numpy(),after.numpy())
            if int(model.optimizer.iterations.numpy())!=0 or int(loaded.optimizer.iterations.numpy())!=0:
                raise ValueError('Preflight must not update model weights')
    if not np.isfinite(loss) or not np.isfinite(prediction).all():raise ValueError('Nonfinite synthetic forward/loss')
    report=dict(status='passed',synthetic_only=True,training_started=False,loss=contract,
        config_sha256=sha256_file(p['config']),assignments_sha256=sha256_file(p['splits']),
        source_assignments_sha256=sha256_file(source['splits']) if source else None,
        checkpoint_save_reload=True,all_weights_identical=True,
        max_prediction_absolute_difference=float(np.max(np.abs(prediction-restored))),
        synthetic_loss=loss,synthetic_reloaded_loss=restored_loss,optimizer_updates=0)
    _write(p['run']/f'metrics/{experiment}/preflight.json',report)
    return report


def require_preflight(run,experiment):
    from .unet_workflow import paths
    p=paths(run,experiment);path=p['run']/f'metrics/{experiment}/preflight.json'
    if not path.is_file():raise ValueError('Run the weighted checkpoint preflight before launching the full fit')
    report=json.loads(path.read_text());config=json.loads(p['config'].read_text())
    if (report.get('status')!='passed' or not report.get('checkpoint_save_reload')
        or report.get('config_sha256')!=sha256_file(p['config'])
        or report.get('assignments_sha256')!=sha256_file(p['splits'])
        or report.get('loss')!=loss_contract(config['settings'])):
        raise ValueError('Weighted preflight no longer matches this experiment; rerun preflight')
    return report
