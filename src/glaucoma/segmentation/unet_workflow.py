"""Independent U-Net experiment records, opt-in fitting/evaluation and Drive handoffs."""
import json
import hashlib
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd

from glaucoma.segmentation.rimone import DERIVED, SESSION as SESSION09, reference_vcdr
from glaucoma.segmentation.unet_data import (
    apply_exclusion_policy, inverse_classes, load_sample, split_training,
)
from glaucoma.utils.drive_handoff import remote_run_path, sha256_file

SESSION10 = 'sessions/10/session.json'


def paths(run, experiment='unet_v1'):
    run = Path(run).resolve()
    remote_run_path('gdrive:artifacts/runs', experiment)
    return dict(run=run, config=run/f'environment/{experiment}/config.json',
                splits=run/f'manifests/{experiment}/assignments.csv',
                excluded=run/f'manifests/{experiment}/excluded.csv',
                transforms=run/f'manifests/{experiment}/transforms.csv',
                checkpoints=run/f'checkpoints/segmentation/{experiment}',
                history=run/f'histories/{experiment}/history.json',
                epochs=run/f'histories/{experiment}/epochs.csv',
                state=run/f'metrics/{experiment}/training.json',
                test=run/f'metrics/{experiment}/test.json',
                per_image=run/f'metrics/{experiment}/test_per_image.csv')


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def prepare_experiment(run, settings, *, accept_exclusions=False, experiment='unet_v1', patients=None, patients_verified=False, assignments_source=None):
    from .unet_preflight import loss_contract,source_records,normalize_loss_settings
    settings=normalize_loss_settings(settings)
    contract=loss_contract(settings)
    weighted=contract['mode']=='cup_weighted_ce'
    if weighted and experiment=='unet_v1':
        raise ValueError('Use a new experiment name for weighted loss; preserve unet_v1')
    if not weighted and assignments_source is not None:
        raise ValueError('Assignment-source mode is reserved for the explicit weighted experiment')
    size = settings['input_size']
    if len(size) != 2 or any(type(n) is not int or n < 8 or n % 8 for n in size):
        raise ValueError('Input dimensions must be integer multiples of eight')
    for key in ('base_filters', 'batch_size', 'epochs', 'smoke_epochs'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not np.isfinite(settings['learning_rate']) or settings['learning_rate'] <= 0:
        raise ValueError('Positive finite learning rate required')
    augmentation = settings['augmentation']
    if not 0 <= augmentation['flip_probability'] <= 1 or not 0 <= augmentation['rotation_degrees'] <= 180:
        raise ValueError('Invalid paired augmentation settings')
    p = paths(run, experiment)
    session = json.loads((p['run']/SESSION09).read_text())
    if session.get('transfer') != 'verified' or session.get('notebook') != '09':
        raise ValueError('Restore and verify session 09 first')
    for relative in DERIVED:
        if sha256_file(p['run']/relative) != session['artifacts'][relative]:
            raise ValueError(f'Original Notebook 09 artifact changed: {relative}')
    manifest = pd.read_csv(p['run']/DERIVED[0], keep_default_na=False)
    manifest['reference_vcdr'] = pd.to_numeric(manifest['reference_vcdr'], errors='coerce')
    summary = json.loads((p['run']/DERIVED[1]).read_text())
    valid, excluded = apply_exclusion_policy(manifest, summary, accept=accept_exclusions)
    source_info=None
    if assignments_source is not None:
        if patients is not None:raise ValueError('Reuse frozen source assignments; do not supply a new patient split')
        source,source_config,assignments=source_records(run,assignments_source)
        from .segformer_data import validate_assignments
        validate_assignments(assignments,valid)
        if (source_config['source_session09_sha256']!=sha256_file(p['run']/SESSION09)
            or settings['seed']!=source_config['settings']['seed']
            or settings['validation_fraction']!=source_config['settings']['validation_fraction']):
            raise ValueError('Weighted U-Net source session/seed/split settings differ from SegFormer')
        source_info=dict(experiment=assignments_source,config_sha256=sha256_file(source['config']),
                         assignments_sha256=sha256_file(source['splits']))
        text=source['splits'].read_text()
    else:
        assignments = split_training(valid, settings['validation_fraction'], settings['seed'], patients, patients_verified)
        text = assignments.to_csv(index=False)
    assignment_bytes=source['splits'].read_bytes() if assignments_source is not None else text.encode()
    excluded_text = excluded.to_csv(index=False)
    config = dict(assignments_sha256=hashlib.sha256(assignment_bytes).hexdigest(),
                  exclusions_sha256=hashlib.sha256(excluded_text.encode()).hexdigest(),
                  schema=1, experiment=experiment, run_name=p['run'].name, settings=settings,
                  source_session09_sha256=sha256_file(p['run']/SESSION09),
                  source_manifest_sha256=sha256_file(p['run']/DERIVED[0]),
                  exclusion_policy='exclude exactly five predefined strict-containment failures; do not repair references',
                  grouping='verified_patient' if patients is not None else 'image_level_unverified_patients',
                  classes={'background':0, 'optic_rim':1, 'cup':2},
                  selection='max val_mean_disc_cup_dice, first maximum; network coordinates',
                  prediction='argmax, full disc = rim OR cup; no threshold tuning',
                  official_test_coverage={'included':173, 'official':174, 'excluded':1})
    if weighted:config['loss']=contract
    if source_info is not None:config['assignment_source']=source_info
    if p['config'].exists():
        previous=json.loads(p['config'].read_text())
        comparable=dict(previous,settings=normalize_loss_settings(previous['settings']))
        if (comparable != config or not p['splits'].is_file() or p['splits'].read_bytes() != assignment_bytes
            or not p['excluded'].is_file() or p['excluded'].read_text() != excluded_text):
            raise ValueError('Existing experiment config/splits differ; use a new experiment name, never overwrite')
        return assignments,previous  # Never rewrite legacy settings or invalidate checkpoint hashes.
    else:
        if p['splits'].exists() or p['checkpoints'].exists():
            raise ValueError('Unrecorded existing artifacts; choose a new experiment name')
        p['splits'].parent.mkdir(parents=True, exist_ok=True)
        p['splits'].write_bytes(assignment_bytes)
        p['excluded'].write_text(excluded_text)
        _write(p['config'], config)
    return assignments, config


def _verify_records(p):
    config = json.loads(p['config'].read_text())
    from .unet_preflight import loss_contract
    contract=loss_contract(config['settings'])
    if config.get('loss') is not None and config['loss']!=contract:
        raise ValueError('Saved loss metadata differs from experiment settings')
    frame = pd.read_csv(p['splits'], keep_default_na=False)
    if sha256_file(p['splits']) != config['assignments_sha256']:
        raise ValueError('Frozen training/validation/test assignments changed')
    if sha256_file(p['excluded']) != config['exclusions_sha256']:
        raise ValueError('Frozen exclusion log changed')
    if sha256_file(p['run']/SESSION09) != config['source_session09_sha256']:
        raise ValueError('Source Notebook 09 session provenance changed')
    source = json.loads((p['run']/SESSION09).read_text())
    if any(sha256_file(p['run']/relative) != source['artifacts'][relative] for relative in DERIVED):
        raise ValueError('Source Notebook 09 declared artifact provenance changed')
    if sha256_file(p['run']/DERIVED[0]) != config['source_manifest_sha256']:
        raise ValueError('Original manifest no longer matches experiment provenance')
    if config.get('assignment_source'):
        from .unet_preflight import verify_assignment_source
        verify_assignment_source(p['run'],config)
    return config, frame


def train_experiment(run, image_root, mask_root, *, experiment='unet_v1', smoke=False, smoke_count=6):
    """Full and smoke outputs never share paths; existing fitting artifacts are refused."""
    import tensorflow as tf
    from glaucoma.segmentation.unet import make_dataset
    from .unet_preflight import build_for_settings,loss_contract,require_preflight
    p = paths(run, experiment)
    config, frame = _verify_records(p)
    settings = config['settings']
    contract=loss_contract(settings)
    if contract['mode']=='cup_weighted_ce' and config.get('assignment_source') and not smoke:
        require_preflight(run,experiment)
    if smoke:
        if not 4 <= smoke_count <= 8:
            raise ValueError('Smoke test uses 4–8 valid training images')
        p = paths(run, experiment+'_smoke')
        frame = frame.loc[frame.split.eq('train')].sample(n=smoke_count, random_state=settings['seed']).copy()
    if p['checkpoints'].exists() or p['state'].exists() or p['history'].exists():
        raise FileExistsError('Training artifacts already exist; load them or choose a new experiment name. No overwrite/resume is implicit.')
    p['checkpoints'].mkdir(parents=True)
    p['epochs'].parent.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(config_sha256=sha256_file(paths(run, experiment)['config']),
                       assignments_sha256=sha256_file(paths(run, experiment)['splits']), smoke=smoke,
                       tensorflow_version=tf.__version__, keras_version=getattr(tf.keras, '__version__', 'unknown'))
    if contract['mode']=='cup_weighted_ce':fingerprint['loss']=contract
    _write(p['state'], dict(status='started', **fingerprint))
    tf.keras.utils.set_random_seed(settings['seed'])
    tf.config.experimental.enable_op_determinism()
    transforms=[]
    for row in frame.loc[frame.split.ne('test')].to_dict('records'):
        _, _, transform, _ = load_sample(row, image_root, mask_root, settings['input_size'])
        transforms.append(dict(image_id=row['image_id'], split=row['split'], **transform))
    p['transforms'].parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(transforms).to_csv(p['transforms'], index=False)
    model = build_for_settings(settings)
    model.summary()
    training = make_dataset(frame, image_root, mask_root, settings, 'train', augment=not smoke)
    callbacks = [tf.keras.callbacks.CSVLogger(str(p['epochs']))]
    if smoke:
        # Deliberately overfit the selected training examples; no validation/test access.
        epochs, validation = settings['smoke_epochs'], None
    else:
        epochs = settings['epochs']
        validation = make_dataset(frame, image_root, mask_root, settings, 'validation', augment=False)
        callbacks += [
            tf.keras.callbacks.ModelCheckpoint(str(p['checkpoints']/'best.keras'), monitor='val_mean_disc_cup_dice', mode='max', save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor='val_mean_disc_cup_dice', mode='max', patience=settings['patience'], restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_mean_disc_cup_dice', mode='max', factor=0.5, patience=3, min_lr=1e-6)]
    try:
        history = model.fit(training, validation_data=validation, epochs=epochs, callbacks=callbacks, shuffle=False, verbose=2).history
        history = {key:[float(value) for value in values] for key,values in history.items()}
        _write(p['history'], history)
        if smoke:
            measured = model.evaluate(make_dataset(frame, image_root, mask_root, settings, 'train', augment=False),
                                      return_dict=True, verbose=0)
            score = float(measured['mean_disc_cup_dice'])
            model.save(p['checkpoints']/'smoke.keras')
            state = dict(status='smoke_complete', image_ids=frame.image_id.tolist(),
                         training_mean_disc_cup_dice=score,
                         overfit_target=settings['smoke_dice_target'],
                         overfit_target_met=score >= settings['smoke_dice_target'], **fingerprint)
        else:
            values = history['val_mean_disc_cup_dice']
            if not np.isfinite(values).all() or not (p['checkpoints']/'best.keras').is_file():
                raise ValueError('No finite verified validation selection')
            state = dict(status='complete', best_epoch=int(np.argmax(values))+1,
                         best_validation_mean_disc_cup_dice=max(values), completed_epochs=len(values),
                         best_sha256=sha256_file(p['checkpoints']/'best.keras'), **fingerprint)
        _write(p['state'], state)
    except Exception:
        _write(p['state'], dict(status='failed', **fingerprint))
        raise
    return state


def load_best(run, experiment='unet_v1'):
    import tensorflow as tf
    from glaucoma.segmentation import unet  # register custom serializable functions
    p = paths(run, experiment)
    config, frame = _verify_records(p)
    state = json.loads(p['state'].read_text())
    if (state.get('status') != 'complete' or state.get('smoke')
        or state.get('best_sha256') != sha256_file(p['checkpoints']/'best.keras')
        or state.get('config_sha256') != sha256_file(p['config'])
        or state.get('assignments_sha256') != sha256_file(p['splits'])):
        raise ValueError('Training selection/config/splits/checkpoint provenance mismatch')
    from .unet_preflight import loss_contract
    contract=loss_contract(config['settings'])
    weighted=contract['mode']=='cup_weighted_ce'
    if weighted:
        from .unet_preflight import check_model_loss
        from .unet_debug_losses import WeightedSparseCE  # register for compiled reload
    model = tf.keras.models.load_model(p['checkpoints']/'best.keras', compile=weighted)
    if weighted:check_model_loss(model,contract)
    if (model.input_shape[1:] != (*config['settings']['input_size'], 3)
        or model.output_shape[1:] != (*config['settings']['input_size'], 3)
        or model.name != 'rimone_small_unet'):
        raise ValueError('Checkpoint architecture/input shape mismatch')
    return model, config, frame


def score_prediction(reference, prediction):
    """Per-image original-coordinate metrics; empty predictions are explicit."""
    result = {}
    for name, truth, predicted in (('disc', reference>0, prediction>0), ('cup', reference==2, prediction==2)):
        denominator = int(truth.sum() + predicted.sum())
        result[name+'_dice'] = float(2 * np.count_nonzero(truth & predicted) / denominator) if denominator else None
        result['empty_'+name] = not bool(predicted.any())
    reference_ratio, _, _ = reference_vcdr((reference>0).astype(np.uint8), (reference==2).astype(np.uint8))
    try:
        predicted_ratio, _, _ = reference_vcdr((prediction>0).astype(np.uint8), (prediction==2).astype(np.uint8))
        result.update(reference_vcdr=reference_ratio, predicted_vcdr=predicted_ratio,
                      vcdr_absolute_error=abs(reference_ratio-predicted_ratio), unusable_vcdr=False)
    except ValueError:
        result.update(reference_vcdr=reference_ratio, predicted_vcdr=None, vcdr_absolute_error=None, unusable_vcdr=True)
    return result


def evaluate_test(run, image_root, mask_root, *, experiment='unet_v1'):
    p = paths(run, experiment)
    if p['test'].exists() or p['per_image'].exists():
        raise FileExistsError('Final test already evaluated or partially recorded; preserve existing records, do not tune against test')
    model, config, frame = load_best(run, experiment)
    test = frame.loc[frame.split.eq('test')].sort_values('image_id')
    if len(test) != 173:
        raise ValueError('Expected final coverage of 173 / 174 official test images')
    records=[]
    for row in test.to_dict('records'):
        image, _, transform, reference = load_sample(row, image_root, mask_root, config['settings']['input_size'])
        prediction = np.argmax(model(image[None], training=False).numpy()[0], axis=-1).astype(np.uint8)
        prediction = inverse_classes(prediction, transform)
        records.append(dict(image_id=row['image_id'], **score_prediction(reference, prediction), **transform))
    metrics = pd.DataFrame(records)
    usable = metrics.loc[~metrics.unusable_vcdr, 'vcdr_absolute_error']
    result = dict(coverage=config['official_test_coverage'], evaluated=len(test),
                  disc_dice_mean=float(metrics.disc_dice.mean()), cup_dice_mean=float(metrics.cup_dice.mean()),
                  vcdr_mae=float(usable.mean()) if len(usable) else None, vcdr_mae_denominator=len(usable),
                  no_usable_vcdr=int(metrics.unusable_vcdr.sum()),
                  empty_disc_predictions=int(metrics.empty_disc.sum()), empty_cup_predictions=int(metrics.empty_cup.sum()),
                  coordinate_space='original image, padding reversed, nearest-neighbor class restoration',
                  best_sha256=sha256_file(p['checkpoints']/'best.keras'))
    p['per_image'].parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(p['per_image'], index=False)
    result['per_image_sha256'] = sha256_file(p['per_image'])
    _write(p['test'], result)
    return result


def show_predictions(run, image_root, mask_root, *, experiment='unet_v1', smoke=False, test=False, count=3):
    import tensorflow as tf
    import matplotlib.pyplot as plt
    from glaucoma.segmentation import unet
    p = paths(run, experiment)
    config, frame = _verify_records(p)
    if smoke:
        sp = paths(run, experiment+'_smoke')
        state = json.loads(sp['state'].read_text())
        frame = frame.loc[frame.image_id.isin(state['image_ids'])]
        model = tf.keras.models.load_model(sp['checkpoints']/'smoke.keras', compile=False)
    else:
        if test and not p['test'].is_file():
            raise ValueError('Test overlays are post-hoc only; run final evaluation first')
        model, _, _ = load_best(run, experiment)
        frame = frame.loc[frame.split.eq('test' if test else 'validation')]
    selected = frame.sort_values('image_id').head(count)
    figure, axes = plt.subplots(len(selected), 2, figsize=(10, 4*len(selected)), squeeze=False)
    for pair, row in zip(axes, selected.to_dict('records')):
        image, _, transform, reference = load_sample(row, image_root, mask_root, config['settings']['input_size'])
        prediction = inverse_classes(np.argmax(model(image[None], training=False).numpy()[0], axis=-1).astype(np.uint8), transform)
        original = cv2.cvtColor(cv2.imread(str(Path(image_root)/row['image_path'])), cv2.COLOR_BGR2RGB)
        for axis, labels, title in zip(pair, (reference, prediction), ('Reference', 'Prediction')):
            axis.imshow(original)
            for mask, color in ((labels>0, 'lime'), (labels==2, 'cyan')):
                if mask.any() and not mask.all(): axis.contour(mask, levels=[0.5], colors=[color], linewidths=1)
            axis.set_title(f'{row["image_id"]}: {title}'); axis.axis('off')
    figure.tight_layout()
    return figure


def _allowed_files(p):
    return [p[key] for key in ('config', 'splits', 'excluded', 'transforms', 'history', 'epochs', 'state', 'test', 'per_image')] + [p['checkpoints']/'best.keras',p['run']/f'metrics/{p["config"].parent.name}/preflight.json']


def _session_relative(experiment,weighted=False):
    scoped=weighted or experiment.startswith(('unet_cup_weighted_','unet_weighted_ce_'))
    return f'sessions/10/{experiment}/session.json' if scoped else SESSION10


def _protect_remote_completion(p, transport, remote, experiment, status, index):
    settings=json.loads(p['config'].read_text())['settings']
    session_relative=_session_relative(experiment,settings.get('loss_mode','baseline')=='cup_weighted_ce')
    with tempfile.TemporaryDirectory(prefix='unet-existing-') as temporary:
        staged = Path(temporary)
        transport.copy(remote, staged, [session_relative], 'check existing Notebook 10 handoff')
        if not (staged/session_relative).is_file():
            return
        transport.check(remote, staged, [session_relative], 'verify existing Notebook 10 handoff')
        previous = json.loads((staged/session_relative).read_text())
    if previous.get('notebook') != '10' or previous.get('transfer') != 'verified':
        raise ValueError('Unexpected existing remote Notebook 10 session; preserve it for review')
    if previous.get('experiment') == experiment and previous.get('stage_status') in {'trained', 'test_evaluated'}:
        downgrade = status not in {'trained', 'test_evaluated'} or (previous['stage_status']=='test_evaluated' and status!='test_evaluated')
        changed = any(index.get(relative) != digest for relative,digest in previous['artifacts'].items())
        if downgrade or changed:
            raise ValueError('Protecting completed remote experiment: restore its files or choose a new experiment name; no remote artifacts changed')


def publish_experiment(run, transport, *, experiment='unet_v1', drive_root='gdrive:artifacts/runs'):
    """Only fixed training/derived files, never images, reference PNGs or smoke files."""
    p = paths(run, experiment)
    config,_=_verify_records(p)
    session_relative=_session_relative(experiment,config['settings'].get('loss_mode','baseline')=='cup_weighted_ce')
    status = 'prepared'
    if p['state'].is_file():
        state = json.loads(p['state'].read_text())
        status = 'training_incomplete'
        if state.get('status') == 'complete':
            if (state.get('smoke') or state.get('best_sha256') != sha256_file(p['checkpoints']/'best.keras')
                or state.get('config_sha256') != sha256_file(p['config'])
                or state.get('assignments_sha256') != sha256_file(p['splits'])):
                raise ValueError('Training record differs from model/config/splits')
            for key in ('history', 'epochs', 'transforms'):
                if not p[key].is_file(): raise FileNotFoundError(f'Missing training artifact: {p[key]}')
            status = 'trained'
    if p['test'].is_file():
        report = json.loads(p['test'].read_text())
        if (status != 'trained' or report['best_sha256'] != sha256_file(p['checkpoints']/'best.keras')
            or report['per_image_sha256'] != sha256_file(p['per_image'])):
            raise ValueError('Final test provenance differs from selected checkpoint/results')
        status = 'test_evaluated'
    files = [p['run']/relative for relative in DERIVED] + [path for path in _allowed_files(p) if path.is_file()]
    index = {}
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(p['run']):
            raise ValueError('Artifact escapes run directory')
        index[path.relative_to(p['run']).as_posix()] = sha256_file(path)
    payload = dict(schema=1, notebook='10', predecessor='09', run_name=p['run'].name, experiment=experiment,
                   stage_status=status, transfer='pending', artifacts=index,
                   source_session09_sha256=sha256_file(p['run']/SESSION09),
                   training_attempted=p['state'].is_file(), training_completed=status in {'trained','test_evaluated'},
                   test_evaluated=status=='test_evaluated')
    remote = remote_run_path(drive_root, p['run'].name)
    _protect_remote_completion(p, transport, remote, experiment, status, index)
    own = p['run']/session_relative
    _write(own, payload)
    transport.copy(p['run'], remote, index, 'upload U-Net artifacts')
    transport.check(p['run'], remote, index, 'verify U-Net artifacts')
    if any(sha256_file(p['run']/relative) != digest for relative,digest in index.items()):
        raise ValueError('Local U-Net artifacts changed during transfer; session not published')
    payload['transfer'] = 'verified'
    _write(own, payload)
    transport.copy(p['run'], remote, [session_relative], 'publish Notebook 10 session')
    transport.check(p['run'], remote, [session_relative], 'verify Notebook 10 session')
    with tempfile.TemporaryDirectory(prefix='unet-session-check-') as temporary:
        transport.copy(remote, temporary, [session_relative], 'read back Notebook 10 session')
        if (Path(temporary)/session_relative).read_bytes() != own.read_bytes():
            raise ValueError('Notebook 10 remote JSON differs; success not verified')
    print(f'Verified U-Net handoff: {remote}/{session_relative}; stage_status={status}')
    return payload


def restore_experiment(run, transport, *, experiment='unet_v1', drive_root='gdrive:artifacts/runs'):
    """Explicit optional own-run recovery for fresh evaluation kernels; no fitting."""
    p = paths(run, experiment)
    session_relative=f'sessions/10/{experiment}/session.json' if experiment!='unet_v1' else SESSION10
    remote = remote_run_path(drive_root, p['run'].name)
    allowed = {path.relative_to(p['run']).as_posix() for path in _allowed_files(p)} | set(DERIVED)
    with tempfile.TemporaryDirectory(prefix='unet-restore-') as temporary:
        staged = Path(temporary)
        transport.copy(remote, staged, [session_relative], 'restore Notebook 10 session')
        if not (staged/session_relative).is_file() and session_relative!=SESSION10:
            session_relative=SESSION10
            transport.copy(remote,staged,[session_relative],'restore legacy Notebook 10 session')
        if not (staged/session_relative).is_file():
            raise FileNotFoundError(f'Missing saved training handoff: {remote}/{session_relative}')
        transport.check(remote, staged, [session_relative], 'verify Notebook 10 session')
        payload = json.loads((staged/session_relative).read_text())
        required = {p[key].relative_to(p['run']).as_posix() for key in ('config','splits','excluded')} | set(DERIVED)
        if (payload.get('notebook') != '10' or payload.get('run_name') != p['run'].name
            or payload.get('experiment') != experiment or payload.get('transfer') != 'verified'
            or not required <= set(payload.get('artifacts', {})) <= allowed
            or payload.get('source_session09_sha256') != sha256_file(p['run']/SESSION09)):
            raise ValueError('Unexpected Notebook 10 identity/experiment/09 provenance/artifact paths')
        index = payload['artifacts']
        transport.copy(remote, staged, index, 'restore U-Net artifacts')
        transport.check(remote, staged, index, 'verify restored U-Net artifacts')
        for relative,digest in index.items():
            destination = p['run']/relative
            if not destination.resolve().is_relative_to(p['run']) or destination.is_symlink():
                raise ValueError(f'Unsafe restored artifact: {relative}')
            if sha256_file(staged/relative) != digest:
                raise ValueError(f'Restored U-Net file hash mismatch: {relative}')
            if destination.exists() and destination.read_bytes() != (staged/relative).read_bytes():
                raise ValueError(f'Existing local U-Net artifact differs: {relative}; choose fresh staging')
        for relative in (*index, session_relative):
            destination = p['run']/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((staged/relative).read_bytes())
    _verify_records(p)
    return payload
