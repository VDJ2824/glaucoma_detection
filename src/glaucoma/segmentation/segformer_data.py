"""Frozen Notebook 09/10 inputs and shared original-coordinate segmentation metrics."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .rimone import DERIVED, SESSION as SESSION09
from .unet_data import apply_exclusion_policy, load_sample, inverse_classes
from .unet_workflow import paths as unet_paths, _verify_records, score_prediction
from glaucoma.utils.drive_handoff import remote_run_path, sha256_file, _restore

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASSES = {'background': 0, 'optic_rim': 1, 'cup': 2}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def restore_frozen_source(run, transport, drive_root, source_experiment='unet_v1'):
    """Restore 09, then only 10's verified config/assignments/exclusions, not U-Net weights."""
    import tempfile
    from .unet_data import restore_preparation
    restore_preparation(run, transport, drive_root)
    p = unet_paths(run, source_experiment)
    remote = remote_run_path(drive_root, p['run'].name)
    relative = 'sessions/10/session.json'
    with tempfile.TemporaryDirectory(prefix='segformer-source-') as temporary:
        staged = Path(temporary)
        transport.copy(remote, staged, [relative], 'restore Notebook 10 source session')
        if not (staged/relative).is_file():
            raise FileNotFoundError(f'Notebook 10 must publish {remote}/{relative}')
        transport.check(remote, staged, [relative], 'verify Notebook 10 source session')
        session = json.loads((staged/relative).read_text())
        required = [p[k].relative_to(p['run']).as_posix() for k in ('config','splits','excluded')]
        if (session.get('notebook') != '10' or session.get('experiment') != source_experiment
            or session.get('run_name') != p['run'].name or session.get('transfer') != 'verified'
            or session.get('source_session09_sha256') != sha256_file(p['run']/SESSION09)
            or not set(required) <= set(session.get('artifacts', {}))):
            raise ValueError('Notebook 10 source identity/provenance or frozen artifact index mismatch')
        _restore(transport, remote, p['run'], {r: session['artifacts'][r] for r in required})
        destination = p['run']/relative
        if destination.exists() and destination.read_bytes() != (staged/relative).read_bytes():
            raise ValueError('Existing Notebook 10 source session differs; choose fresh staging')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((staged/relative).read_bytes())
    return _verify_records(p)


def frozen_source(run, image_root, mask_root, source_experiment='unet_v1', *, accept_exclusions=False):
    """Validate original partition and references; inspect paths but never read test pixels."""
    p = unet_paths(run, source_experiment)
    config, frame = _verify_records(p)
    session = json.loads((p['run']/'sessions/10/session.json').read_text())
    if (session.get('notebook') != '10' or session.get('experiment') != source_experiment
        or session.get('run_name') != p['run'].name or session.get('transfer') != 'verified'
        or session.get('source_session09_sha256') != sha256_file(p['run']/SESSION09)):
        raise ValueError('Restore the verified Notebook 10 source handoff for this run')
    for key in ('config','splits','excluded'):
        relative = p[key].relative_to(p['run']).as_posix()
        if session['artifacts'].get(relative) != sha256_file(p[key]):
            raise ValueError(f'Notebook 10 source index mismatch: {relative}')
    manifest = pd.read_csv(p['run']/DERIVED[0], keep_default_na=False)
    manifest['reference_vcdr'] = pd.to_numeric(manifest['reference_vcdr'], errors='coerce')
    valid, _ = apply_exclusion_policy(
        manifest,
        json.loads((p['run']/DERIVED[1]).read_text()), accept=accept_exclusions)
    if (config['classes'] != CLASSES or frame.image_id.duplicated().any()
        or set(frame.image_id) != set(valid.image_id)
        or not set(frame.split) == {'train','validation','test'}):
        raise ValueError('Frozen source classes/IDs/splits differ from verified references')
    reference = valid.set_index('image_id')
    for row in frame.to_dict('records'):
        original = reference.loc[row['image_id']]
        if (row['official_split'] != original['split']
            or (row['split']=='test') != (original['split']=='test')
            or any(row[k] != original[k] for k in ('image_path','disc_mask_path','cup_mask_path'))
            or not np.isclose(row['reference_vcdr'], original['reference_vcdr'], rtol=0, atol=1e-9)):
            raise ValueError(f'Frozen assignment/reference mismatch: {row["image_id"]}')
        for root, key in ((image_root,'image_path'),(mask_root,'disc_mask_path'),(mask_root,'cup_mask_path')):
            root = Path(root).resolve(); path = (root/row[key]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise FileNotFoundError(f'Missing/unsafe current attachment path: {row["image_id"]}/{key}: {path}')
    counts = frame.split.value_counts().to_dict()
    if counts.get('test') != 173 or counts.get('train',0)+counts.get('validation',0) != 307:
        raise ValueError(f'Unexpected frozen coverage: {counts}')
    if 'patient_id' in frame and frame.groupby('patient_id').split.nunique().gt(1).any():
        raise ValueError('Verified patient crosses frozen splits')
    return config, frame


def normalize_rgb(image):
    """Shared loader already returns RGB [0,1]; never rescale or resize again."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3 or not np.isfinite(image).all() or image.min()<0 or image.max()>1:
        raise ValueError('Expected shared-loader RGB floats in [0,1] before normalization')
    return np.ascontiguousarray(((image-np.array(MEAN,np.float32))/np.array(STD,np.float32)).transpose(2,0,1))


def small_cup_cutoff(frame, image_root, mask_root, size, quantile=0.25):
    """Training-only 25th percentile of original cup/full-disc pixel area ratio."""
    rows = frame.loc[frame.split.eq('train')].sort_values('image_id')
    if rows.empty or not 0 < quantile < 1:
        raise ValueError('Nonempty TRAIN references and quantile in (0,1) required')
    ratios = []
    for row in rows.to_dict('records'):
        _, _, _, ref = load_sample(row,image_root,mask_root,size)
        ratios.append(float(np.count_nonzero(ref==2)/np.count_nonzero(ref>0)))
    return dict(definition='original cup/full-disc area ratio <= TRAIN quantile',
                quantile=quantile, cutoff=float(np.quantile(ratios,quantile)), training_count=len(rows))


def cleanup_classes(classes):
    """Optional fixed rule: largest disc, then largest cup inside that disc."""
    def largest(mask):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        return labels == (1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))) if count>1 else np.zeros(mask.shape,bool)
    disc=largest(classes>0); cup=largest((classes==2)&disc)
    result=np.zeros(classes.shape,np.uint8);result[disc]=1;result[cup]=2
    return result


def measure(reference, prediction, cutoff):
    result=score_prediction(reference,prediction)
    truth=reference==2;pred=prediction==2;intersection=int(np.count_nonzero(truth&pred))
    result.update(cup_precision=float(intersection/pred.sum()) if pred.any() else 0.0,
                  cup_recall=float(intersection/truth.sum()),
                  cup_area_ratio=float(pred.sum()/truth.sum()),
                  reference_cup_disc_area_ratio=float(truth.sum()/np.count_nonzero(reference>0)))
    result['small_cup']=result['reference_cup_disc_area_ratio']<=cutoff
    return result


def aggregate(records):
    def group(rows):
        usable=[r['vcdr_absolute_error'] for r in rows if r['vcdr_absolute_error'] is not None]
        return dict(count=len(rows), **{key:float(np.mean([r[key] for r in rows])) if rows else None
                    for key in ('disc_dice','cup_dice','cup_precision','cup_recall','cup_area_ratio')},
                    vcdr_mae=float(np.mean(usable)) if usable else None, vcdr_mae_denominator=len(usable),
                    unusable_vcdr=len(rows)-len(usable),empty_disc=sum(r['empty_disc'] for r in rows),
                    empty_cup=sum(r['empty_cup'] for r in rows))
    return dict(all=group(records),small_cup=group([r for r in records if r['small_cup']]))


def metric_table(summary,method='segformer'):
    """Small raw/cleaned and all/small-cup comparison without duplicating metric definitions."""
    rows=[]
    for variant in ('raw','cleaned'):
        if summary.get(variant):
            for group,values in summary[variant].items():
                rows.append(dict(method=method,prediction=variant,group=group,**values))
    return pd.DataFrame(rows)
