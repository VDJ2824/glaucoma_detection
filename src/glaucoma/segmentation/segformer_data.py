"""Verified Notebook 09 inputs and shared original-coordinate segmentation metrics."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .rimone import DERIVED, SESSION as SESSION09
from .unet_data import apply_exclusion_policy, load_sample, inverse_classes
from .unet_workflow import score_prediction
from glaucoma.utils.drive_handoff import sha256_file

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASSES = {'background': 0, 'optic_rim': 1, 'cup': 2}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def restore_frozen_source(run, transport, drive_root):
    """Restore ONLY Notebook 09's verified preparation session and declared metadata."""
    from .unet_data import restore_preparation
    return restore_preparation(run, transport, drive_root)


def preparation_source(run, image_root=None, mask_root=None, *, accept_exclusions=False, check_paths=True):
    """Verify 09 and the fixed reference policy; never depend on a model experiment."""
    run = Path(run).resolve()
    session_path = run/SESSION09
    session = json.loads(session_path.read_text())
    if (session.get('notebook') != '09' or session.get('run_name') != run.name
        or session.get('transfer') != 'verified'
        or session.get('split_variant') != 'partitioned_by_hospital'
        or session.get('stage_status') not in {'prepared','needs_review'}
        or set(session.get('artifacts', {})) != set(DERIVED)):
        raise ValueError('Restore the verified hospital-partition Notebook 09 preparation handoff')
    for relative in DERIVED:
        if sha256_file(run/relative) != session['artifacts'][relative]:
            raise ValueError(f'Notebook 09 source artifact changed: {relative}')
    manifest = pd.read_csv(run/DERIVED[0], keep_default_na=False)
    manifest['reference_vcdr'] = pd.to_numeric(manifest['reference_vcdr'], errors='coerce')
    valid, excluded = apply_exclusion_policy(
        manifest, json.loads((run/DERIVED[1]).read_text()), accept=accept_exclusions)
    if check_paths:
        for row in valid.to_dict('records'):
            for root, key in ((image_root,'image_path'),(mask_root,'disc_mask_path'),(mask_root,'cup_mask_path')):
                root = Path(root).resolve(); path = (root/row[key]).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise FileNotFoundError(f'Missing/unsafe current attachment path: {row["image_id"]}/{key}: {path}')
    fingerprints = {'session09': sha256_file(session_path),
                    'manifest': sha256_file(run/DERIVED[0]), 'validation': sha256_file(run/DERIVED[1])}
    return valid, excluded, fingerprints


def validate_assignments(frame, valid):
    """Check saved assignments against official 09 rows without regenerating a split."""
    required = {'image_id','split','official_split','image_path','disc_mask_path','cup_mask_path','reference_vcdr'}
    if (not required <= set(frame) or frame.image_id.duplicated().any()
        or set(frame.image_id) != set(valid.image_id)
        or set(frame.split) != {'train','validation','test'}):
        raise ValueError('Saved SegFormer IDs/splits differ from verified references')
    reference = valid.set_index('image_id')
    for row in frame.to_dict('records'):
        original = reference.loc[row['image_id']]
        if (row['official_split'] != original['split']
            or (row['split']=='test') != (original['split']=='test')
            or any(row[k] != original[k] for k in ('image_path','disc_mask_path','cup_mask_path'))
            or not np.isclose(row['reference_vcdr'], original['reference_vcdr'], rtol=0, atol=1e-9)):
            raise ValueError(f'Saved assignment/reference mismatch: {row["image_id"]}')
    counts = frame.split.value_counts().to_dict()
    if counts.get('test') != 173 or counts.get('train',0)+counts.get('validation',0) != 307:
        raise ValueError(f'Unexpected saved coverage: {counts}')
    return counts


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
