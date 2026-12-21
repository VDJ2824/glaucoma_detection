"""Frozen RIM-ONE reference policy, independent splits and paired geometry."""
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from glaucoma.segmentation.rimone import DERIVED, SESSION, binary_mask, reference_vcdr, resolve_input_roots, resolve_layout
from glaucoma.utils.drive_handoff import remote_run_path, sha256_file

EXCLUSIONS = {'r2_Im347': 'train', 'r2_Im357': 'train', 'r2_Im422': 'train',
              'r2_Im427': 'train', 'r2_Im319': 'test'}
REASON = 'cup is not contained in full disc'


def restore_preparation(run, transport, drive_root='gdrive:artifacts/runs'):
    """Fetch only verified 09 JSON and its exact two declared derived artifacts."""
    run = Path(run).resolve()
    remote = remote_run_path(drive_root, run.name)
    with tempfile.TemporaryDirectory(prefix='rimone09-restore-') as temporary:
        staged = Path(temporary)
        transport.copy(remote, staged, [SESSION], 'restore Notebook 09 session')
        path = staged / SESSION
        if not path.is_file():
            raise FileNotFoundError(f'Notebook 09 must publish {remote}/{SESSION}')
        transport.check(remote, staged, [SESSION], 'verify Notebook 09 session')
        session = json.loads(path.read_text())
        if (session.get('notebook') != '09' or session.get('run_name') != run.name
            or session.get('transfer') != 'verified' or session.get('split_variant') != 'partitioned_by_hospital'
            or session.get('stage_status') not in {'prepared', 'needs_review'}
            or set(session.get('artifacts', {})) != set(DERIVED)):
            raise ValueError('Expected verified hospital-partition Notebook 09 handoff for this run')
        transport.copy(remote, staged, DERIVED, 'restore Notebook 09 declared tables')
        transport.check(remote, staged, DERIVED, 'verify Notebook 09 declared tables')
        for relative in DERIVED:
            if sha256_file(staged / relative) != session['artifacts'][relative]:
                raise ValueError(f'Notebook 09 recorded hash mismatch: {relative}')
        # Preflight every existing destination before writing anything.
        for relative in (*DERIVED, SESSION):
            destination = run / relative
            if destination.is_symlink() or not destination.resolve().is_relative_to(run):
                raise ValueError(f'Unsafe staging path: {relative}')
            if destination.exists() and destination.read_bytes() != (staged / relative).read_bytes():
                raise ValueError(f'Existing local artifact differs: {relative}; preserve it and choose fresh staging')
        for relative in (*DERIVED, SESSION):
            destination = run / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((staged / relative).read_bytes())
    return session


def apply_exclusion_policy(manifest, summary, *, accept=False):
    """The five known invalid references are excluded; unexpected changes stop."""
    if not accept:
        raise ValueError('Explicitly set ACCEPT_REFERENCE_EXCLUSIONS=True after reviewing the five exclusions')
    frame = manifest.copy()
    required = {'image_id', 'split', 'valid', 'errors', 'reference_vcdr', 'image_path', 'disc_mask_path', 'cup_mask_path'}
    if not required <= set(frame) or frame['image_id'].duplicated().any():
        raise ValueError('Missing columns or duplicate image IDs in original manifest')
    if not pd.api.types.is_bool_dtype(frame['valid']):
        raise ValueError('Manifest valid flags must be explicit booleans')
    if frame.groupby('split').size().to_dict() != {'train': 311, 'test': 174}:
        raise ValueError('Unexpected official coverage; expected 311 train and 174 test')
    excluded = frame.loc[~frame['valid']].copy()
    actual = dict(zip(excluded['image_id'], excluded['split']))
    if actual != EXCLUSIONS or not excluded['errors'].eq(REASON).all():
        raise ValueError('Unexpected exclusions; expected the five predefined cup-containment failures')
    if (summary.get('total'), summary.get('valid'), summary.get('invalid')) != (485, 480, 5):
        raise ValueError('Notebook 09 validation summary differs from the verified run')
    logged = {r['image_id']: (r['split'], r['errors']) for r in summary.get('invalid_cases', [])}
    if logged != {key: (split, REASON) for key, split in EXCLUSIONS.items()}:
        raise ValueError('Validation summary exclusions disagree with the original manifest')
    valid = frame.loc[frame['valid']].copy()
    if valid.groupby('split').size().to_dict() != {'train': 307, 'test': 173}:
        raise ValueError('Expected 307 valid official train and 173 valid official test references')
    if not np.isfinite(valid['reference_vcdr']).all() or not valid['reference_vcdr'].between(0, 1, inclusive='right').all():
        raise ValueError('Valid references require finite vCDR in (0, 1]')
    return valid, excluded


def split_training(valid, fraction=0.15, seed=42, patients=None, patients_verified=False):
    """Split official training IDs only; never infer patient identity or alter test."""
    if not 0 < fraction < 1:
        raise ValueError('Validation fraction must be in (0,1)')
    frame = valid.sort_values('image_id').copy().reset_index(drop=True)
    if frame['image_id'].duplicated().any() or not set(frame['split']) <= {'train', 'test'}:
        raise ValueError('Expected unique valid official train/test IDs')
    frame['official_split'] = frame['split']
    train = frame.loc[frame['split'].eq('train')]
    if patients is not None:
        if not patients_verified or not {'image_id', 'patient_id'} <= set(patients):
            raise ValueError('Patient grouping requires explicitly verified image-to-patient annotations')
        if patients.image_id.duplicated().any():
            raise ValueError('Ambiguous patient annotations')
        mapping = patients.set_index('image_id')['patient_id']
        groups = frame.image_id.map(mapping)
        if groups.isna().any() or groups.astype(str).str.strip().eq('').any():
            raise ValueError('Patient IDs must be available for every included image')
        frame['patient_id'] = groups.astype(str)
        if frame.groupby('patient_id')['split'].nunique().gt(1).any():
            raise ValueError('Verified patient overlaps official train and test; original splits are preserved')
        train = frame.loc[frame['split'].eq('train')]
        _, indices = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(train, groups=train.patient_id))
        validation_ids = train.iloc[indices].image_id
    else:
        _, validation_ids = train_test_split(train.image_id.to_numpy(), test_size=fraction, random_state=seed)
    frame.loc[frame.image_id.isin(validation_ids), 'split'] = 'validation'
    return frame.reset_index(drop=True)


def mask_classes(disc, cup):
    """0 background, 1 full disc minus cup, 2 cup; reject damaged references."""
    reference_vcdr(disc, cup)
    classes = np.zeros(disc.shape, np.uint8)
    classes[binary_mask(disc)] = 1
    classes[binary_mask(cup)] = 2
    return classes


def letterbox(image, classes, size=(512, 512)):
    if image.shape[:2] != classes.shape or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Original RGB image and mask dimensions must agree')
    h, w = classes.shape
    th, tw = map(int, size)
    if min(th, tw) < 1:
        raise ValueError('Positive input dimensions required')
    scale = min(th / h, tw / w)
    rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
    top, left = (th-rh)//2, (tw-rw)//2
    output = np.zeros((th, tw, 3), np.float32)
    targets = np.zeros((th, tw), np.uint8)
    output[top:top+rh, left:left+rw] = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR) / 255.0
    targets[top:top+rh, left:left+rw] = cv2.resize(classes, (rw, rh), interpolation=cv2.INTER_NEAREST)
    transform = dict(original_height=h, original_width=w, resized_height=rh, resized_width=rw,
                     pad_top=top, pad_left=left, target_height=th, target_width=tw)
    return output, targets, transform


def inverse_classes(classes, transform):
    t = transform
    if classes.shape != (t['target_height'], t['target_width']):
        raise ValueError('Prediction shape does not match recorded letterbox transform')
    cropped = classes[t['pad_top']:t['pad_top']+t['resized_height'], t['pad_left']:t['pad_left']+t['resized_width']]
    return cv2.resize(cropped.astype(np.uint8), (t['original_width'], t['original_height']), interpolation=cv2.INTER_NEAREST)


def augment_pair(image, classes, rng, flip_probability=0.5, rotation_degrees=10):
    if rng.random() < flip_probability:
        image, classes = image[:, ::-1].copy(), classes[:, ::-1].copy()
    angle = rng.uniform(-rotation_degrees, rotation_degrees)
    if angle:
        h, w = classes.shape
        matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
        image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        classes = cv2.warpAffine(classes, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return image, classes


def load_sample(row, image_root, mask_root, size):
    """Read one explicitly selected row; no directory scan or test-set traversal."""
    arrays = []
    for root, key in ((image_root, 'image_path'), (mask_root, 'disc_mask_path'), (mask_root, 'cup_mask_path')):
        path = (Path(root) / row[key]).resolve()
        if not path.is_relative_to(Path(root).resolve()):
            raise ValueError('Reference path escapes current dataset root')
        array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if array is None:
            raise ValueError(f'Unreadable reference: {row["image_id"]}/{key}')
        arrays.append(array)
    image, disc, cup = arrays
    ratio, _, _ = reference_vcdr(disc, cup)
    if not np.isclose(ratio, row['reference_vcdr'], rtol=0, atol=1e-9):
        raise ValueError(f'Reference vCDR differs from frozen manifest: {row["image_id"]}')
    classes = mask_classes(disc, cup)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected original three-channel fundus image')
    return (*letterbox(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), classes, size), classes)
