"""Read-only RIM-ONE DL pairing, reference-mask checks and ground-truth vCDR."""
import json
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np
import pandas as pd

from glaucoma.utils.drive_handoff import remote_run_path, sha256_file

VARIANTS = ('partitioned_by_hospital', 'partitioned_randomly')
DERIVED = ('manifests/rimone_segmentation.csv', 'metrics/rimone_segmentation_validation.json')
SESSION = 'sessions/09/session.json'  # independent experiment, not the 00–08 chain


class PairingError(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__('Invalid RIM-ONE pairing: ' + '; '.join(issues[:8]))


def resolve_input_roots(image_root=None, mask_root=None, *, kaggle=False, input_root='/kaggle/input'):
    """Resolve only the named research attachment; explicit roots take precedence."""
    if not kaggle:
        if image_root is None or mask_root is None:
            raise ValueError('Local execution requires explicit RIMONE_IMAGE_ROOT and RIMONE_MASK_ROOT.')
        return Path(image_root).expanduser().resolve(), Path(mask_root).expanduser().resolve()
    base = Path(input_root).resolve()
    if image_root is None or mask_root is None:
        matches = sorted(p for p in base.rglob('rim-one-dl-research')
                         if (p / 'images').is_dir() and (p / 'annotations').is_dir())
        if len(matches) != 1:
            raise ValueError(f'Expected one rim-one-dl-research attachment with images/ and annotations/ under {base}; found {len(matches)}. Set both explicit RIMONE roots to disambiguate.')
        image_root = matches[0] / 'images' if image_root is None else image_root
        mask_root = matches[0] / 'annotations' if mask_root is None else mask_root
    images, masks = (Path(p).expanduser().resolve() for p in (image_root, mask_root))
    if not all(p.is_relative_to(base) for p in (images, masks)):
        raise ValueError(f'Kaggle reference data must remain under {base}.')
    return images, masks


def resolve_layout(image_root, mask_root, variant='partitioned_by_hospital'):
    """Select exactly one official variant, accepting an extracted wrapper folder."""
    if variant not in VARIANTS:
        raise ValueError(f'Select one of {VARIANTS}')
    images, masks = (Path(p).expanduser().resolve() for p in (image_root, mask_root))
    for root in (images, masks):
        if not root.is_dir():
            raise FileNotFoundError(f'Extract and supply the existing dataset folder: {root}')
    candidates = [images] if images.name == variant else [p for p in images.rglob(variant) if p.is_dir()]
    if len(candidates) != 1:
        raise ValueError(f'Expected one {variant} directory under {images}; found {len(candidates)}. Set an explicit root.')
    selected = candidates[0]
    for split in ('training_set', 'test_set'):
        if not (selected / split).is_dir():
            raise FileNotFoundError(f'Missing official split directory: {selected / split}')
    return selected, masks


def pair_dataset(image_root, mask_root, variant='partitioned_by_hospital'):
    """Exact authors' PNG naming, no generated partitions or guessed annotations."""
    images, masks = resolve_layout(image_root, mask_root, variant)
    issues, pairs, mask_index, seen = [], [], {}, set()
    for path in sorted(masks.rglob('*')):
        if path.suffix.lower() != '.png' or '__MACOSX' in path.parts:
            continue
        match = re.fullmatch(r'(.+)-1-(Disc|Cup)-T', path.stem, re.I)
        if not match:
            issues.append(f'Unexpected mask filename: {path.relative_to(masks)}')
            continue
        key = (match[1].casefold(), match[2].lower())
        if key in mask_index:
            issues.append(f'Duplicate/ambiguous {key}: {mask_index[key]} and {path}')
        mask_index[key] = path
    for split_folder, split in (('training_set', 'train'), ('test_set', 'test')):
        found = 0
        for path in sorted((images / split_folder).rglob('*')):
            if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'} or '__MACOSX' in path.parts:
                continue
            found += 1
            image_id = path.stem
            if image_id.casefold() in seen:
                issues.append(f'Duplicate image ID across official splits: {image_id}')
            seen.add(image_id.casefold())
            row = dict(image_id=image_id, split=split, image_path=path.relative_to(images).as_posix())
            for kind in ('disc', 'cup'):
                mask = mask_index.get((image_id.casefold(), kind))
                if mask is None:
                    issues.append(f'Missing {kind} PNG for {image_id}')
                else:
                    row[kind + '_mask_path'] = mask.relative_to(masks).as_posix()
            pairs.append(row)
        if not found:
            issues.append(f'No images in {split_folder}')
    for image_id, kind in mask_index:
        if image_id not in seen:
            issues.append(f'Orphan {kind} mask for image ID {image_id}')
    if issues:
        raise PairingError(issues)
    return pd.DataFrame(pairs), images, masks


def _read(path):
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None:
        raise ValueError('unreadable or corrupt file')
    return array


def binary_mask(array):
    """Validate original single-channel 0/1 or 0/255 encoding; never threshold/resize."""
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError('expected uint8 single-channel mask')
    values = set(np.unique(array).tolist())
    if not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError(f'nonbinary encoding: {sorted(values)[:12]}')
    if not np.any(array):
        raise ValueError('empty mask')
    return array != 0


def reference_vcdr(disc, cup):
    """Inclusive vertical bounding-box heights in original image coordinates."""
    disc, cup = binary_mask(disc), binary_mask(cup)
    if disc.shape != cup.shape:
        raise ValueError('disc/cup dimension mismatch')
    if np.any(cup & ~disc):
        raise ValueError('cup is not contained in full disc')
    heights = [int(np.flatnonzero(mask.any(axis=1))[-1] - np.flatnonzero(mask.any(axis=1))[0] + 1)
               for mask in (disc, cup)]
    ratio = heights[1] / heights[0]
    if not np.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError('invalid vertical cup-to-disc ratio')
    return ratio, heights[0], heights[1]


def validate_pairs(pairs, image_root, mask_root):
    records = []
    for row in pairs.to_dict('records'):
        errors, loaded = [], {}
        for kind, root, key in (('image', image_root, 'image_path'), ('disc', mask_root, 'disc_mask_path'), ('cup', mask_root, 'cup_mask_path')):
            try:
                path = (Path(root) / row[key]).resolve()
                if not path.is_relative_to(Path(root).resolve()):
                    raise ValueError('path escapes dataset root')
                loaded[kind] = _read(path)
            except (ValueError, KeyError) as exc:
                errors.append(f'{kind}: {exc}')
        result = dict(row, reference_vcdr=None, disc_height=None, cup_height=None)
        for kind in ('disc', 'cup'):
            if kind in loaded:
                try:
                    binary_mask(loaded[kind])
                except ValueError as exc:
                    errors.append(f'{kind}: {exc}')
        if len(loaded) == 3:
            if loaded['image'].ndim != 3 or loaded['image'].shape[2] != 3:
                errors.append('expected three-channel fundus image')
            if any(loaded[k].shape[:2] != loaded['image'].shape[:2] for k in ('disc', 'cup')):
                errors.append('image/mask dimension mismatch')
            if not errors:
                try:
                    result['reference_vcdr'], result['disc_height'], result['cup_height'] = reference_vcdr(loaded['disc'], loaded['cup'])
                except ValueError as exc:
                    errors.append(str(exc))
        result.update(valid=not errors, errors='; '.join(errors))
        records.append(result)
    return pd.DataFrame(records)


def plot_examples(manifest, image_root, mask_root, seed=42, count=5):
    """Only valid training references; overlays are returned, never saved."""
    import matplotlib.pyplot as plt
    candidates = manifest[(manifest['split'] == 'train') & manifest['valid']].sort_values('image_id')
    if len(candidates) < count:
        raise ValueError(f'Need {count} valid training examples; found {len(candidates)}')
    sample = candidates.sample(n=count, random_state=seed)
    figure, axes = plt.subplots(1, count, figsize=(4 * count, 4), squeeze=False)
    for axis, row in zip(axes[0], sample.to_dict('records')):
        image = cv2.cvtColor(_read(Path(image_root) / row['image_path']), cv2.COLOR_BGR2RGB)
        axis.imshow(image)
        for key, color in (('disc_mask_path', 'lime'), ('cup_mask_path', 'cyan')):
            mask = binary_mask(_read(Path(mask_root) / row[key]))
            axis.contour(mask, levels=[0.5], colors=[color], linewidths=1)
        axis.set_title(f"{row['image_id']}\nvCDR={row['reference_vcdr']:.3f}")
        axis.axis('off')
    figure.suptitle('Training references: full disc = green; cup = cyan')
    figure.tight_layout()
    return figure


def save_preparation(manifest, image_root, mask_root, run, variant='partitioned_by_hospital', seed=42):
    """Only derived tables/configuration; invalid references remain explicitly flagged."""
    run = Path(run).expanduser().resolve()
    remote_run_path('gdrive:artifacts/runs', run.name)  # existing run-name validation
    if variant not in VARIANTS or set(manifest['split']) != {'train', 'test'}:
        raise ValueError('Expected one official variant with both train and test')
    for root in (image_root, mask_root):
        if run.is_relative_to(Path(root).resolve()):
            raise ValueError('Derived output must be outside image and mask roots')
    session_path = run / SESSION
    if session_path.is_file():
        previous = json.loads(session_path.read_text())
        if previous['split_variant'] != variant:
            raise ValueError('This run already uses another split variant; use a new run name')
    summary = dict(total=len(manifest), valid=int(manifest['valid'].sum()), invalid=int((~manifest['valid']).sum()),
                   split_counts=manifest['split'].value_counts().to_dict(), split_variant=variant,
                   invalid_cases=manifest.loc[~manifest['valid'], ['image_id', 'split', 'errors']].to_dict('records'))
    for relative in (*DERIVED, SESSION):
        (run / relative).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(run / DERIVED[0], index=False)
    (run / DERIVED[1]).write_text(json.dumps(summary, indent=2) + '\n')
    session = dict(notebook='09', experiment='rimone_segmentation_data', run_name=run.name,
                   predecessor=None, split_variant=variant, seed=seed, image_root=str(Path(image_root).resolve()),
                   mask_root=str(Path(mask_root).resolve()), stage_status='needs_review' if summary['invalid'] else 'prepared',
                   training_performed=False, vcdr_definition='inclusive vertical cup height / full disc height; original coordinates',
                   artifacts={p: sha256_file(run / p) for p in DERIVED}, transfer='local_only')
    session_path.write_text(json.dumps(session, indent=2) + '\n')
    return summary


def publish_preparation(run, transport, drive_root='gdrive:artifacts/runs'):
    """Retry-safe whitelist: tables first, verified standalone 09 session last."""
    run = Path(run).resolve()
    remote = remote_run_path(drive_root, run.name)
    session = json.loads((run / SESSION).read_text())
    if session.get('notebook') != '09' or session.get('run_name') != run.name or set(session['artifacts']) != set(DERIVED):
        raise ValueError('Expected standalone Notebook 09 derived-file handoff')
    for relative in DERIVED:
        if (run / relative).is_symlink() or sha256_file(run / relative) != session['artifacts'][relative]:
            raise ValueError(f'Derived file changed since preparation: {relative}')
    transport.copy(run, remote, DERIVED, 'upload RIM-ONE derived tables')
    transport.check(run, remote, DERIVED, 'verify RIM-ONE derived tables')
    for relative in DERIVED:
        if sha256_file(run / relative) != session['artifacts'][relative]:
            raise ValueError(f'Derived file changed during transfer: {relative}')
    session['transfer'] = 'verified'
    (run / SESSION).write_text(json.dumps(session, indent=2) + '\n')
    transport.copy(run, remote, [SESSION], 'publish RIM-ONE session')
    transport.check(run, remote, [SESSION], 'verify RIM-ONE session')
    with tempfile.TemporaryDirectory(prefix='rimone-verify-') as temporary:
        transport.copy(remote, temporary, [SESSION], 'read back RIM-ONE session')
        if (Path(temporary) / SESSION).read_bytes() != (run / SESSION).read_bytes():
            raise ValueError('Published RIM-ONE session differs; success not verified')
    print(f'Verified derived-only Drive handoff: {remote}/{SESSION}; stage_status={session["stage_status"]}')
    return remote
