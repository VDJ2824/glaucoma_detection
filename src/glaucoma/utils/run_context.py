"""Runtime path bindings preserve canonical manifests and training provenance."""
import copy
from pathlib import Path


def physical_root(cfg):
    return cfg.get('_runtime', {}).get('image_root') or cfg.get('baseline', {}).get('flat_image_root')


def translate(value, cfg, reverse=False):
    bindings = cfg.get('_runtime', {}).get('bindings', [])
    pairs = [(new, old) if reverse else (old, new) for old, new in bindings]
    if isinstance(value, dict):
        return {k: translate(v, cfg, reverse) for k, v in value.items()}
    if isinstance(value, list):
        return [translate(v, cfg, reverse) for v in value]
    if isinstance(value, str) and value.startswith('/'):
        for old, new in sorted(pairs, key=lambda pair: len(pair[0]), reverse=True):
            if value == old or value.startswith(old.rstrip('/')+'/'):
                return new.rstrip('/')+value[len(old):]
    return value


def bind_session(original, run_root, image_root, manifest_path=None, *, bindings=None):
    cfg = copy.deepcopy(original)
    previous = cfg.pop('_runtime', {})
    canonical = previous.get('canonical_session', copy.deepcopy(cfg))
    root = Path(run_root).resolve()
    old = canonical['artifacts']['root']
    pairs = list(bindings or previous.get('bindings', []))
    pairs = [(a, b) for a, b in pairs if a != old]
    pairs.append((old, str(root)))
    if 'baseline' in canonical:
        pairs.append((canonical['checkpoints']['baselines'],str(root/'baselines')))
    cfg['_runtime'] = {**previous, 'canonical_session': canonical, 'run_root': str(root),
                       'image_root': str(Path(image_root).resolve()), 'bindings': [list(pair) for pair in pairs],
                       'managed': True}
    for section in ('artifacts', 'checkpoints'):
        cfg[section] = translate(canonical[section], cfg)
    cfg['metadata'] = translate(canonical['metadata'], cfg)
    cfg['metadata']['output'] = str(Path(manifest_path).resolve()) if manifest_path else cfg['metadata']['output']
    cfg['export'] = translate(canonical['export'], cfg)
    cfg['datasets'][cfg['datasets']['selected']]['root'] = str(Path(image_root).resolve())
    return cfg


def canonical_training_metadata(cfg, metadata):
    """Match pre-existing contracts even when current mounts differ."""
    if not cfg.get('_runtime'):
        return metadata
    import pandas as pd
    from glaucoma.data.adapters import COLUMNS
    frame = pd.read_csv(cfg['metadata']['output'], dtype=str, keep_default_na=False)
    frame = frame.loc[frame.split.isin(['train','validation']), COLUMNS].copy().reset_index(drop=True)
    frame['label'] = frame.label.astype(int)
    frame['patient_id'] = frame.patient_id.str.strip()
    frame['image_path'] = [str(Path(p).resolve()) for p in frame.image_path]
    return frame
