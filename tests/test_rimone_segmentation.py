"""Synthetic-only segmentation protocol, plus standalone notebook safety checks."""
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from glaucoma.segmentation.rimone import (
    DERIVED, SESSION, PairingError, binary_mask, pair_dataset, plot_examples,
    publish_preparation, reference_vcdr, resolve_input_roots, resolve_layout, save_preparation, validate_pairs,
)
from test_kaggle_session_chain import FakeDrive


@pytest.fixture
def dataset(tmp_path):
    images, masks = tmp_path / 'images', tmp_path / 'masks'
    masks.mkdir()
    disc = np.zeros((20, 30), np.uint8); disc[2:18, 4:25] = 255
    cup = np.zeros_like(disc); cup[6:14, 9:20] = 255
    for split, count in [('training_set', 6), ('test_set', 2)]:
        root = images / 'partitioned_by_hospital' / split / 'normal'; root.mkdir(parents=True)
        for i in range(count):
            name = f'{split}_{i}'
            assert cv2.imwrite(str(root / (name + '.png')), np.zeros((20, 30, 3), np.uint8))
            for kind, array in [('Disc', disc), ('Cup', cup)]:
                assert cv2.imwrite(str(masks / f'{name}-1-{kind}-T.png'), array)
    return images, masks, tmp_path / 'artifacts/runs/rimone_seg_v1'


def prepared(dataset):
    images, masks, run = dataset
    pairs, root, mask_root = pair_dataset(images, masks)
    return validate_pairs(pairs, root, mask_root), root, mask_root, run


@pytest.mark.parametrize('layout', ['rim-one-dl-research', 'datasets/owner/rim-one-dl-research/rim-one-dl-research'])
def test_named_kaggle_attachment_layouts(tmp_path, layout):
    root = tmp_path / layout
    (root / 'images').mkdir(parents=True)
    (root / 'annotations').mkdir()
    images, masks = resolve_input_roots(kaggle=True, input_root=tmp_path)
    assert images == root / 'images' and masks == root / 'annotations'


def test_kaggle_attachment_missing_ambiguous_and_explicit_override(tmp_path):
    with pytest.raises(ValueError, match='found 0'):
        resolve_input_roots(kaggle=True, input_root=tmp_path)
    for prefix in ('one', 'two'):
        root = tmp_path / prefix / 'rim-one-dl-research'
        (root / 'images').mkdir(parents=True)
        (root / 'annotations').mkdir()
    with pytest.raises(ValueError, match='found 2'):
        resolve_input_roots(kaggle=True, input_root=tmp_path)
    assert resolve_input_roots(root/'images', root/'annotations', kaggle=True, input_root=tmp_path) == (root/'images', root/'annotations')
    with pytest.raises(ValueError, match='must remain under'):
        resolve_input_roots('/outside/images', '/outside/masks', kaggle=True, input_root=tmp_path)
    with pytest.raises(ValueError, match='Local execution requires explicit'):
        resolve_input_roots()


def test_pairing_dimensions_vcdr_and_source_preservation(dataset):
    images, masks, _ = dataset
    before = {p: p.read_bytes() for root in (images, masks) for p in root.rglob('*.png')}
    frame, root, mask_root, run = prepared(dataset)
    assert len(frame) == 8 and frame['valid'].all()
    assert set(frame['reference_vcdr']) == {0.5}
    assert set(frame['disc_height']) == {16}
    assert set(frame['cup_height']) == {8}
    assert not any(Path(p).is_absolute() for col in ['image_path','disc_mask_path','cup_mask_path'] for p in frame[col])
    summary = save_preparation(frame, root, mask_root, run)
    assert summary['split_counts'] == {'train': 6, 'test': 2}
    assert all(p.read_bytes() == data for p, data in before.items())
    record = json.loads((run / SESSION).read_text())
    assert record['predecessor'] is None and record['training_performed'] is False
    with pytest.raises(ValueError, match='another split variant'):
        save_preparation(frame, root, mask_root, run, variant='partitioned_randomly')


@pytest.mark.parametrize('problem', ['missing', 'duplicate_mask', 'duplicate_image', 'unexpected_mask', 'orphan'])
def test_reject_ambiguous_pairings(dataset, problem):
    images, masks, _ = dataset
    if problem == 'missing':
        next(masks.glob('*Cup*')).unlink()
    elif problem == 'duplicate_mask':
        (masks / 'extra').mkdir()
        p = next(masks.glob('*Disc*')); (masks / 'extra' / p.name).write_bytes(p.read_bytes())
    elif problem == 'duplicate_image':
        p = next(images.rglob('*.png'))
        (images / 'partitioned_by_hospital/test_set/normal' / p.name).write_bytes(p.read_bytes())
    elif problem == 'unexpected_mask':
        (masks / 'unknown.png').write_bytes(b'bad')
    else:
        (masks / 'orphan-1-Cup-T.png').write_bytes(b'bad')
    with pytest.raises(PairingError) as error:
        pair_dataset(images, masks)
    assert error.value.issues


@pytest.mark.parametrize('problem', ['empty','encoding','dimension','containment','corrupt','rgb_mask'])
def test_reports_invalid_masks_without_repair(dataset, problem):
    images, masks, _ = dataset
    path = next(masks.glob('*Cup*'))
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if problem == 'empty': array[:] = 0
    if problem == 'encoding': array[0, 0] = 127
    if problem == 'dimension': array = array[:-1]
    if problem == 'containment': array[0, 0] = 255
    if problem == 'rgb_mask': array = np.stack([array] * 3, axis=-1)
    if problem == 'corrupt': path.write_bytes(b'invalid PNG')
    else: cv2.imwrite(str(path), array)
    original = path.read_bytes()
    frame, root, mask_root, run = prepared(dataset)
    assert (~frame['valid']).sum() == 1
    assert frame.loc[~frame['valid'], 'reference_vcdr'].isna().all()
    assert path.read_bytes() == original
    save_preparation(frame, root, mask_root, run)
    assert json.loads((run / SESSION).read_text())['stage_status'] == 'needs_review'


def test_binary_encodings_and_one_pixel_inclusive_height():
    a = np.zeros((3, 4), np.uint8); a[1, 1] = 1
    assert reference_vcdr(a, a) == (1.0, 1, 1)
    assert reference_vcdr(a * 255, a) == (1.0, 1, 1)
    with pytest.raises(ValueError, match='single-channel'):
        binary_mask(a.astype(float))
    with pytest.raises(ValueError, match='empty'):
        reference_vcdr(a, np.zeros_like(a))


def test_exact_variant_selection(dataset):
    images, masks, _ = dataset
    random = images / 'partitioned_randomly'; random.mkdir()
    root, _ = resolve_layout(images, masks)
    assert root.name == 'partitioned_by_hospital'
    with pytest.raises(FileNotFoundError, match='official split'):
        resolve_layout(images, masks, 'partitioned_randomly')
    extra = images / 'nested/partitioned_by_hospital'; extra.mkdir(parents=True)
    with pytest.raises(ValueError, match='found 2'):
        resolve_layout(images, masks)


def test_reproducible_training_panels(dataset):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame, root, masks, _ = prepared(dataset)
    first = plot_examples(frame, root, masks)
    second = plot_examples(frame, root, masks)
    assert [a.get_title() for a in first.axes] == [a.get_title() for a in second.axes]
    assert len(first.axes) == 5
    assert all('training_set' in a.get_title() for a in first.axes)
    plt.close('all')


def test_derived_only_publish_order_failure_retry(dataset, tmp_path):
    frame, root, masks, run = prepared(dataset)
    save_preparation(frame, root, masks, run)
    remote = FakeDrive(tmp_path / 'drive')
    remote.fail.add('verify RIM-ONE derived tables')
    with pytest.raises(Exception, match='synthetic network failure'):
        publish_preparation(run, remote)
    destination = remote.path('gdrive:artifacts/runs/rimone_seg_v1')
    assert not (destination / SESSION).exists()
    remote.fail.clear()
    publish_preparation(run, remote)
    assert {p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()} == set(DERIVED) | {SESSION}
    assert json.loads((destination / SESSION).read_text())['transfer'] == 'verified'
    publish_preparation(run, remote)
    assert (destination / SESSION).read_bytes() == (run / SESSION).read_bytes()


def test_saved_outputs_cannot_be_inside_original_data(dataset):
    frame, root, masks, _ = prepared(dataset)
    with pytest.raises(ValueError, match='outside'):
        save_preparation(frame, root, masks, root / 'derived')


def test_notebook_disabled_defaults_and_local_workflow(dataset, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    repo = Path(__file__).resolve().parents[1]
    notebook = json.loads((repo / 'notebooks/09_rimone_segmentation_data.ipynb').read_text())
    namespace = {}
    monkeypatch.chdir(repo)
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            assert cell['execution_count'] is None and not cell['outputs']
            ast.parse(''.join(cell['source']))
            exec(''.join(cell['source']), namespace)
    assert namespace['KAGGLE_RUN_NAME'] == 'rimone_seg_v1'
    assert not any(namespace[k] for k in ('RUN_PREPARATION', 'SAVE_DERIVED_OUTPUTS', 'SAVE_TO_DRIVE', 'SHOW_TRAINING_EXAMPLES'))
    images, masks, run = dataset
    namespace.update(RUN_PREPARATION=True, SAVE_DERIVED_OUTPUTS=True,
                     RIMONE_IMAGE_ROOT=str(images), RIMONE_MASK_ROOT=str(masks),
                     RUN_DIR=run, display=lambda *args: None)
    for cell in notebook['cells'][4:]:
        if cell['cell_type'] == 'code':
            exec(''.join(cell['source']), namespace)
    assert (run / SESSION).is_file()
    assert namespace['summary']['valid'] == 8
