"""Drive handoff ordering using ordinary files in a mocked private remote."""
import copy
import json
from pathlib import Path
import shutil
import pytest
from glaucoma.utils.drive_handoff import (
    DriveTransferError, start_notebook, session_relative, retry_handoff, DriveRun,
)
from glaucoma.utils.notebook_runtime import configure_workspace

ROOT = Path(__file__).resolve().parents[1]


class FakeDrive:
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True)
        self.calls = []; self.fail = set()
    def path(self, value):
        text = str(value)
        return self.root / text.split(':', 1)[1] if text.startswith('gdrive:') else Path(value)
    def list_training_files(self, remote):
        root=self.path(remote)
        return sorted(str(p.relative_to(root)) for folder in ('checkpoints','histories','metrics') for p in (root/folder).rglob('*') if p.is_file())
    def copy(self, source, destination, files, operation='copy'):
        files = list(files); self.calls.append((operation, files))
        if operation in self.fail:
            raise DriveTransferError(f'{operation}: synthetic network failure')
        for name in files:
            src, dst = self.path(source)/name, self.path(destination)/name
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
    def check(self, source, destination, files, operation='check'):
        files = list(files); self.calls.append((operation, files))
        if operation in self.fail:
            raise DriveTransferError(f'{operation}: synthetic network failure')
        for name in files:
            src, dst = self.path(source)/name, self.path(destination)/name
            if not src.is_file() or not dst.is_file() or src.read_bytes() != dst.read_bytes():
                raise DriveTransferError(f'{operation}: file missing or different: {name}')


@pytest.fixture
def drive_case(tmp_path, monkeypatch):
    images=tmp_path/'input/database'; images.mkdir(parents=True)
    transport=FakeDrive(tmp_path/'remote')
    # Keep test environment changes isolated, including initially absent keys.
    for key in ('PROJECT_REPO','GLAUCOMA_SESSION'):
        monkeypatch.setenv(key,'')
    def start(notebook, namespace=None, artifact_root=None):
        return start_notebook(notebook, namespace or {}, repo_dir=ROOT, dataset_root=images,
            run_name='acrima_chain_v1', artifact_root=artifact_root or tmp_path/'working', transport=transport)
    return start, transport, images


def test_00_fresh_and_exact_00_01_02_chain(drive_case):
    start, remote, _ = drive_case
    context=start('00')
    assert remote.calls==[] and 'drive_handoff' not in context.cfg
    context.finish({'cfg':context.cfg})
    original00=remote.path(context.remote+'/sessions/00/session.json').read_bytes()
    first=start('01')
    assert first.cfg['drive_handoff']['notebook']=='00'
    first.finish({'cfg':first.cfg})
    second=start('02')
    assert second.cfg['drive_handoff']['notebook']=='01'
    assert remote.path(context.remote+'/sessions/00/session.json').read_bytes()==original00
    # 00 always ignores even its own existing published config.
    fresh=start('00')
    assert 'drive_handoff' not in fresh.cfg


def test_01_requires_00_and_02_requires_01_even_if_00_available(drive_case):
    start, remote, _=drive_case
    with pytest.raises(DriveTransferError,match=r'gdrive:artifacts/runs/acrima_chain_v1/sessions/00/session.json; notebook 00'):
        start('01')
    first=start('00');first.finish({'cfg':first.cfg})
    with pytest.raises(DriveTransferError,match=r'sessions/01/session.json; notebook 01'):
        start('02')


@pytest.mark.parametrize('failure', ['upload artifacts', 'verify uploaded artifacts'])
def test_failed_artifact_transfer_does_not_publish_session_retry_reuses_local(drive_case,monkeypatch,failure):
    start, remote, _=drive_case
    first=start('00');first.finish({'cfg':first.cfg})
    second=start('01');second.finish({'cfg':second.cfg})
    context=start('02')
    frozen=Path(context.cfg['metadata']['output']);frozen.write_bytes(b'original frozen CSV bytes\r\n')
    context.evidence={'required':{'a'},'executed':{'a'},'failed':set()}
    remote.fail.add(failure)
    with pytest.raises(DriveTransferError,match=failure):
        context.finish({'cfg':context.cfg,'RUN_PREPARATION':True,'metadata':object()})
    assert not remote.path(context.remote+'/sessions/02/session.json').exists()
    pending=context.run/'sessions/02/session.json'
    assert json.loads(pending.read_text())['drive_handoff']['transfer']=='pending'
    from glaucoma.data import loading
    monkeypatch.setattr(loading,'prepare_dataset',lambda *a,**k:pytest.fail('Retry must not repeat preparation'))
    remote.fail.clear()
    result=retry_handoff('02',artifact_root=context.run.parent.parent,repo_dir=ROOT,transport=remote)
    assert result['drive_handoff']['transfer']=='verified'
    assert result['drive_handoff']['stage_status']=='complete'
    assert remote.path(context.remote+'/manifests/acrima_metadata.csv').read_bytes()==frozen.read_bytes()
    operations=[x[0] for x in remote.calls]
    assert operations.index('upload artifacts') < operations.index('publish session')


def test_skipped_work_and_scaffolds_are_not_marked_complete(drive_case):
    start, remote, _=drive_case
    context=start('00');context.finish({'cfg':context.cfg})
    context=start('01');context.finish({'cfg':context.cfg})
    context=start('02');result=context.finish({'cfg':context.cfg})
    assert result['drive_handoff']['stage_status']=='skipped'
    with pytest.raises(FileNotFoundError,match='Notebook 02'):
        start('03')
    # No scientific processing is implemented for 07/08; publish honest scaffolds.
    for nb in ('07','08'):
        later=DriveRun(nb,context.run_name,ROOT,copy.deepcopy(context.cfg),remote,context.remote)
        saved=later.finish({'cfg':later.cfg})
        assert saved['drive_handoff']['stage_status']=='scaffold'
        assert remote.path(later.remote+'/'+session_relative(nb)).is_file()


def test_restore_conflicts_and_missing_artifacts_do_not_overwrite(drive_case,tmp_path):
    start, remote, _=drive_case
    context=start('00')
    file=Path(context.cfg['artifacts']['environment'])/'tensorflow.json';file.write_text('{}')
    context.finish({'cfg':context.cfg})
    other=tmp_path/'fresh'
    conflict=other/'runs/acrima_chain_v1/environment/tensorflow.json';conflict.parent.mkdir(parents=True);conflict.write_text('local work')
    with pytest.raises(FileExistsError,match='Local artifact conflict'):
        start('01',artifact_root=other)
    assert conflict.read_text()=='local work'
    remote.path(context.remote+'/environment/tensorflow.json').unlink()
    with pytest.raises(DriveTransferError,match='verify restored run artifacts'):
        start('01',artifact_root=tmp_path/'another')


def test_session_publish_failure_can_retry_without_work(drive_case):
    start,remote,_=drive_case
    context=start('00');remote.fail.add('publish session')
    with pytest.raises(DriveTransferError,match='publish session'):
        context.finish({'cfg':context.cfg})
    assert (context.run/'sessions/00/session.json').is_file()
    remote.fail.clear()
    context.retry()
    assert remote.path(context.remote+'/sessions/00/session.json').is_file()


def test_03_keeps_prior_model_files_but_config_still_comes_from_02(drive_case,tmp_path):
    start,remote,_=drive_case
    context=start('00');context.finish({'cfg':context.cfg})
    context=start('01');context.finish({'cfg':context.cfg})
    context=start('02');Path(context.cfg['metadata']['output']).write_bytes(b'original CSV')
    context.evidence={'required':set(),'executed':set(),'failed':set()}
    context.finish({'cfg':context.cfg,'RUN_PREPARATION':True,'metadata':object()})
    older=remote.path(context.remote+'/checkpoints/core/mobilenet_v2/stage1/best.keras')
    older.parent.mkdir(parents=True,exist_ok=True);older.write_bytes(b'earlier model artifact')
    # This file is not in session 02, but is ordinary earlier work in this run.
    fresh=start('03',artifact_root=tmp_path/'new-training-runtime')
    assert fresh.cfg['drive_handoff']['notebook']=='02'
    assert (fresh.run/'checkpoints/core/mobilenet_v2/stage1/best.keras').read_bytes()==older.read_bytes()
    # Never promote the partial artifact to scientific training completion.
    result=fresh.finish({'cfg':fresh.cfg})
    assert result['drive_handoff']['stage_status']=='skipped'
