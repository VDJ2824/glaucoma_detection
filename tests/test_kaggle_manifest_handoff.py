"""Frozen manifest restoration through Drive preserves the original CSV bytes."""
from pathlib import Path
import json
import pytest
from test_kaggle_session_chain import drive_case  # shared mocked transport fixture
from glaucoma.utils.drive_handoff import DriveTransferError


def test_02_manifest_staged_for_03_without_split_generation(drive_case,monkeypatch,tmp_path):
    start,remote,_=drive_case
    context=start('00');context.finish({'cfg':context.cfg})
    context=start('01');context.finish({'cfg':context.cfg})
    context=start('02')
    frozen=Path(context.cfg['metadata']['output'])
    content=b'image_id,image_path,dataset_name,patient_id,label,split\r\na,/original/a.jpg,acrima,,1,train\r\nb,/original/b.jpg,acrima,,0,validation\r\nc,/original/c.jpg,acrima,,1,test\r\n'
    frozen.write_bytes(content)
    context.evidence={'required':{'a'},'executed':{'a'},'failed':set()}
    context.finish({'cfg':context.cfg,'RUN_PREPARATION':True,'metadata':object()})
    from glaucoma.data import loading,splitting
    monkeypatch.setattr(loading,'prepare_dataset',lambda *a,**k:pytest.fail('No preparation during restore'))
    monkeypatch.setattr(splitting,'split_metadata',lambda *a,**k:pytest.fail('No new split assignments'))
    fresh=start('03',artifact_root=tmp_path/'fresh-working')
    assert Path(fresh.cfg['metadata']['output']).read_bytes()==content
    assert frozen.read_bytes()==content
    # Storage paths rebase, CSV image paths and every split remain byte-identical.
    assert fresh.cfg['metadata']['output']!=str(frozen)
    assert fresh.cfg['drive_handoff']['notebook']=='02'


def test_manifest_remote_tampering_cannot_be_loaded(drive_case,tmp_path):
    start,remote,_=drive_case
    context=start('00');context.finish({'cfg':context.cfg})
    context=start('01');context.finish({'cfg':context.cfg})
    context=start('02')
    Path(context.cfg['metadata']['output']).write_bytes(b'canonical frozen manifest')
    context.evidence={'required':set(),'executed':set(),'failed':set()}
    context.finish({'cfg':context.cfg,'RUN_PREPARATION':True,'metadata':object()})
    remote.path(context.remote+'/manifests/acrima_metadata.csv').write_bytes(b'changed frozen manifest')
    with pytest.raises(DriveTransferError,match='missing/changed'):
        start('03',artifact_root=tmp_path/'fresh-working')
