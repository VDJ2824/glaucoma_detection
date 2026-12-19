"""Frozen CSV handoffs preserve bytes and read from the user's attached Dataset."""
import base64
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import types
import pytest
from test_kaggle_notebook_startup import make_setup, attach_session, ROOT


def export_fixture(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('02', tmp_path, monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml', images, artifacts, 'development')
    # Synthetic CSV, including CRLF, to detect accidental parsing/reserialization.
    content = b'image_id,image_path,dataset_name,patient_id,label,split\r\na,/original/a.jpg,acrima,,1,train\r\nb,/original/b.jpg,acrima,,0,validation\r\nc,/original/c.jpg,acrima,,1,test\r\n'
    source = Path(cfg['metadata']['output']);source.write_bytes(content)
    links = []
    ns['_file_download_link'] = lambda path,label: links.append(path)
    ns['RUN_PREPARATION'], ns['metadata'] = True, object()
    ns['_session_offer_download'] = lambda path,notebook,status: path
    run = artifacts/'runs/development'
    session = ns['_session_finish']('02',cfg,run,{'required':{'a'},'executed':{'a'},'failed':set()})
    return ns,cfg,session,links,content,source


def test_export_and_all_later_notebooks_read_uploaded_csv(tmp_path,monkeypatch):
    ns,cfg,session,links,content,source = export_fixture(tmp_path,monkeypatch)
    assert len(links)==1
    exported=links[0]
    assert exported.name=='development_acrima_metadata.csv'
    assert exported.read_bytes()==source.read_bytes()==content
    saved=json.loads(session.read_text())
    record=saved['kaggle_frozen_manifest']
    assert record['sha256']==hashlib.sha256(content).hexdigest()
    assert 'kaggle_frozen_manifest' not in cfg
    mount=tmp_path/'input/datasets/varimadudeja/acrima-project-data'
    uploaded=mount/record['relative_path'];uploaded.parent.mkdir(parents=True)
    shutil.copy2(exported,uploaded)  # Only the test simulates the user's upload.
    for i in range(3,9):
        notebook=f'{i:02d}'
        current,*_=make_setup(notebook,tmp_path,monkeypatch)
        current['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
        attach_session(current,saved,f'{i-1:02d}')
        loaded,*_=current['_kaggle_setup'](notebook)
        assert Path(loaded['metadata']['output'])==uploaded
        assert uploaded.read_bytes()==content and source.read_bytes()==content


def test_missing_or_modified_uploaded_csv_is_rejected(tmp_path,monkeypatch):
    ns,cfg,session,_,content,_=export_fixture(tmp_path,monkeypatch)
    saved=json.loads(session.read_text())
    attach_session(ns,saved,'02')
    expected=ns['_session_mount']()/saved['kaggle_frozen_manifest']['relative_path']
    with pytest.raises(FileNotFoundError,match='development_acrima_metadata.csv'):
        ns['_manifest_input'](saved)
    expected.parent.mkdir(parents=True)
    expected.write_bytes(content.replace(b',train',b',test'))
    with pytest.raises(ValueError,match='checksum mismatch'):
        ns['_manifest_input'](saved)
    saved['kaggle_frozen_manifest']['run_name']='another-run'
    with pytest.raises(ValueError,match='does not match'):
        ns['_manifest_input'](saved)


def test_export_refuses_to_overwrite_a_different_frozen_csv(tmp_path,monkeypatch):
    ns,cfg,_,links,content,source=export_fixture(tmp_path,monkeypatch)
    source.write_bytes(content+b'changed')
    with pytest.raises(FileExistsError,match='Frozen export conflict'):
        ns['_manifest_export'](cfg,source.parent.parent)
    assert links[0].read_bytes()==content


def test_manifest_browser_download_contains_exact_csv(tmp_path,monkeypatch):
    ns,*_=make_setup('02',tmp_path,monkeypatch)
    output=tmp_path/'development_acrima_metadata.csv';output.write_bytes(b'original,bytes\r\n')
    links=[]
    display=types.ModuleType('IPython.display')
    display.HTML=lambda source:types.SimpleNamespace(data=source)
    display.display=lambda item:links.append(item.data)
    monkeypatch.setitem(sys.modules,'IPython',types.ModuleType('IPython'))
    monkeypatch.setitem(sys.modules,'IPython.display',display)
    ns['_file_download_link'](output,'Download frozen manifest')
    assert 'download="development_acrima_metadata.csv"' in links[0]
    assert base64.b64decode(re.search(r'base64,([^\"]+)',links[0]).group(1))==output.read_bytes()


def test_02_reuses_own_uploaded_manifest_without_preparing_again(tmp_path,monkeypatch):
    ns,cfg,session,links,content,_=export_fixture(tmp_path,monkeypatch)
    saved=json.loads(session.read_text())
    attach_session(ns,saved,'02')
    uploaded=ns['_session_mount']()/saved['kaggle_frozen_manifest']['relative_path']
    uploaded.parent.mkdir(parents=True)
    shutil.copy2(links[0],uploaded)
    # Simulate a fresh writable runtime while preserving the attached input.
    shutil.rmtree(Path(cfg['artifacts']['root']))
    loaded,*_=ns['_kaggle_setup']('02')
    working=Path(loaded['metadata']['output'])
    assert working.read_bytes()==content and uploaded.read_bytes()==content
    assert working!=uploaded
    assert loaded['kaggle_frozen_manifest']==saved['kaggle_frozen_manifest']


@pytest.mark.parametrize('relative',['acrima-project-data/acrima_metadata.csv','acrima-project-data/manifests/acrima_metadata.csv','acrima-project-data/manifests/development_acrima_metadata.csv'])
def test_legacy_session_finds_manifest_in_input_not_output(tmp_path,monkeypatch,relative):
    ns,artifacts,images=make_setup('03',tmp_path,monkeypatch)
    ns['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    assert 'kaggle_frozen_manifest' not in cfg
    attach_session(ns,cfg,'02')
    content=b'image_id,image_path,dataset_name,patient_id,label,split\na,/original/a.jpg,acrima,,1,train\n'
    uploaded=ns['_session_mount']()/relative
    uploaded.parent.mkdir(parents=True,exist_ok=True);uploaded.write_bytes(content)
    Path(cfg['metadata']['output']).write_bytes(b'wrong working-directory manifest')
    loaded,*_=ns['_kaggle_setup']('03')
    assert Path(loaded['metadata']['output'])==uploaded
    assert uploaded.read_bytes()==content
    assert loaded['kaggle_frozen_manifest']['sha256']==hashlib.sha256(content).hexdigest()


def test_manifest_not_taken_from_output_when_input_missing(tmp_path,monkeypatch):
    ns,artifacts,images=make_setup('03',tmp_path,monkeypatch)
    ns['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    attach_session(ns,cfg,'02')
    working=Path(cfg['metadata']['output']);working.write_bytes(b'stale working CSV')
    loaded,*_=ns['_kaggle_setup']('03')
    expected=ns['_session_mount']()/'acrima-project-data/manifests/development_acrima_metadata.csv'
    assert Path(loaded['metadata']['output'])==expected and not expected.exists()
    assert working.read_bytes()==b'stale working CSV'


def test_02_existing_input_csv_is_downloadable_without_repreparation(tmp_path,monkeypatch):
    ns,artifacts,images=make_setup('02',tmp_path,monkeypatch)
    ns['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    attach_session(ns,cfg,'02')
    uploaded=ns['_session_mount']()/'acrima-project-data/acrima_metadata.csv'
    content=b'original frozen CSV bytes\r\n';uploaded.write_bytes(content)
    loaded,*_=ns['_kaggle_setup']('02')
    links=[];ns['_file_download_link']=lambda path,label:links.append(path)
    ns['_session_offer_download']=lambda path,notebook,status:path
    # RUN_PREPARATION remains off. A prepared input CSV can be downloaded again.
    result=ns['_session_finish']('02',loaded,artifacts/'runs/development',{'required':set(),'executed':set(),'failed':set()})
    assert len(links)==1 and links[0].read_bytes()==content
    saved=json.loads(result.read_text())
    assert saved['kaggle_handoff']['stage_status']=='skipped'
    assert saved['kaggle_frozen_manifest']['sha256']==hashlib.sha256(content).hexdigest()
    assert uploaded.read_bytes()==content
