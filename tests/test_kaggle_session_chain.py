"""Manual JSON handoff; no authenticated API or dataset mutation in notebooks."""
import ast
import base64
import re
import sys
import types
import copy
import json
import shutil
import subprocess
from pathlib import Path
import pytest
from test_kaggle_notebook_startup import make_setup, attach_session, ROOT


def test_nine_downloads_and_manual_00_01_02_chain(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('01', tmp_path, monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml', images, artifacts, 'development')
    run = artifacts/'runs/development'
    mount = tmp_path/'input/datasets/varimadudeja/acrima-project-data'
    inner = mount/'acrima-project-data'
    (inner/'database').mkdir(parents=True)
    (inner/'database/original.jpg').write_bytes(b'unchanged original')
    links = []
    display_module = types.ModuleType('IPython.display')
    display_module.HTML = lambda source: types.SimpleNamespace(data=source)
    display_module.display = lambda link: links.append(link.data)
    monkeypatch.setitem(sys.modules, 'IPython', types.ModuleType('IPython'))
    monkeypatch.setitem(sys.modules, 'IPython.display', display_module)
    evidence = {'required': {'cell'}, 'executed': {'cell'}, 'failed': set()}
    for i in range(9):
        notebook = f'{i:02d}'
        if i:
            predecessor = ns['_session_resolve'](run, notebook)
            assert predecessor.is_relative_to(mount)
            cfg = json.loads(predecessor.read_text())
            assert cfg['kaggle_handoff']['notebook'] == f'{i-1:02d}'
        result = ns['_session_finish'](notebook, cfg, run, evidence)
        source = Path(result['path'])
        assert source.is_relative_to(run) and source.name == f'development_{notebook}_session.json'
        assert 'download=' in links[-1] and 'data:application/json;base64,' in links[-1]
        encoded = re.search(r'base64,([^"]+)', links[-1]).group(1)
        assert base64.b64decode(encoded) == source.read_bytes()
        record = json.loads(source.read_text())['kaggle_handoff']
        assert record['notebook'] == notebook and record['status'] == 'saved'
        if i in (7, 8):
            assert record['stage_status'] == 'scaffold'
        # Simulate the user's manual upload; this is never performed by the helper.
        target = inner/'sessions'/source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists()
        shutil.copy2(source, target)
    assert len(list((inner/'sessions').glob('*.json'))) == 9
    assert (inner/'database/original.jpg').read_bytes() == b'unchanged original'
    assert len(links) == 9


def test_missing_predecessor_does_not_use_working_session(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('02', tmp_path, monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml', images, artifacts, 'development')
    attach_session(ns, cfg, '00')
    # Even a valid local predecessor is not an input Dataset session.
    local = artifacts/'runs/development/sessions/development_01_session.json'
    local.parent.mkdir(parents=True)
    saved = copy.deepcopy(cfg)
    saved['kaggle_handoff'] = {'run_name':'development', 'notebook':'01', 'status':'saved'}
    local.write_text(json.dumps(saved))
    with pytest.raises(FileNotFoundError, match='development_01_session.json'):
        ns['_session_resolve'](artifacts/'runs/development', '02')


def test_conflicting_or_wrong_producer_input_rejected(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('02', tmp_path, monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml', images, artifacts, 'development')
    canonical = attach_session(ns, cfg, '01')
    flat = canonical.parents[2]/'development_01_session.json'
    data = json.loads(canonical.read_text()); data['seed'] = 123
    flat.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Conflicting predecessor'):
        ns['_session_resolve'](artifacts/'runs/development', '02')
    canonical.unlink()
    data['kaggle_handoff']['notebook'] = '00'
    flat.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Invalid predecessor/session for notebook 01'):
        ns['_session_resolve'](artifacts/'runs/development', '02')


def test_notebooks_preserve_workflow_and_have_no_session_network_code():
    names = set()
    for path in sorted((ROOT/'notebooks').glob('0*.ipynb')):
        before = json.loads(subprocess.check_output(['git','show',f'HEAD:{path.relative_to(ROOT)}'], cwd=ROOT, text=True))
        after = json.loads(path.read_text())
        assert len(before['cells']) == len(after['cells'])
        start = next(i for i,c in enumerate(before['cells']) if c['cell_type']=='code')
        for i, (a,b) in enumerate(zip(before['cells'],after['cells'])):
            if i in (start,len(before['cells'])-1):
                assert {k:v for k,v in a.items() if k!='source'} == {k:v for k,v in b.items() if k!='source'}
            else:
                assert a == b, (path.name,i)
        text = ''.join(after['cells'][start]['source'])
        prefix = text[:text.index('if _IS_KAGGLE and RUN_KAGGLE_SETUP:')]
        for forbidden in ('kaggle_secrets','kagglesdk','_session_publish','_session_retry','_session_api','dataset_download'):
            assert forbidden not in prefix
        tree = ast.parse(prefix)
        checkout = next(node.value.value for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='KAGGLE_REPO_DIR' for t in node.targets))
        assert checkout == '/tmp/glaucoma_detection'
        names.add(next(node.value.value for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='KAGGLE_RUN_NAME' for t in node.targets)))
    assert names == {'acrima_chain_v1'}
