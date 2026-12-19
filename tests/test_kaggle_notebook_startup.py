"""Setup-only notebook changes against the reverted baseline; no live Kaggle claims."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[1]
BASELINE='8d6425e7fbef6ac3eee275228b5b7d2547eb040d'
STARTUP={'00':{2,6,9,11,12,14},'01':{2,3},'02':{2},'03':{2,4,6},'04':{1,3,5},'05':{1,3,5},'06':{1,2,4},'07':{1},'08':{1}}


def original(path):
    return json.loads(subprocess.check_output(['git','show',f'{BASELINE}:{path.relative_to(ROOT)}'],text=True,cwd=ROOT))


def cleaned(book):
    return [c for c in book['cells'] if not c.get('id','').startswith(('kaggle-session-','kaggle-handoff-','kaggle-completion-'))]


@pytest.mark.parametrize('path',sorted((ROOT/'notebooks').glob('*.ipynb')),ids=lambda p:p.name)
def test_original_cells_order_sources_outputs_metadata_and_flags_preserved(path):
    before=original(path);after=json.loads(path.read_text());retained=cleaned(after)
    assert len(after['cells'])==len(before['cells'])+3
    assert len(retained)==len(before['cells']) and before['metadata']==after['metadata']
    for i,(old,new) in enumerate(zip(before['cells'],retained)):
        assert {k:v for k,v in old.items() if k!='source'}=={k:v for k,v in new.items() if k!='source'},(path.name,i)
        if i not in STARTUP[path.name[:2]]:
            assert old['source']==new['source'],(path.name,i,'downstream source changed')
    def flags(cells):
        result={}
        for cell in cells:
            if cell['cell_type']!='code':continue
            source=''.join(cell['source'])
            source='\n'.join((' '* (len(line)-len(line.lstrip()))+'pass') if line.lstrip().startswith(('!','%')) else line for line in source.splitlines())
            for node in ast.walk(ast.parse(source)):
                if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,bool):
                    for t in node.targets:
                        if isinstance(t,ast.Name):result[t.id]=node.value.value
        return result
    old_flags=flags(before['cells']);new_flags=flags(retained)
    assert all(new_flags[k]==v for k,v in old_flags.items())


def make_setup(nb,tmp_path,monkeypatch):
    # Register restoration even when these keys were originally absent.
    for key in ('PROJECT_REPO','GLAUCOMA_SESSION'):
        monkeypatch.setenv(key,os.environ.get(key,''))
        monkeypatch.delenv(key,raising=False)
    path=next((ROOT/'notebooks').glob(nb+'_*.ipynb'))
    cell=next(c for c in json.loads(path.read_text())['cells'] if c['cell_type']=='code')
    # Execute only the newly added helper, not any original processing cell.
    text=''.join(cell['source']);prefix=text[:text.index('if _IS_KAGGLE and RUN_KAGGLE_SETUP:')]
    actual=tmp_path/'working/glaucoma_artifacts'
    prefix=prefix.replace('Path("/kaggle/working/glaucoma_artifacts/runs")',f'Path({str(actual/"runs")!r})')
    ns={};exec(prefix,ns)
    from glaucoma.utils import notebook_runtime
    configure=notebook_runtime.configure_workspace
    def confined(config,dataset,artifact,run):
        return configure(ROOT/'configs/project.yaml',dataset,actual,run)
    monkeypatch.setattr(notebook_runtime,'configure_workspace',confined)
    ns['subprocess']=SimpleNamespace(run=lambda *a,**kw:SimpleNamespace(stdout=BASELINE+'\n',returncode=0))
    ns['KAGGLE_REPO_DIR']=str(ROOT)
    ns['KAGGLE_RUN_NAME']='development'
    images=tmp_path/'input/acrima';images.mkdir(parents=True,exist_ok=True)
    ns['KAGGLE_ACRIMA_DIR']=str(images)
    return ns,actual,images



def attach_session(ns, cfg, notebook):
    """A synthetic mounted dataset, with no images or authenticated requests."""
    mount = Path(ns['KAGGLE_INPUT_ROOT']) / 'datasets/varimadudeja/acrima-project-data'
    target = mount / f'acrima-project-data/sessions/{ns["KAGGLE_RUN_NAME"]}/{notebook}/session.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(cfg)
    payload['kaggle_handoff'] = {'run_name': ns['KAGGLE_RUN_NAME'], 'notebook': notebook, 'status': 'complete'}
    target.write_text(json.dumps(payload))
    return target


def test_00_fresh_without_session_restore_manifest_or_publish(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('00', tmp_path, monkeypatch)
    def forbidden(*a, **kw):
        raise AssertionError('00 startup must not read a saved session or publish')
    from glaucoma.utils import notebook_runtime
    monkeypatch.setattr(notebook_runtime, 'load_session', forbidden)
    ns['_session_api'] = forbidden
    assert '_session_find' in ns and 'KAGGLE_PRIOR_RUN' not in ns
    cfg, session, _, run, _ = ns['_kaggle_setup']('00')
    assert session.is_file() and not Path(cfg['metadata']['output']).exists()
    assert 'kaggle_handoff' not in cfg
    repeated, *_ = ns['_kaggle_setup']('00')
    assert 'kaggle_handoff' not in repeated


def test_01_reads_00_and_02_reads_01_when_both_exist(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('01', tmp_path, monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path / 'input')
    ns['_session_api'] = lambda: (_ for _ in ()).throw(ConnectionError('offline'))
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml', images, artifacts, 'development')
    cfg['seed'] = 12
    first = attach_session(ns, cfg, '00')
    loaded, *_ = ns['_kaggle_setup']('01')
    assert loaded['seed'] == 12 and loaded['kaggle_handoff']['notebook'] == '00'
    cfg['seed'] = 42
    second = attach_session(ns, cfg, '01')
    # The exact new predecessor supersedes the previous local configuration draft.
    loaded, *_ = ns['_kaggle_setup']('02')
    assert loaded['seed'] == 42 and loaded['kaggle_handoff']['notebook'] == '01'
    assert first.is_file() and second.is_file()


def test_missing_predecessor_never_falls_back(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('02', tmp_path, monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path / 'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml', images, artifacts, 'development')
    attach_session(ns, cfg, '00')
    def offline():
        raise ConnectionError('offline')
    ns['_session_api'] = offline
    with pytest.raises(FileNotFoundError, match=r'development_01_session.json'):
        ns['_kaggle_setup']('02')


def test_03_stages_original_artifacts_but_reads_02_session(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('03', tmp_path, monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml', images, artifacts, 'development')
    attach_session(ns, cfg, '02')
    prior = tmp_path/'input/prior/development'
    (prior/'manifests').mkdir(parents=True)
    manifest = prior/'manifests/acrima_metadata.csv'
    manifest.write_text('image_id,image_path,dataset_name,patient_id,label,split\na,/original/a.jpg,acrima,,1,train\n')
    uploaded = ns['_session_mount']()/'acrima-project-data/manifests/development_acrima_metadata.csv'
    uploaded.parent.mkdir(parents=True,exist_ok=True)
    uploaded.write_bytes(manifest.read_bytes())
    contract = prior/'checkpoints/core/mobilenet_v2/stage1/contract.json'
    contract.parent.mkdir(parents=True)
    contract.write_text('{"original_contract":"unchanged"}')
    ns['KAGGLE_PRIOR_RUN'] = str(prior)
    ns['KAGGLE_STAGE_PRIOR'] = True
    restored, _, _, run, _ = ns['_kaggle_setup']('03')
    assert Path(restored['metadata']['output']).read_bytes() == manifest.read_bytes()
    assert (run/'checkpoints/core/mobilenet_v2/stage1/contract.json').read_bytes() == contract.read_bytes()
    (run/'checkpoints/core/mobilenet_v2/stage1/contract.json').write_text('newer working data')
    with pytest.raises(FileExistsError, match='Staging conflict'):
        ns['_kaggle_setup']('03')


def test_completion_gates_and_producer_record(tmp_path, monkeypatch):
    ns, artifacts, images = make_setup('02', tmp_path, monkeypatch)
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml', images, artifacts, 'development')
    calls = []
    ns['_file_download_link'] = lambda path, label: None
    ns['_session_offer_download'] = lambda path, notebook, status: calls.append((json.loads(path.read_text()), notebook))
    run = artifacts/'runs/development'
    evidence = {'executed': {'a'}, 'required': {'a'}, 'failed': set()}
    ns['_session_finish']('02', cfg, run, evidence)
    assert calls[-1][0]['kaggle_handoff']['stage_status'] == 'skipped'
    ns['RUN_PREPARATION'], ns['metadata'] = True, object()
    Path(cfg['metadata']['output']).write_text('original frozen bytes')
    ns['_session_finish']('02', cfg, run, dict(evidence, failed={'a'}))
    assert calls[-1][0]['kaggle_handoff']['stage_status'] == 'failed'
    ns['_session_finish']('02', cfg, run, dict(evidence, executed=set()))
    assert calls[-1][0]['kaggle_handoff']['stage_status'] == 'incomplete'
    ns['_session_finish']('02', cfg, run, evidence)
    assert calls[-1][0]['kaggle_handoff']['stage_status'] == 'complete'
    assert calls[-1][0]['kaggle_handoff']['status'] == 'saved'
    assert calls[-1][0]['kaggle_handoff']['predecessor'] == '01'
    assert calls[-1][1] == '02'
    assert cfg.get('kaggle_handoff') is None
    ns['_session_finish']('07', cfg, run, evidence)
    ns['_session_finish']('08', cfg, run, evidence)
    assert len(calls) == 6
    assert all(call[0]['kaggle_handoff']['stage_status'] == 'scaffold' for call in calls[-2:])


def test_successful_execution_observer(tmp_path, monkeypatch):
    ns, *_ = make_setup('01', tmp_path, monkeypatch)
    registered = []
    events = SimpleNamespace(register=lambda event, callback: registered.append(callback))
    ns['get_ipython'] = lambda: SimpleNamespace(events=events)
    source = 'exploration = explore_dataset(cfg)'
    key = hashlib.sha256(source.encode()).hexdigest()
    state = ns['_session_watch']([key])
    registered[0](SimpleNamespace(info=SimpleNamespace(raw_cell=source), error_before_exec=None, error_in_exec=ValueError()))
    assert state['failed'] == {key} and not state['executed']
    registered[0](SimpleNamespace(info=SimpleNamespace(raw_cell=source), error_before_exec=None, error_in_exec=None))
    assert state['executed'] == {key} and not state['failed']

def test_05_uses_existing_verified_handoff_helper(tmp_path,monkeypatch):
    ns,artifacts,images=make_setup('05',tmp_path,monkeypatch)
    ns['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace,save_session
    from glaucoma.evaluation import workflow
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    save_session(cfg,Path(cfg['artifacts']['environment'])/'session.json')
    attach_session(ns,cfg,'04')
    Path(cfg['metadata']['output']).write_text('canonical original bytes')
    evaluation=Path(cfg['artifacts']['root'])/'phase4/acrima_phase4_v1';evaluation.mkdir(parents=True)
    (evaluation/'validation_predictions.json').write_text('{}')
    import shutil
    prior=tmp_path/'input/prior05/development';shutil.copytree(artifacts/'runs/development',prior);shutil.rmtree(artifacts)
    calls=[]
    def verified(source,target):
        calls.append((source,target));shutil.copytree(source,target)
    monkeypatch.setattr(workflow,'copy_model_validation',verified)
    ns['KAGGLE_PRIOR_RUN']=str(prior);ns['KAGGLE_STAGE_PRIOR']=True
    ns['_kaggle_setup']('05')
    assert len(calls)==1 and calls[0][0]==prior/'phase4/acrima_phase4_v1'


def test_00_automatically_resolves_inner_image_folder(tmp_path,monkeypatch):
    ns, _, _ = make_setup('00',tmp_path,monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path/'input')
    inner = tmp_path/'input/datasets/varimadudeja/acrima-project-data/acrima-project-data/database'
    inner.mkdir(parents=True)
    ns['KAGGLE_ACRIMA_DIR'] = None
    cfg, *_ = ns['_kaggle_setup']('00')
    assert cfg['datasets']['acrima']['root'] == str(inner)


@pytest.mark.parametrize('notebook, predecessor', [('03','02'), ('04','03'), ('05','04'), ('06','05')])
def test_configuration_handoff_reports_missing_manifest_without_starting_work(tmp_path,monkeypatch,capsys,notebook,predecessor):
    ns, artifacts, images = make_setup(notebook,tmp_path,monkeypatch)
    ns['KAGGLE_INPUT_ROOT'] = str(tmp_path/'input')
    ns['_session_api'] = lambda: (_ for _ in ()).throw(ConnectionError('offline'))
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg = configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    attach_session(ns,cfg,predecessor)
    loaded, session, *_ = ns['_kaggle_setup'](notebook)
    assert session.is_file() and not Path(loaded['metadata']['output']).is_file()
    assert 'Frozen manifest missing' in capsys.readouterr().out


@pytest.mark.parametrize('notebook', [f'{i:02d}' for i in range(9)])
def test_observer_rerun_handles_registered_and_stale_references(tmp_path, monkeypatch, notebook):
    ns, *_ = make_setup(notebook, tmp_path, monkeypatch)
    callbacks = []
    def register(event, callback):
        assert event == 'post_run_cell'
        callbacks.append(callback)
    def unregister(event, callback):
        assert event == 'post_run_cell'
        # Match IPython's behavior when a callback is already absent.
        callbacks.remove(callback)
    ns['get_ipython'] = lambda: SimpleNamespace(events=SimpleNamespace(register=register, unregister=unregister))
    source = 'required_work()'
    key = hashlib.sha256(source.encode()).hexdigest()
    first = ns['_session_watch']([key])
    old_callback = callbacks[0]
    second = ns['_session_watch']([key])
    assert len(callbacks) == 1 and callbacks[0] is not old_callback
    callbacks.clear()  # Kernel registry reset, with the global reference retained.
    third = ns['_session_watch']([key])
    assert len(callbacks) == 1
    callbacks[0](SimpleNamespace(info=SimpleNamespace(raw_cell=source), error_before_exec=None, error_in_exec=None))
    assert third['executed'] == {key}
    assert not first['executed'] and not second['executed']


@pytest.mark.parametrize('notebook',['00','01','02'])
def test_first_notebooks_prefer_own_uploaded_session(tmp_path,monkeypatch,notebook):
    ns,artifacts,images=make_setup(notebook,tmp_path,monkeypatch)
    ns['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    cfg['seed']=123
    source=attach_session(ns,cfg,notebook)
    original=source.read_bytes()
    loaded,*_=ns['_kaggle_setup'](notebook)
    assert loaded['seed']==123 and loaded['kaggle_handoff']['notebook']==notebook
    assert source.read_bytes()==original


def test_training_still_reads_02_not_its_own_saved_session(tmp_path,monkeypatch):
    ns,artifacts,images=make_setup('03',tmp_path,monkeypatch)
    ns['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
    from glaucoma.utils.notebook_runtime import configure_workspace
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    cfg['seed']=123;attach_session(ns,cfg,'02')
    cfg['seed']=456;attach_session(ns,cfg,'03')
    loaded,*_=ns['_kaggle_setup']('03')
    assert loaded['seed']==123 and loaded['kaggle_handoff']['notebook']=='02'
