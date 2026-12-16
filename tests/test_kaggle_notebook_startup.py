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
    return [c for c in book['cells'] if not c.get('id','').startswith(('kaggle-session-','kaggle-handoff-'))]


@pytest.mark.parametrize('path',sorted((ROOT/'notebooks').glob('*.ipynb')),ids=lambda p:p.name)
def test_original_cells_order_sources_outputs_metadata_and_flags_preserved(path):
    before=original(path);after=json.loads(path.read_text());retained=cleaned(after)
    assert len(after['cells'])==len(before['cells'])+2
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


def test_00_needs_no_manifest_and_01_02_accept_saved_session(tmp_path,monkeypatch):
    ns,artifacts,images=make_setup('00',tmp_path,monkeypatch)
    cfg,session,_,run,_=ns['_kaggle_setup']('00')
    assert session.is_file() and not Path(cfg['metadata']['output']).exists()
    prior=tmp_path/'input/saved00/development'
    import shutil
    shutil.copytree(run,prior)
    original=(prior/'environment/session.json').read_bytes()
    # Fresh kernel/working area, same ordinary saved session, no snapshot/archive logic.
    shutil.rmtree(artifacts)
    ns['KAGGLE_PRIOR_RUN']=str(prior)
    cfg1,session1,_,run1,_=ns['_kaggle_setup']('01')
    assert session1.is_file() and cfg1['datasets']['acrima']['root']==str(images)
    cfg2,*_=ns['_kaggle_setup']('02')
    assert cfg2['artifacts']['root']==str(run1)
    assert (prior/'environment/session.json').read_bytes()==original
    assert not Path(cfg2['metadata']['output']).exists()


def test_missing_inputs_name_required_artifacts(tmp_path,monkeypatch):
    ns,_,_=make_setup('03',tmp_path,monkeypatch)
    with pytest.raises(FileNotFoundError,match='notebook 00'):ns['_kaggle_setup']('03')
    ns['KAGGLE_SESSION_FILE']=str(tmp_path/'missing-session.json')
    with pytest.raises(FileNotFoundError,match='Session missing'):ns['_kaggle_setup']('00')
    ns['KAGGLE_SESSION_FILE']=None
    ns['KAGGLE_ACRIMA_DIR']=str(tmp_path/'missing-images')
    with pytest.raises(FileNotFoundError,match='Add Input'):ns['_kaggle_setup']('03')


def test_03_stages_ordinary_run_with_unchanged_contract_and_manifest(tmp_path,monkeypatch):
    ns,artifacts,images=make_setup('03',tmp_path,monkeypatch)
    from glaucoma.utils.notebook_runtime import configure_workspace,save_session
    prior=tmp_path/'input/prior/development';prior.parent.mkdir(parents=True)
    # configure_workspace is monkeypatched to temporary writable storage; make a prior input copy.
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    save_session(cfg,Path(cfg['artifacts']['environment'])/'session.json')
    manifest=Path(cfg['metadata']['output']);manifest.write_text('image_id,image_path,dataset_name,patient_id,label,split\na,/original/a.jpg,acrima,,1,train\n')
    contract=Path(cfg['checkpoints']['core'])/'mobilenet_v2/stage1/contract.json'
    contract.parent.mkdir(parents=True);contract.write_text('{"original_contract":"unchanged"}')
    import shutil
    shutil.copytree(artifacts/'runs/development',prior);shutil.rmtree(artifacts)
    ns['KAGGLE_PRIOR_RUN']=str(prior);ns['KAGGLE_STAGE_PRIOR']=True
    restored,session,_,run,_=ns['_kaggle_setup']('03')
    assert Path(restored['metadata']['output']).read_bytes()==(prior/'manifests/acrima_metadata.csv').read_bytes()
    assert (run/'checkpoints/core/mobilenet_v2/stage1/contract.json').read_bytes()==(prior/'checkpoints/core/mobilenet_v2/stage1/contract.json').read_bytes()
    assert restored['checkpoints']['core']==str(run/'checkpoints/core')
    # A conflicting working file must be preserved instead of overwritten by an older input.
    (run/'checkpoints/core/mobilenet_v2/stage1/contract.json').write_text('newer working data')
    with pytest.raises(FileExistsError,match='Staging conflict'):ns['_kaggle_setup']('03')
    assert (run/'checkpoints/core/mobilenet_v2/stage1/contract.json').read_text()=='newer working data'


def test_05_uses_existing_verified_handoff_helper(tmp_path,monkeypatch):
    ns,artifacts,images=make_setup('05',tmp_path,monkeypatch)
    from glaucoma.utils.notebook_runtime import configure_workspace,save_session
    from glaucoma.evaluation import workflow
    cfg=configure_workspace(ROOT/'configs/project.yaml',images,artifacts,'development')
    save_session(cfg,Path(cfg['artifacts']['environment'])/'session.json')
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
