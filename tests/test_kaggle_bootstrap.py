"""Exercise source bootstrap with actual local Git repos, without network or Drive."""
import ast
import importlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import pytest
ROOT=Path(__file__).resolve().parents[1]


def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args],text=True,stderr=subprocess.DEVNULL).strip()


def commit(repo,message):
    git(repo,'add','.')
    git(repo,'-c','user.name=Bootstrap Test','-c','user.email=bootstrap@example.invalid','commit','-qm',message)
    return git(repo,'rev-parse','HEAD')


@pytest.fixture
def old_checkout(tmp_path):
    work=tmp_path/'origin';work.mkdir();git(work,'init','-b','main')
    (work/'README.md').write_text('old source without Drive helper\n')
    old=commit(work,'old')
    remote=tmp_path/'remote.git'
    subprocess.run(['git','init','--bare',str(remote)],check=True,capture_output=True)
    git(work,'remote','add','origin',str(remote));git(work,'push','origin','main')
    clone=tmp_path/'clone'
    subprocess.run(['git','clone','--branch','main',str(remote),str(clone)],check=True,capture_output=True)
    helper=work/'src/glaucoma/utils/drive_handoff.py';helper.parent.mkdir(parents=True);helper.write_text('# published test helper\n')
    latest=commit(work,'publish helper');git(work,'push','origin','main')
    return clone,remote,old,latest


def bootstrap(notebook,clone,remote,revision='main'):
    path=next((ROOT/'notebooks').glob(notebook+'_*.ipynb'))
    book=json.loads(path.read_text());cell=next(c for c in book['cells'] if c['cell_type']=='code')
    tree=ast.parse(''.join(cell['source']))
    branch=next(node for node in tree.body if isinstance(node,ast.If) and isinstance(node.test,ast.BoolOp))
    statements=[]
    for node in branch.body:
        if isinstance(node,ast.ImportFrom) and node.module=='glaucoma.utils.drive_handoff':break
        statements.append(node)
    ns={'Path':Path,'subprocess':subprocess,'sys':SimpleNamespace(path=[]),'importlib':importlib,
        'KAGGLE_REPO_DIR':str(clone),'KAGGLE_REPO_URL':str(remote),'KAGGLE_REPO_REVISION':revision}
    exec(compile(ast.fix_missing_locations(ast.Module(body=statements,type_ignores=[])),'bootstrap','exec'),ns)
    return ns


@pytest.mark.parametrize('notebook',[f'{i:02d}' for i in range(9)])
def test_clean_old_checkout_updates_to_published_helper(old_checkout,notebook):
    clone,remote,old,latest=old_checkout
    assert git(clone,'rev-parse','HEAD')==old
    ns=bootstrap(notebook,clone,remote)
    assert ns['_source_commit']==latest and git(clone,'rev-parse','HEAD')==latest
    assert (clone/'src/glaucoma/utils/drive_handoff.py').is_file()


def test_dirty_checkout_is_preserved(old_checkout):
    clone,remote,old,_=old_checkout
    (clone/'user_changes.py').write_text('valuable work\n')
    with pytest.raises(RuntimeError,match='local changes'):
        bootstrap('00',clone,remote)
    assert git(clone,'rev-parse','HEAD')==old
    assert (clone/'user_changes.py').read_text()=='valuable work\n'


def test_pinned_helper_revision_can_upgrade_clean_old_checkout(old_checkout):
    clone,remote,_,latest=old_checkout
    assert bootstrap('00',clone,remote,latest)['_source_commit']==latest


def test_divergent_source_is_preserved(old_checkout):
    clone,remote,_,_=old_checkout
    (clone/'custom.txt').write_text('custom committed work\n');head=commit(clone,'custom')
    with pytest.raises(RuntimeError,match='diverges'):
        bootstrap('00',clone,remote)
    assert git(clone,'rev-parse','HEAD')==head
    assert (clone/'custom.txt').is_file()


def test_fresh_clone_contains_helper(old_checkout,tmp_path):
    _,remote,_,latest=old_checkout
    clone=tmp_path/'new-clone'
    assert bootstrap('00',clone,remote)['_source_commit']==latest
