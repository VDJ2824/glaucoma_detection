"""Preservation of the original workflow cells and execution defaults."""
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
STARTUP={'00':{0,2,3,4,6,9,11,12,13,14},'01':{0,2,3},'02':{0,2},'03':{0,2,3,4,6},'04':{1,2,3,5},'05':{1,2,3,5},'06':{1,2,3,4},'07':{1},'08':{1}}


def original(path):
    return json.loads(subprocess.check_output(['git','show',f'{BASELINE}:{path.relative_to(ROOT)}'],text=True,cwd=ROOT))


def cleaned(book):
    return [c for c in book['cells'] if not c.get('id','').startswith(('kaggle-session-','kaggle-handoff-','kaggle-completion-'))]


@pytest.mark.parametrize('path',sorted(p for p in (ROOT/'notebooks').glob('*.ipynb') if not p.name.startswith('09_')),ids=lambda p:p.name)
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
