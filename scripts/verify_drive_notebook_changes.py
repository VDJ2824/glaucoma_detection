"""Read-only cell audit against a selected Git baseline (default HEAD)."""
import argparse
import ast
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Hosted setup cells explicitly changed when retiring Colab mounting.
HOSTED_SETUP = {'00':{0,4,5,12,14,15}, '01':{0,4}, '02':{0}, '03':{0,4,5},
                '04':{3,4}, '05':{3,4}, '06':{3,4}, '07':set(), '08':set()}


def flags(book):
    values = {}
    for cell in book['cells']:
        if cell['cell_type'] != 'code':
            continue
        text = ''.join(cell['source'])
        text = '\n'.join((' ' * (len(line)-len(line.lstrip()))+'pass') if line.lstrip().startswith(('!', '%')) else line for line in text.splitlines())
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id != 'MOUNT_DRIVE' and target.id.startswith(('RUN_', 'RESUME_', 'ALLOW_', 'BUILD_', 'SHOW_', 'LOAD_', 'VERIFY_', 'COPY_', 'INSPECT_', 'SAVE_', 'INSTALL_', 'CLONE_', 'MOUNT_')):
                        values[target.id] = node.value.value
    return values


def audit(baseline='HEAD'):
    report = []
    for path in sorted((ROOT/'notebooks').glob('0[0-8]*.ipynb')):
        relative = path.relative_to(ROOT)
        old = json.loads(subprocess.check_output(['git','show',f'{baseline}:{relative}'],cwd=ROOT,text=True))
        new = json.loads(path.read_text())
        assert len(old['cells']) == len(new['cells']), (path.name, 'cell count')
        assert {k:v for k,v in old.items() if k!='cells'} == {k:v for k,v in new.items() if k!='cells'}, path.name
        startup = next(i for i,c in enumerate(old['cells']) if c['cell_type']=='code')
        allowed = {startup, len(old['cells'])-1} | HOSTED_SETUP[path.name[:2]]
        allowed |= {i for i,c in enumerate(old['cells']) if c.get('id','').startswith(('kaggle-session-', 'kaggle-handoff-'))}
        changed = []
        for i,(before,after) in enumerate(zip(old['cells'],new['cells'])):
            assert {k:v for k,v in before.items() if k!='source'} == {k:v for k,v in after.items() if k!='source'}, (path.name,i,'metadata/output')
            if before['source'] != after['source']:
                assert i in allowed, (path.name,i,'workflow source changed')
                if before['cell_type']=='markdown' and i not in HOSTED_SETUP[path.name[:2]]:
                    assert ''.join(before['source']).splitlines()[0] == ''.join(after['source']).splitlines()[0], (path.name,i,'heading changed')
                changed.append(i)
        assert flags(old) == flags(new), (path.name,'execution defaults changed')
        report.append({'notebook':str(relative),'changed_startup_handoff_cells_zero_based':changed,
                       'identical_cells':len(old['cells'])-len(changed), 'all_outputs_metadata_order_flags_preserved':True})
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',default='HEAD')
    args=parser.parse_args()
    print(json.dumps({'baseline':args.baseline,'notebooks':audit(args.baseline)},indent=2))
