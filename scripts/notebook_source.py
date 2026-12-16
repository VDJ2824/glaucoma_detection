"""Standard-library-only source acquisition. Explicit source and pinned Git revision."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile


def acquire_source(source,destination,revision=None,*,fetch=False):
    target=Path(destination).expanduser().resolve()
    if str(target).startswith('/kaggle/input/') and not Path(str(source)).is_dir():raise ValueError('Source extraction needs writable /kaggle/working storage')
    if str(source).startswith('https://'):
        if '@' in str(source) or '?' in str(source):raise ValueError('Do not embed credentials in repository URLs')
        if not revision or not re.fullmatch(r'[0-9a-fA-F]{40}',revision):raise ValueError('Git mode requires an explicit full 40-character REPOSITORY_REVISION, not main or a branch')
        if target.exists():
            current=subprocess.run(['git','-C',str(target),'rev-parse','HEAD'],capture_output=True,text=True)
            if current.returncode or current.stdout.strip()!=revision:raise FileExistsError('Existing checkout differs from pinned revision; preserve it and choose another checkout directory')
            return target
        if not fetch:raise PermissionError('Set RUN_SETUP=True to explicitly fetch the pinned source with Internet enabled')
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=Path(tempfile.mkdtemp(prefix='.source-',dir=target.parent))
        try:
            subprocess.run(['git','clone','--no-checkout',str(source),str(tmp/'repo')],check=True)
            subprocess.run(['git','-C',str(tmp/'repo'),'checkout','--detach',revision],check=True)
            os.replace(tmp/'repo',target)
        finally:shutil.rmtree(tmp)
        return target
    path=Path(source).expanduser().resolve()
    if path.is_dir():
        candidates=[path] if (path/'src/glaucoma').is_dir() else [p.parent.parent for p in path.glob('*/src/glaucoma')]
        if len(candidates)!=1:raise ValueError('Source directory must identify exactly one project checkout')
        return candidates[0]
    if not path.is_file():raise FileNotFoundError('Select an existing source checkout/archive, or a pinned Git URL')
    fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
    receipt=target/'SOURCE_PROVENANCE.json'
    if target.exists():
        if receipt.is_file() and json.loads(receipt.read_text())['archive_sha256']==fingerprint:return target
        raise FileExistsError('Existing checkout conflicts with attached source archive')
    if not fetch:raise PermissionError('Set RUN_SETUP=True to extract attached source archive; no Internet required')
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.source-',dir=target.parent))
    try:
        with zipfile.ZipFile(path) as z:
            for item in z.infolist():
                p=Path(item.filename)
                if p.is_absolute() or '..' in p.parts or (item.external_attr>>16)&0o170000==0o120000:raise ValueError('Unsafe source ZIP member')
                if item.is_dir():continue
                out=temp/p;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(z.read(item))
        candidates=list(temp.rglob('src/glaucoma'))
        if len(candidates)!=1:raise ValueError('Source archive must contain exactly one src/glaucoma package')
        root=candidates[0].parent.parent
        manifest=root/'SOURCE_MANIFEST.json'
        if manifest.exists():
            record=json.loads(manifest.read_text())
            for name,expected in record['files'].items():
                p=Path(name)
                if p.is_absolute() or '..' in p.parts or hashlib.sha256((root/p).read_bytes()).hexdigest()!=expected:
                    raise ValueError('Source archive inventory checksum mismatch')
        (root/'SOURCE_PROVENANCE.json').write_text(json.dumps({'archive_sha256':fingerprint,'requested_revision':revision})+'\n')
        os.replace(root,target)
    finally:
        if temp.exists():shutil.rmtree(temp)
    return target
