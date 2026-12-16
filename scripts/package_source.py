"""Create an offline source ZIP, never a private run/data/weight archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def package_source(repo,destination):
    repo=Path(repo).resolve();destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError('Use a new source archive filename')
    names=subprocess.run(['git','-C',str(repo),'ls-files','--cached','--others','--exclude-standard'],check=True,capture_output=True,text=True).stdout.splitlines()
    prefixes=('src/','scripts/','configs/','notebooks/','experiments/baselines/','docs/','tests/')
    files=[name for name in names if (name.startswith(prefixes) or Path(name).name in {'pyproject.toml','README.md','.env.example'} or name.startswith('requirements'))
           and Path(name).suffix not in {'.zip','.keras','.h5','.pyc','.env','.npy'} and (repo/name).is_file()]
    if any((repo/name).is_symlink() for name in files):raise ValueError('Do not package symlinks')
    inventory={name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in files}
    revision=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    destination.parent.mkdir(parents=True,exist_ok=True);temp=destination.with_name(destination.name+'.partial')
    try:
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
            for name in files:archive.write(repo/name,'glaucoma_detection/'+name)
            archive.writestr('glaucoma_detection/SOURCE_MANIFEST.json',json.dumps({'base_revision':revision,'files':inventory},indent=2))
        temp.replace(destination)
    finally:temp.unlink(missing_ok=True)
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('destination');args=parser.parse_args()
    print(package_source(Path(__file__).resolve().parents[1],args.destination))
