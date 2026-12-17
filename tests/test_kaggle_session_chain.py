import json,sys,types,zipfile,subprocess
from pathlib import Path
from types import SimpleNamespace as Obj
import pytest
ROOT=Path(__file__).resolve().parents[1]

def setup(tmp_path):
 n=json.loads((ROOT/'notebooks/01_dataset_exploration.ipynb').read_text())
 s=''.join(next(c for c in n['cells'] if c['cell_type']=='code')['source'])
 ns={};exec(s[:s.index('if _IS_KAGGLE and RUN_KAGGLE_SETUP:')],ns)
 ns['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
 ns['KAGGLE_RUN_NAME']='development'
 return ns

class API:
 def __init__(self):
  self.version=3;self.files={'database/a.jpg':b'image','notes.txt':b'notes','sessions/other/session.json':b'{}'}
  self.tokens={};self.pending=None;self.created=0;self.partial=False;self.incomplete=False;self.concurrent=False;self.corrupt=False
  self.datasets=Obj(dataset_api_client=self);self.blobs=Obj(blob_api_client=self)
 def dataset_status(self,*a,**kw):return json.dumps({'status':'ready','current_version_number':self.version})
 def dataset_list_files(self,*a,**kw):
  pairs=list(self.files.items());start=int(kw.get('page_token') or 0)
  return Obj(files=[Obj(name=k,total_bytes=len(v)) for k,v in pairs[start:start+2]],next_page_token=str(start+2) if start+2<len(pairs) else None)
 def dataset_download_files(self,*a,path,**kw):
  with zipfile.ZipFile(Path(path)/'acrima-project-data.zip','w') as z:
   for k,v in self.files.items():
    if self.partial and k=='notes.txt':continue
    z.writestr(k,v)
 def dataset_download_file(self,*a,path,**kw):
  Path(path,'session.json').write_bytes(self.files[a[1]])
 def build_kaggle_client(self):return self
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def get_dataset(self,*a):return Obj(is_private=True,subtitle='original subtitle',description='original description',tags=[Obj(ref='research')])
 def start_blob_upload(self,blob):
  self.pending=blob.name;return Obj(create_url='mock',token=str(len(self.tokens)))
 def upload_complete(self,path,*a,**kw):
  self.tokens[str(len(self.tokens))]=(self.pending,Path(path).read_bytes())
  if self.concurrent:self.version+=1
  return 'incomplete' if self.incomplete else 'complete'
 def create_dataset_version(self,request):
  self.created+=1
  assert not hasattr(request.body,'is_private') and request.body.delete_old_versions is False
  assert request.body.category_ids==['research']
  result={}
  def walk(node,prefix=''):
   for f in node.files:
    name,data=self.tokens[f.token];result[prefix+name]=data
   for d in node.directories:walk(d,prefix+d.name+'/')
  walk(request.body);self.files=result;self.version+=1
  if self.corrupt:self.files['notes.txt']=b'corrupt'
  return Obj(status='ok',error='')

@pytest.fixture
def context(tmp_path,monkeypatch):
 ns=setup(tmp_path);api=API();ns['_session_api']=lambda:api
 for module,items in {
 'kagglesdk.blobs.types.blob_api_service':{'ApiStartBlobUploadRequest':type('Blob',(),{}),'ApiBlobType':Obj(DATASET='dataset')},
 'kagglesdk.datasets.types.dataset_api_service':{k:type(k,(),{}) for k in ['ApiCreateDatasetVersionRequest','ApiCreateDatasetVersionRequestBody','ApiDatasetNewFile','ApiUploadDirectoryInfo','ApiGetDatasetRequest']},
 'kaggle.models.kaggle_models_extended':{'ResumableUploadResult':Obj(COMPLETE='complete')},
 }.items():
  m=types.ModuleType(module)
  for k,v in items.items():setattr(m,k,v)
  monkeypatch.setitem(sys.modules,module,m)
 run=tmp_path/'working';run.mkdir();local=run/'session.json';local.write_text(json.dumps({'seed':42,'kaggle_handoff':{'run_name':'development','notebook':'00','status':'complete'}}))
 return ns,api,run,local

def test_publish_and_unchanged(context,capsys):
 ns,api,run,local=context;before=dict(api.files)
 ns['_session_publish'](local,run,'01')
 assert api.created==1 and api.files==before|{'sessions/development/01/session.json':local.read_bytes()}
 assert 'Verified remote session' in capsys.readouterr().out
 local.write_text(json.dumps(json.loads(local.read_text()),indent=4))
 ns['_session_publish'](local,run,'01');assert api.created==1
 assert 'Unchanged' in capsys.readouterr().out

@pytest.mark.parametrize('failure',['partial','incomplete','concurrent'])
def test_refuse_unsafe_publication(context,capsys,failure):
 ns,api,run,local=context;setattr(api,failure,True)
 before=dict(api.files);ns['_session_publish'](local,run,'01')
 assert api.created==0 and api.files==before and local.is_file()
 output=capsys.readouterr().out;assert 'failed/unverified' in output and 'Verified remote session' not in output

def test_remote_verification_failure(context,capsys):
 ns,api,run,local=context;api.corrupt=True
 ns['_session_publish'](local,run,'01')
 assert 'failed/unverified' in capsys.readouterr().out and local.is_file()

@pytest.mark.parametrize('layout',['acrima-project-data','datasets/varimadudeja/acrima-project-data','datasets/varimadudeja/acrima-project-data/3'])
def test_resolve_latest_nested_mount(context,layout):
 ns,api,run,local=context
 mount=Path(ns['KAGGLE_INPUT_ROOT'])/layout;(mount/'database').mkdir(parents=True)
 target=mount/'sessions/development/00/session.json'
 api.files['sessions/development/00/session.json']=local.read_bytes()
 found=ns['_session_resolve'](run,'01')
 assert json.loads(found.read_text())['seed']==42 and not target.exists()

def test_latest_missing_stops_chain(context):
 ns,api,run,local=context
 mount=Path(ns['KAGGLE_INPUT_ROOT'])/'acrima-project-data';mount.mkdir(parents=True)
 with pytest.raises(FileNotFoundError,match='notebook 00: sessions/development/00/session.json'):
  ns['_session_resolve'](run,'01')


def test_mounted_predecessor_and_wrong_run_rejected(context):
 ns,api,run,local=context
 mount=Path(ns['KAGGLE_INPUT_ROOT'])/'acrima-project-data'
 target=mount/'sessions/development/00/session.json';target.parent.mkdir(parents=True)
 target.write_bytes(local.read_bytes())
 ns['_session_api']=lambda:pytest.fail('Do not fetch a different version when the exact predecessor is mounted')
 assert ns['_session_resolve'](run,'01')==target
 invalid=json.loads(target.read_text());invalid['kaggle_handoff']['run_name']='different'
 target.write_text(json.dumps(invalid))
 with pytest.raises(ValueError,match='Invalid/incomplete predecessor'):
  ns['_session_resolve'](run,'01')


def test_00_publish_creates_own_session_and_protects_existing_chain(context,capsys):
 ns,api,run,local=context
 ns['_session_publish'](local,run,'00')
 assert api.created==1 and 'sessions/development/00/session.json' in api.files
 assert 'Verified remote session' in capsys.readouterr().out
 local.write_text('{"seed":99}')
 ns['_session_publish'](local,run,'00')
 assert api.created==1 and 'failed/unverified' in capsys.readouterr().out
