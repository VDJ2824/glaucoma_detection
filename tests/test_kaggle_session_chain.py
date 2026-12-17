import json,sys,types,zipfile,subprocess
from pathlib import Path
from types import SimpleNamespace as Obj
import pytest
ROOT=Path(__file__).resolve().parents[1]

def setup(tmp_path):
 n=json.loads((ROOT/'notebooks/01_dataset_exploration.ipynb').read_text())
 s=''.join(next(c for c in n['cells'] if c['cell_type']=='code')['source'])
 prefix=s[:s.index('if _IS_KAGGLE and RUN_KAGGLE_SETUP:')].replace('Path("/kaggle/working/glaucoma_artifacts/runs")',f'Path({str(tmp_path / "retry-runs")!r})')
 ns={};exec(prefix,ns)
 ns['KAGGLE_INPUT_ROOT']=str(tmp_path/'input')
 ns['KAGGLE_RUN_NAME']='development'
 return ns

class API:
 def __init__(self):
  self.version=3;self.files={'acrima-project-data/database/a.jpg':b'image','notes.txt':b'notes','acrima-project-data/sessions/other/session.json':b'{}'}
  self.tokens={};self.pending=None;self.created=0;self.partial=False;self.incomplete=False;self.concurrent=False;self.corrupt=False
  self.datasets=Obj(dataset_api_client=self);self.blobs=Obj(blob_api_client=self)
 def dataset_status(self,*a,**kw):return 'ready'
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
 def get_dataset(self,*a):return Obj(current_version_number=self.version,is_private=True,subtitle='original subtitle',description='original description',tags=[Obj(ref='research')])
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
 assert api.created==1 and api.files==before|{'acrima-project-data/sessions/development/01/session.json':local.read_bytes()}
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
 mount=Path(ns['KAGGLE_INPUT_ROOT'])/layout;(mount/'acrima-project-data/database').mkdir(parents=True)
 target=mount/'acrima-project-data/sessions/development/00/session.json'
 api.files['acrima-project-data/sessions/development/00/session.json']=local.read_bytes()
 found=ns['_session_resolve'](run,'01')
 assert json.loads(found.read_text())['seed']==42 and not target.exists()

def test_latest_missing_stops_chain(context):
 ns,api,run,local=context
 mount=Path(ns['KAGGLE_INPUT_ROOT'])/'acrima-project-data';mount.mkdir(parents=True)
 with pytest.raises(FileNotFoundError,match='notebook 00: acrima-project-data/sessions/development/00/session.json'):
  ns['_session_resolve'](run,'01')


def test_mounted_predecessor_and_wrong_run_rejected(context):
 ns,api,run,local=context
 mount=Path(ns['KAGGLE_INPUT_ROOT'])/'acrima-project-data'
 target=mount/'acrima-project-data/sessions/development/00/session.json';target.parent.mkdir(parents=True)
 target.write_bytes(local.read_bytes())
 ns['_session_api']=lambda:(_ for _ in ()).throw(ConnectionError('offline'))
 assert ns['_session_resolve'](run,'01')==target
 invalid=json.loads(target.read_text());invalid['kaggle_handoff']['run_name']='different'
 target.write_text(json.dumps(invalid))
 with pytest.raises(ValueError,match='Invalid predecessor'):
  ns['_session_resolve'](run,'01')


def test_00_publish_updates_only_own_session(context,capsys):
 ns,api,run,local=context
 ns['_session_publish'](local,run,'00')
 assert api.created==1 and 'acrima-project-data/sessions/development/00/session.json' in api.files
 assert 'Verified remote session' in capsys.readouterr().out
 local.write_text('{"seed":99}')
 ns['_session_publish'](local,run,'00')
 assert api.created==2 and 'Verified remote session' in capsys.readouterr().out


def test_stale_mounted_json_uses_latest(context):
 ns,api,run,local=context
 mount=Path(ns['KAGGLE_INPUT_ROOT'])/'acrima-project-data'
 target=mount/'acrima-project-data/sessions/development/00/session.json';target.parent.mkdir(parents=True)
 stale=json.loads(local.read_text());stale['seed']=1;target.write_text(json.dumps(stale))
 api.files['acrima-project-data/sessions/development/00/session.json']=local.read_bytes()
 found=ns['_session_resolve'](run,'01')
 assert json.loads(found.read_text())['seed']==42
 assert json.loads(target.read_text())['seed']==1


def test_nine_successive_configuration_publishes_and_00_01_02_chain(context):
 ns,api,run,local=context
 from glaucoma.utils.notebook_runtime import configure_workspace
 images=run/'images';images.mkdir()
 cfg=configure_workspace(ROOT/'configs/project.yaml',images,run/'artifacts','development')
 evidence={'required':{'cell'},'executed':{'cell'},'failed':set()}
 original=dict(api.files)
 for i in range(9):
  notebook=f'{i:02d}'
  if i:
   predecessor=ns['_session_resolve'](run,notebook)
   cfg=json.loads(predecessor.read_text())
   assert cfg['kaggle_handoff']['notebook']==f'{i-1:02d}'
  outcome=ns['_session_finish'](notebook,cfg,run,evidence)
  assert outcome['verified']
  for j in range(i+1):
   path=f'acrima-project-data/sessions/development/{j:02d}/session.json'
   assert path in api.files
  record=json.loads(api.files[outcome['path']])['kaggle_handoff']
  assert record['status']=='saved' and record['notebook']==notebook
  if i in {7,8}:assert record['stage_status']=='scaffold'
  elif i>=2:assert record['stage_status']=='skipped'
 assert api.created==9
 assert all(api.files[k]==v for k,v in original.items())


@pytest.mark.parametrize('operation',['dataset_status','dataset_list_files','dataset_download_files','get_dataset','start_blob_upload','upload_complete','create_dataset_version','dataset_download_file'])
def test_api_failure_names_operation_sanitizes_status_and_allows_retry(context,capsys,operation):
 ns,api,run,local=context
 original=getattr(api,operation)
 class HTTPFailure(Exception):
  response=Obj(status_code=403)
 def fail(*args,**kwargs):raise HTTPFailure('secret-token https://signed.example/private?key=secret')
 setattr(api,operation,fail)
 result=ns['_session_publish'](local,run,'00')
 assert not result['verified'] and local.is_file()
 output=capsys.readouterr().out
 assert f'operation={operation}' in output and 'HTTP status=403' in output
 assert 'secret-token' not in output and 'signed.example' not in output and 'Verified remote session' not in output
 setattr(api,operation,original)
 # A publication that failed verification may already exist: retry verifies it
 # without submitting a duplicate version or rerunning any scientific step.
 recovered=ns['_session_retry']('00',local_session=local)
 assert recovered['verified'] and api.created==1


def test_same_run_name_and_original_cells_unchanged():
 import ast
 run_names=set()
 for path in sorted((ROOT/'notebooks').glob('0*.ipynb')):
  before=json.loads(subprocess.check_output(['git','show',f'HEAD:{path.relative_to(ROOT)}'],text=True,cwd=ROOT))
  after=json.loads(path.read_text())
  assert len(before['cells'])==len(after['cells'])
  startup=next(i for i,c in enumerate(before['cells']) if c['cell_type']=='code')
  for i,(a,b) in enumerate(zip(before['cells'],after['cells'])):
   if i in {startup,len(before['cells'])-1}:
    assert {k:v for k,v in a.items() if k!='source'}=={k:v for k,v in b.items() if k!='source'}
   else:assert a==b,(path.name,i)
  code=''.join(after['cells'][startup]['source'])
  tree=ast.parse(code[:code.index('if _IS_KAGGLE and RUN_KAGGLE_SETUP:')])
  run_names.add(next(node.value.value for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='KAGGLE_RUN_NAME' for t in node.targets)))
 assert run_names=={'acrima_chain_v1'}


def test_individual_json_mismatch_cannot_report_success(context, capsys):
 ns,api,run,local=context
 def wrong_json(*args,path,**kwargs):
  Path(path,'session.json').write_bytes(local.read_bytes().replace(b'42',b'43'))
 api.dataset_download_file=wrong_json
 result=ns['_session_publish'](local,run,'00')
 assert not result['verified']
 output=capsys.readouterr().out
 assert 'operation=verify_individual_json' in output and 'Verified remote session' not in output


@pytest.mark.parametrize('status',[None,'403 secret',object()])
def test_http_status_is_sanitized(context,status):
 ns,*_=context
 error=Exception('credentials must never be logged');error.response=Obj(status_code=status)
 sanitized=str(ns['_SessionAPIError']('dataset_status',error))
 assert 'HTTP status=unavailable' in sanitized and 'credentials' not in sanitized
