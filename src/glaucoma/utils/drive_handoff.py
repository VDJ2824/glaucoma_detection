"""Kaggle -> private Drive handoffs. Importing never authenticates or transfers.

Only ordinary run files and per-notebook session JSONs are used. No archives,
remote deletion, training, prediction, or split generation is performed here.
"""
from contextlib import contextmanager
import base64
import configparser
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile

from glaucoma.utils.notebook_runtime import (
    configure_workspace, _configure_storage, load_session, save_session,
)

DEFAULT_DRIVE_ROOT = 'gdrive:artifacts/runs'
DEFAULT_DRIVE_FOLDER_ID = '1KQv6urPyguduQPK-JNpZNBXS1ivnkero'
DEFAULT_LOCAL_ROOT = '/tmp/glaucoma_artifacts'
MEMBERS = ('mobilenet_v2', 'efficientnet_b0', 'resnet50')
ARTIFACT_ROOTS = {'environment', 'manifests', 'checkpoints', 'histories', 'metrics', 'phase4', 'heatmaps', 'exports'}
OWN_ROOTS = {
    '00': ('environment',), '01': ('metrics/exploration',), '02': ('manifests',),
    '03': ('manifests', 'checkpoints', 'histories', 'metrics'),
    '04': ('phase4',), '05': ('phase4',), '06': ('heatmaps',),
    '07': ('metrics/cross_dataset',), '08': ('exports',),
}


class DriveTransferError(RuntimeError):
    """Sanitized operation failure; never includes rclone stdout/stderr or tokens."""


def ensure_rclone(binary='rclone', install_if_missing=False):
    """Prepare the CLI before predecessor retrieval; never authenticate or transfer."""
    if shutil.which(binary):
        return
    if not install_if_missing or binary != 'rclone' or not shutil.which('apt-get'):
        raise DriveTransferError('rclone binary missing. Install rclone or set RCLONE_BINARY to an attached executable.')
    for arguments in (['apt-get', '-qq', 'update'], ['apt-get', '-qq', 'install', '-y', 'rclone']):
        operation = ' '.join(arguments)
        try:
            result = subprocess.run(arguments, capture_output=True, text=True)
        except OSError:
            raise DriveTransferError(f'Install rclone failed: {operation} could not start.') from None
        if result.returncode:
            raise DriveTransferError(f'Install rclone failed: {operation}; exit={result.returncode}. No Drive transfer started.')
    if not shutil.which(binary):
        raise DriveTransferError('Install rclone finished but the binary is unavailable. Set RCLONE_BINARY explicitly.')


def _id(value):
    if value not in OWN_ROOTS:
        raise ValueError('Notebook ID must be 00 through 08')
    return value


def _run_name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError('Use a simple RUN_NAME without separators')
    return value


def session_relative(notebook):
    return f'sessions/{_id(notebook)}/session.json'


def remote_run_path(drive_root, run_name):
    if not re.fullmatch(r'[A-Za-z0-9_-]+:[A-Za-z0-9_./ -]+', drive_root) or '..' in PurePosixPath(drive_root.split(':', 1)[1]).parts:
        raise ValueError('Use an rclone remote:path root, without traversal or credentials')
    return drive_root.rstrip('/') + '/' + _run_name(run_name)


def _relative(value, artifact=True):
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or '..' in path.parts or '\\' in value
        or '\n' in value or '\r' in value or path.as_posix() != value
        or (artifact and path.parts[0] not in ARTIFACT_ROOTS)):
        raise ValueError(f'Invalid run-relative handoff path: {value!r}')
    if any(part.startswith('.') for part in path.parts) or path.name in {'rclone.conf', 'session.json'} and artifact:
        raise ValueError('Credentials, working sessions and hidden files are not run artifacts')
    return path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class RcloneTransport:
    """Ephemeral 0600 config outside Output; supported copy/check commands only."""
    def __init__(self, drive_root=DEFAULT_DRIVE_ROOT, secret_name='RCLONE_CONFIG', binary='rclone', secret_reader=None, drive_folder_id=DEFAULT_DRIVE_FOLDER_ID, secret_format='auto'):
        remote_run_path(drive_root, 'validate')
        self.remote = drive_root.split(':', 1)[0]
        self.secret_name, self.binary = secret_name, binary
        if drive_folder_id is not None and not re.fullmatch(r'[A-Za-z0-9_-]+', drive_folder_id):
            raise ValueError('Use the Google Drive folder ID, not its URL or a filesystem path')
        self.drive_folder_id = drive_folder_id
        self.secret_reader = secret_reader
        if secret_format not in {'auto', 'base64', 'ini'}:
            raise ValueError('secret_format must be auto, base64 or ini')
        self.secret_format = secret_format

    @contextmanager
    def _credentials(self):
        if not shutil.which(self.binary):
            raise DriveTransferError('rclone binary missing. Install rclone in this runtime or set RCLONE_BINARY to an attached binary; no transfer started.')
        try:
            if self.secret_reader is None:
                from kaggle_secrets import UserSecretsClient
                reader = UserSecretsClient().get_secret
            else:
                reader = self.secret_reader
            raw = reader(self.secret_name)
        except Exception:
            raise DriveTransferError(f'Read Kaggle Secret {self.secret_name} failed: enable this existing Secret for the current notebook in Add-ons > Secrets (credentials suppressed).') from None
        try:
            raw = raw.strip()
            encoded = self.secret_format == 'base64' or (self.secret_format == 'auto' and raw.startswith('base64:'))
            if encoded:
                value = raw[len('base64:'):] if raw.startswith('base64:') else raw
                raw = base64.b64decode(''.join(value.split()), validate=True).decode('utf-8-sig')
        except Exception:
            raise DriveTransferError(f'Decode Kaggle Secret {self.secret_name} failed: check access and format; expected Base64 encoding of the complete rclone.conf, optionally prefixed with base64: (credentials suppressed).') from None
        try:
            parser = configparser.ConfigParser(interpolation=None)
            parser.read_string(raw)
            if not parser.has_section(self.remote) or parser.get(self.remote, 'type') != 'drive':
                raise ValueError('Selected remote must be a preconfigured Drive remote')
            if self.drive_folder_id is not None:
                parser.set(self.remote, 'root_folder_id', self.drive_folder_id)
        except Exception:
            raise DriveTransferError(f'Parse Kaggle Secret {self.secret_name} failed: check access and format; decoded configuration must contain [{self.remote}] with type = drive. Copy the complete rclone.conf, preserving its line breaks before encoding (credentials suppressed).') from None
        with tempfile.TemporaryDirectory(prefix='glaucoma-rclone-') as temporary:
            os.chmod(temporary, 0o700)
            config = Path(temporary) / 'rclone.conf'
            descriptor = os.open(config, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(descriptor, 'w') as stream:
                parser.write(stream)
            yield config

    def _execute(self, command, source, destination, files, operation):
        files = sorted(files)
        for value in files:
            _relative(value, artifact=not value.startswith('sessions/'))
        if not files:
            return
        with self._credentials() as config, tempfile.TemporaryDirectory(prefix='glaucoma-file-list-') as temporary:
            listing = Path(temporary) / 'files.txt'
            listing.write_text(''.join(f'{value}\n' for value in files))
            args = [self.binary, command, str(source), str(destination), '--config', str(config),
                    '--files-from-raw', str(listing), '--log-level', 'ERROR', '--retries', '2', '--low-level-retries', '2']
            args += ['--checksum'] if command == 'copy' else ['--one-way']
            try:
                result = subprocess.run(args, capture_output=True, text=True)
            except OSError:
                raise DriveTransferError(f'{operation}: rclone {command} could not start (details suppressed). Retry using existing local files.') from None
            if result.returncode:
                match = re.search(r'(?:HTTP(?:\s+Error)?|status(?: code)?|Error)[\s:=]+([1-5][0-9]{2})\b', result.stderr or '', re.I)
                status = match.group(1) if match else 'unavailable'
                raise DriveTransferError(f'{operation}: rclone {command} failed; exit={result.returncode}; HTTP status={status}. Credentials/server output suppressed. Retry using existing local files.')

    def list_training_files(self, remote):
        """Discover ordinary earlier training artifacts, never a different session."""
        with self._credentials() as config:
            args = [self.binary, 'lsjson', remote, '--recursive', '--files-only', '--config', str(config), '--log-level', 'ERROR']
            for folder in ('checkpoints', 'histories', 'metrics'):
                args += ['--include', f'/{folder}/**']
            try:
                result = subprocess.run(args, capture_output=True, text=True)
            except OSError:
                raise DriveTransferError('list prior training artifacts: rclone lsjson could not start') from None
            if result.returncode:
                match = re.search(r'(?:HTTP|status(?: code)?|Error)[\s:=]+([1-5][0-9]{2})\b', result.stderr or '', re.I)
                status = match.group(1) if match else 'unavailable'
                raise DriveTransferError(f'list prior training artifacts: rclone lsjson failed; exit={result.returncode}; HTTP status={status}; server output suppressed')
            try:
                names = [row['Path'] for row in json.loads(result.stdout) if not row.get('IsDir')]
            except (ValueError, KeyError, TypeError, AttributeError):
                raise DriveTransferError('list prior training artifacts: invalid rclone file listing') from None
            if len(names) != len(set(names)):
                raise DriveTransferError('Duplicate Drive paths in prior training artifacts; resolve the duplicate files explicitly')
            for name in names:
                _relative(name)
                if PurePosixPath(name).parts[0] not in {'checkpoints', 'histories', 'metrics'}:
                    raise ValueError('Unexpected prior-training artifact path')
            return names

    def copy(self, source, destination, files, operation='copy artifacts'):
        self._execute('copy', source, destination, files, operation)

    def check(self, source, destination, files, operation='verify artifacts'):
        # Drive binary files support MD5. Never use --size-only or sync/delete.
        self._execute('check', source, destination, files, operation)


def _safe_local(root, relative, artifact=True):
    path = root / _relative(relative, artifact)
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Run artifact escapes its root: {relative}')
    return path


def _fetch_session(transport, remote, notebook):
    relative = session_relative(notebook)
    expected = f'{remote}/{relative}'
    try:
        with tempfile.TemporaryDirectory(prefix='glaucoma-session-') as temporary:
            transport.copy(remote, temporary, [relative], 'read predecessor session')
            path = Path(temporary) / relative
            if not path.is_file():
                raise DriveTransferError('Session file is missing')
            transport.check(remote, temporary, [relative], 'verify predecessor session')
            cfg = load_session(path)
    except DriveTransferError as exc:
        raise DriveTransferError(f'Required session {expected}; notebook {notebook} must produce it. {exc}') from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError(f'Invalid session JSON at {expected}; notebook {notebook} must publish a valid handoff') from None
    if not isinstance(cfg, dict):
        raise ValueError(f'Invalid session object at {expected}')
    record = cfg.get('drive_handoff', {})
    run_name = remote.rsplit('/', 1)[-1]
    if (record.get('notebook') != notebook or record.get('run_name') != run_name
        or record.get('transfer') != 'verified' or not isinstance(record.get('artifacts'), dict)):
        raise ValueError(f'Invalid/uncommitted handoff at {expected}; no alternate notebook or run is accepted')
    _validate_index(record['artifacts'])
    return cfg


def _validate_index(index):
    for relative, digest in index.items():
        _relative(relative)
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError(f'Invalid handoff digest for {relative}')


def _restore(transport, remote, run, index):
    """Preflight before any mutation; keep differing local run files intact."""
    _validate_index(index)
    missing = []
    for relative, digest in index.items():
        target = _safe_local(run, relative)
        if target.exists():
            if not target.is_file() or sha256_file(target) != digest:
                raise FileExistsError(f'Local artifact conflict: {target}. Preserve it and select the matching run; no overwrite performed.')
        else:
            missing.append(relative)
    if not missing:
        return
    with tempfile.TemporaryDirectory(prefix='glaucoma-restore-', dir=run.parent) as temporary:
        staging = Path(temporary)
        transport.copy(remote, staging, missing, 'restore run artifacts')
        transport.check(remote, staging, missing, 'verify restored run artifacts')
        for relative in missing:
            source = _safe_local(staging, relative)
            if not source.is_file() or sha256_file(source) != index[relative]:
                raise DriveTransferError(f'Restored artifact missing/changed: {remote}/{relative}; no local artifact replaced')
        for relative in missing:
            target = _safe_local(run, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staging / relative, target)


def _restore_prior_training(transport, remote, run):
    # Configuration still comes ONLY from session 02. Earlier model files can be
    # read directly from the same Drive run, retaining independent model runs.
    names = transport.list_training_files(remote)
    if not names:
        return
    with tempfile.TemporaryDirectory(prefix='glaucoma-prior-training-', dir=run.parent) as temporary:
        staging = Path(temporary)
        transport.copy(remote, staging, names, 'restore prior training artifacts')
        transport.check(remote, staging, names, 'verify prior training artifacts')
        for name in names:
            source, target = _safe_local(staging, name), _safe_local(run, name)
            if not source.is_file():
                raise DriveTransferError(f'Prior training artifact missing: {remote}/{name}')
            if target.exists() and (not target.is_file() or sha256_file(target) != sha256_file(source)):
                raise FileExistsError(f'Local prior-training artifact conflict: {target}; no overwrite performed')
        for name in names:
            target = _safe_local(run, name)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(staging / name, target)


def watch_workflow(namespace, required_hashes):
    state = {'executed': set(), 'failed': set(), 'required': set(required_hashes)}
    def after_cell(result):
        text = getattr(getattr(result, 'info', None), 'raw_cell', '')
        key = hashlib.sha256(text.strip().encode()).hexdigest()
        if key not in state['required']:
            return
        if result.error_before_exec is not None or result.error_in_exec is not None:
            state['executed'].discard(key); state['failed'].add(key)
        else:
            state['executed'].add(key); state['failed'].discard(key)
    getter = namespace.get('get_ipython')
    if getter is None:
        try:
            from IPython import get_ipython
            getter = get_ipython
        except ImportError:
            return state
    shell = getter()
    if shell is not None:
        previous = namespace.get('_kg_session_observer')
        if previous is not None:
            try:
                shell.events.unregister('post_run_cell', previous)
            except ValueError:
                pass
        shell.events.register('post_run_cell', after_cell)
        namespace['_kg_session_observer'] = after_cell
    return state


def stage_status(notebook, namespace, evidence, cfg):
    failed = bool(evidence['failed'])
    cells_ran = not (evidence['required'] - evidence['executed'])
    details = {'workflow_cells_executed': cells_ran}
    if notebook in ('07', '08'):
        return ('failed' if failed else 'scaffold'), details
    flags = namespace
    ran = {'00': True, '01': True, '02': bool(flags.get('RUN_PREPARATION')),
           '03': bool(flags.get('RUN_STAGE1') or flags.get('RUN_STAGE2')),
           '04': bool(flags.get('RUN_MODEL_VALIDATION')),
           '05': bool(flags.get('RUN_ENSEMBLE_LEARNING') or flags.get('RUN_FINAL_TEST')),
           '06': bool(flags.get('RUN_GRADCAM'))}[notebook]
    if notebook == '00':
        complete = all((Path(cfg['artifacts']['environment']) / name).is_file() for name in ('tensorflow.json', 'requirements-freeze.txt', 'source-commit.txt'))
    elif notebook == '01':
        complete = flags.get('exploration') is not None
    elif notebook == '02':
        complete = flags.get('metadata') is not None and Path(cfg['metadata']['output']).is_file()
    elif notebook == '03':
        details.update(stage1_completed=bool(flags.get('RUN_STAGE1') and flags.get('stage1_result') is not None),
                       stage2_completed=bool(flags.get('RUN_STAGE2') and flags.get('stage2_result') is not None), selected_model=cfg['model']['selected'])
        complete = details['stage2_completed'] and flags.get('selected') is not None
    elif notebook == '04':
        complete = flags.get('model_validation_result') is not None
    elif notebook == '05':
        details.update(ensemble_completed=bool(flags.get('RUN_ENSEMBLE_LEARNING') and flags.get('ensemble_result') is not None),
                       final_test_completed=bool(flags.get('RUN_FINAL_TEST') and flags.get('test_result') is not None))
        complete = details['ensemble_completed'] and (not flags.get('RUN_FINAL_TEST') or details['final_test_completed'])
    else:
        complete = flags.get('analysis_result') is not None
    return ('failed' if failed else 'skipped' if not ran else 'complete' if cells_ran and complete else 'incomplete'), details


class DriveRun:
    def __init__(self, notebook, run_name, repo, cfg, transport, remote, evidence=None):
        self.notebook, self.run_name = _id(notebook), _run_name(run_name)
        self.repo, self.cfg, self.transport, self.remote = Path(repo), cfg, transport, remote
        self.run = Path(cfg['artifacts']['root'])
        self.session = self.run / 'environment/session.json'
        self.evidence = evidence or {'required': {'not-executed'}, 'executed': set(), 'failed': set()}

    def _index(self):
        index = dict(self.cfg.get('drive_handoff', {}).get('artifacts', {}))
        for folder in OWN_ROOTS[self.notebook]:
            for path in (self.run / folder).rglob('*'):
                if path.is_symlink():
                    raise ValueError(f'Do not transfer symlinks: {path}')
                if path.is_file():
                    relative = path.relative_to(self.run).as_posix()
                    if relative == 'environment/session.json':
                        continue
                    _safe_local(self.run, relative)
                    index[relative] = sha256_file(path)
        return index

    def finish(self, namespace):
        cfg = copy.deepcopy(namespace.get('cfg', self.cfg))
        if Path(cfg['artifacts']['root']).resolve() != self.run.resolve():
            raise ValueError('Workflow changed the run root; use an explicit existing-run import, not an implicit relocation')
        status, details = stage_status(self.notebook, namespace, self.evidence, cfg)
        self.cfg = cfg
        if self.notebook == '03' and status == 'complete':
            _require_training_files(cfg, [cfg['model']['selected']])
        if self.notebook in ('04', '05') and status == 'complete':
            directory = namespace.get('directory')
            if directory is None:
                raise FileNotFoundError('Completed evaluation has no recorded artifact directory')
            required = ['validation_predictions.json'] if self.notebook == '04' else ['frozen_ensemble.json']
            if self.notebook == '05' and details.get('final_test_completed'):
                required.append('test_complete.json')
            for name in required:
                if not (Path(directory) / name).is_file():
                    raise FileNotFoundError(f'Required evaluation handoff file missing: {Path(directory) / name}')
        if self.notebook == '06' and status == 'complete':
            result = namespace['analysis_result']
            if not (Path(result['directory']) / 'complete.json').is_file():
                raise FileNotFoundError('Required completed Grad-CAM artifact record is missing')
        index = self._index()
        manifest = cfg.get('drive_handoff', {}).get('manifest')
        path = Path(cfg['metadata']['output'])
        if (self.notebook == '02' or manifest is not None) and path.is_file():
            if not path.resolve().is_relative_to(self.run.resolve()):
                raise ValueError(f'Frozen manifest is outside the staged run: {path}; import it explicitly without rewriting it')
            manifest = path.relative_to(self.run).as_posix()
            _relative(manifest)
            index[manifest] = sha256_file(path)
        if self.notebook == '02' and status == 'complete' and not manifest:
            raise FileNotFoundError('Notebook 02 completed but its frozen manifest is missing')
        record = {'schema': 1, 'run_name': self.run_name, 'notebook': self.notebook,
                  'predecessor': None if self.notebook == '00' else f'{int(self.notebook)-1:02d}',
                  'stage_status': status, 'transfer': 'pending', 'artifacts': index, 'manifest': manifest, **details}
        payload = copy.deepcopy(cfg); payload['drive_handoff'] = record
        own = self.run / session_relative(self.notebook)
        save_session(payload, own)  # Pending local JSON survives an artifact-transfer failure.
        return self._publish(own)

    def _publish(self, own):
        payload = load_session(own)
        record = payload.get('drive_handoff', {})
        if record.get('run_name') != self.run_name or record.get('notebook') != self.notebook:
            raise ValueError('Local retry session does not match notebook/RUN_NAME')
        index = record['artifacts']; _validate_index(index)
        for relative, digest in index.items():
            path = _safe_local(self.run, relative)
            if not path.is_file() or sha256_file(path) != digest:
                raise DriveTransferError(f'Local retry artifact missing/changed: {path}. Restore the original files; no scientific work is rerun automatically.')
        try:
            self.transport.copy(self.run, self.remote, index, 'upload artifacts')
            self.transport.check(self.run, self.remote, index, 'verify uploaded artifacts')
            if any(sha256_file(self.run / name) != digest for name, digest in index.items()):
                raise DriveTransferError('Artifacts changed during transfer; session was not published. Stop writes, then retry.')
            record['transfer'] = 'verified'
            save_session(payload, own)
            relative = session_relative(self.notebook)
            self.transport.copy(self.run, self.remote, [relative], 'publish session')
            self.transport.check(self.run, self.remote, [relative], 'verify published session')
            actual = _fetch_session(self.transport, self.remote, self.notebook)
            if actual != payload:
                raise DriveTransferError('Published session differs; success not verified')
        except DriveTransferError as exc:
            raise DriveTransferError(f'{exc} Local handoff retained: {own}. Retry with the existing DriveRun.retry() or retry_handoff(); do not rerun training/evaluation.') from None
        print(f'Verified Drive handoff: {self.remote}/{relative}; stage_status={record["stage_status"]}; {len(index)} artifacts verified')
        return payload

    def retry(self):
        """Reuse the exact locally prepared files; never call scientific workflows."""
        return self._publish(self.run / session_relative(self.notebook))

    def verify_training_handoff(self, expected_records=None, load_models=False):
        return verify_training_handoff(self.cfg, expected_records, load_models)


def _bind_manifest(cfg, remote, notebook):
    record = cfg.get('drive_handoff', {})
    relative = record.get('manifest')
    if notebook in ('03', '04', '05', '06') and not relative:
        expected = f'{remote}/manifests/acrima_metadata.csv'
        raise FileNotFoundError(f'Frozen manifest required: {expected}. Notebook 02 must produce and upload its original manifest; do not regenerate splits.')
    if relative:
        _relative(relative)
        if not relative.startswith('manifests/') or relative not in record['artifacts']:
            raise ValueError('Frozen manifest is not a verified run manifest')
        cfg['metadata']['output'] = str(Path(cfg['artifacts']['root']) / relative)


def start_notebook(notebook, namespace, *, repo_dir, dataset_root, run_name='acrima_chain_v1',
                   drive_root=DEFAULT_DRIVE_ROOT, secret_name='RCLONE_CONFIG', rclone_binary='rclone',
                   drive_folder_id=DEFAULT_DRIVE_FOLDER_ID,
                   artifact_root=DEFAULT_LOCAL_ROOT, transport=None, secret_format='auto'):
    """00 starts fresh; 01–08 read only their exact predecessor's config."""
    _id(notebook); _run_name(run_name)
    repo, images = Path(repo_dir).resolve(), Path(dataset_root).resolve()
    if not images.is_dir():
        raise FileNotFoundError(f'Attach the read-only ACRIMA images: {images}')
    transport = transport or RcloneTransport(drive_root, secret_name, rclone_binary, drive_folder_id=drive_folder_id, secret_format=secret_format)
    remote = remote_run_path(drive_root, run_name)
    run = Path(artifact_root).resolve() / 'runs' / run_name
    run.parent.mkdir(parents=True, exist_ok=True)
    if notebook == '00':
        cfg = configure_workspace(repo / 'configs/project.yaml', images, artifact_root, run_name)
    else:
        predecessor = f'{int(notebook)-1:02d}'
        original = _fetch_session(transport, remote, predecessor)
        _restore(transport, remote, run, original['drive_handoff']['artifacts'])
        cfg = _configure_storage(original, images, artifact_root, run_name)
        _bind_manifest(cfg, remote, notebook)
        if notebook == '03':
            _restore_prior_training(transport, remote, run)
    session = save_session(cfg, run / 'environment/session.json')
    os.environ['GLAUCOMA_SESSION'], os.environ['PROJECT_REPO'] = str(session), str(repo)
    evidence = watch_workflow(namespace, WORKFLOW_HASHES[notebook])
    context = DriveRun(notebook, run_name, repo, cfg, transport, remote, evidence)
    if notebook == '04':
        context.verify_training_handoff()
    print('ACRIMA input (read-only):', images)
    print('Drive base folder:', getattr(transport, 'drive_folder_id', drive_folder_id))
    print('Drive run (relative to base folder):', remote)
    print('Staged writable run:', run)
    print('Working session:', session)
    return context


def _require_training_files(cfg, names):
    from glaucoma.training.artifacts import stage_paths
    for name in names:
        local = copy.deepcopy(cfg); local['model']['selected'] = name
        for stage in ('stage1', 'stage2'):
            paths = stage_paths(local, stage)
            for key in ('best', 'last', 'state', 'contract', 'history', 'csv'):
                if not paths[key].is_file():
                    raise FileNotFoundError(f'{name}/{stage}: missing {paths[key]} (preserve original training provenance; no retraining started)')
        if not stage_paths(local, 'stage1')['selection'].is_file():
            raise FileNotFoundError(f'Missing recorded checkpoint selection for {name}: {stage_paths(local, "stage1")["selection"]}')


def verify_training_handoff(cfg, expected_records=None, load_models=False):
    """Reuse Phase 4 verification; optional real Keras loading never trains."""
    from glaucoma.evaluation.checkpoints import verify_selected_checkpoints, load_verified_model
    from glaucoma.training.artifacts import stage_paths
    manifest = Path(cfg['metadata']['output'])
    if not manifest.is_file():
        raise FileNotFoundError(f'Original frozen training manifest required: {manifest}')
    _require_training_files(cfg, MEMBERS)
    result = verify_selected_checkpoints(cfg, manifest, expected_records=expected_records)
    # Preserve the original selection file, including its historical paths; compare
    # scientific selection fields against the independently recomputed result.
    for name in MEMBERS:
        local = copy.deepcopy(cfg); local['model']['selected'] = name
        selected = load_session(stage_paths(local, 'stage1')['selection'])
        contract = load_session(stage_paths(local, result[name]['selection']['stage'])['contract'])
        for key in ('training', 'preprocessing', 'augmentation', 'seed'):
            if contract.get(key) != cfg[key]:
                raise ValueError(f'{name}: saved {key} settings differ from the training contract; select the matching session')
        for key in ('stage', 'epoch', 'val_loss', 'contract_hash', 'complete'):
            if selected.get(key) != result[name]['selection'].get(key):
                raise ValueError(f'{name}: saved selection {key} differs from checkpoint state')
    if load_models:
        import tensorflow as tf
        for name in MEMBERS:
            model, _ = load_verified_model(cfg, name, result[name])
            del model
            tf.keras.backend.clear_session()
    print('Verified original manifest, both stages, contracts, selection and checkpoint files for all three core models; no training or inference performed.')
    return result


def upload_existing_training_run(run_dir, *, repo_dir, dataset_root, run_name='acrima_chain_v1',
                                 drive_root=DEFAULT_DRIVE_ROOT, secret_name='RCLONE_CONFIG', rclone_binary='rclone',
                                 drive_folder_id=DEFAULT_DRIVE_FOLDER_ID,
                                 session_file=None, manifest_path=None, transport=None, load_models=False,
                                 expected_records=None):
    """Bootstrap the real existing 03 -> 04 handoff without retraining.

    Explicitly selected external manifest is copied byte-for-byte into manifests/.
    No CSV paths, state/contract files, model weights or selection records are edited.
    """
    run = Path(run_dir).resolve()
    if run.name != _run_name(run_name):
        raise ValueError('Existing run directory and RUN_NAME differ; select the actual run explicitly')
    source = Path(session_file) if session_file else run / 'environment/session.json'
    cfg = load_session(source)
    original_manifest = Path(manifest_path or cfg['metadata']['output'])
    if not original_manifest.is_file():
        raise FileNotFoundError(f'Original training manifest not found: {original_manifest}; supply manifest_path, never regenerate it')
    destination = run / 'manifests' / original_manifest.name
    if destination.exists() and destination.read_bytes() != original_manifest.read_bytes():
        raise FileExistsError(f'Conflicting original manifest: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if original_manifest.resolve() != destination.resolve() and not destination.exists():
        shutil.copy2(original_manifest, destination)
    # Rebase storage only, not scientific settings or any CSV/checkpoint contents.
    cfg = _configure_storage(cfg, dataset_root, run.parent.parent, run_name)
    cfg['metadata']['output'] = str(destination)
    verify_training_handoff(cfg, expected_records, load_models)
    transport = transport or RcloneTransport(drive_root, secret_name, rclone_binary, drive_folder_id=drive_folder_id)
    remote = remote_run_path(drive_root, run_name)
    context = DriveRun('03', run_name, repo_dir, cfg, transport, remote)
    # Import the actual existing run's ordinary files, including environment records.
    index = {}
    for folder in sorted(ARTIFACT_ROOTS):
        for path in (run / folder).rglob('*'):
            if path.is_symlink():
                raise ValueError(f'Do not transfer symlinks: {path}')
            if path.is_file() and path != run / 'environment/session.json':
                relative = path.relative_to(run).as_posix(); _safe_local(run, relative)
                index[relative] = sha256_file(path)
    cfg['drive_handoff'] = {'schema': 1, 'notebook': '03', 'run_name': run_name, 'predecessor': '02',
        'stage_status': 'complete', 'transfer': 'pending', 'artifacts': index,
        'manifest': destination.relative_to(run).as_posix(), 'verified_existing_training': True}
    own = run / session_relative('03'); save_session(cfg, own)
    return context.retry()


def retry_handoff(notebook, *, run_name='acrima_chain_v1', artifact_root=DEFAULT_LOCAL_ROOT,
                   repo_dir='.', drive_root=DEFAULT_DRIVE_ROOT, secret_name='RCLONE_CONFIG',
                   rclone_binary='rclone', drive_folder_id=DEFAULT_DRIVE_FOLDER_ID, transport=None):
    run = Path(artifact_root).resolve() / 'runs' / _run_name(run_name)
    own = run / session_relative(notebook)
    if not own.is_file():
        raise FileNotFoundError(f'Local retry JSON missing: {own}')
    cfg = load_session(own)
    transport = transport or RcloneTransport(drive_root, secret_name, rclone_binary, drive_folder_id=drive_folder_id)
    return DriveRun(notebook, run_name, repo_dir, cfg, transport, remote_run_path(drive_root, run_name)).retry()

# Original workflow cell fingerprints: completion evidence, not copied implementation.
WORKFLOW_HASHES = {'00': ['6e347d2cc0e4135b95adc397910fe111d9a4764cc500b71ca2832ec6c7162812', '74b8da58b8b5b5e26d2e84b2b6c360e02cc2480af7dc4bc02cbe333070ec4f71', 'e73683cc198396f95a9d9aff79e5041e351ce03511480e0949f586e6754c304c'], '01': ['690fcaf777ebfd95f71c9158878918d494c3c99ebcd6d096a79efd051e22b553', '34c6d1dea32a4ebde8324ef5aacbfbef5d76d40e5a44a84594873c03dee2087e', 'cfb0f785e1ec73985dc609438fc59c62eb8c5f106b341d00e256256ba961294d', '72501f5a0898284a190de8963b8ad5492eea23c03eaabbfc753e0b579b7df3db', '7427f3523bd28409f082430d7d8df09e50e4dfedbd1c83ab1c90cb3daaea51ca', '253ccc8efb658ca15785d8189803c831207114caa7cf69682a8ba536838858cb', 'c0c5cf2494642c19ea6f2c46b42fd037baa693ec3cf6bf5b1fe0558f0c8f309e', 'a124ad596484261d11d1cd1db8a979fa24e50ea8b7edf829b05b557c943af84f'], '02': ['934120d3cbf08633d223d5f06e455da78a1311e0b2dc4cef29bad2354369da8f', '05665cd8c4882dc4cf64e1cc452c46bd917c9e6b66260907306115d464f806dd', '0023e9a7bbf1d40ca1c436053f8823f65fca60e5f4dce1613bd5e60f6b7bf346', '0ce0efe7322b8583e5d9a501c626dc837ed901478783fde42a0cde52fa1ccf8e', '1affab3964fafaf837793dfb052f9b8b86d9a5a61e3ebf8bf70d065f12573be4', 'd04e74b94b95a69770ae09f69655e7a901ad54e4ffd77cfeff90a66b172dbe51', 'ceea968783f70a43e947593814c4892a1ced13e4e0250c3c441ffa2453fba380'], '03': ['9d231b52fb94d706bd394a16ea9d6020ed9790e63af9c442fc90fca272b72de9', '51f60795f6182d60b74e0e528ec408778e69ff09496435f022b3cba267980bb7', 'dcac552b8832779c01b65a1b7d67f6fce038fe09fbbe5b8f1d712eac240dacf4', '3155e4c4b7ed724ae697b481e630f359328bc7e25c8e77b06be8ab92ffbd3505', '2ad0250d6ec53cdb0fe95597c35330992f0b3da38a455758f70cdaace48dc2f8', '72a8ec039d51f785ac69349296203e5e221862a7fc631e6cce5e69b696c74f5f', 'ba7fa2fb308d6dc49f4769c270665d94609b834cb5f348501cb31b26327f0bbe', '1c786f7d415e6b881f4f6c17357184fc34a90afc4010fd1e097564f91487a628'], '04': ['411cc57b1ee93bd58b571b93c3c31ea9c76cac7a2028f7f813e2b773cbb5266d', '1343ceba5dfd42604559078e873f80ff8ad81c0735e4ca8d9821051989dac34f', 'c1729d61fa9f69c79b88fb4cacdae698ecbe319dd231d8df274d3dd3e541b2b8', 'd7bc545099b23af82455eb5551abe386bd5f4f62ad645241c4c67aa2960fb206'], '05': ['87bd23118c7bce2d9ccbc82b33f76bcbf7bb06254d94060b040b2a308044d218', '6a7bf8126bea44d76d924b7ac689d189b2cf38bcf1a9e8448d1fc2e4f1c33226', 'bae0b2cec3f8b97a7fac1153670a7bad1b871b6e2171beb4737656454bf70433', '5e57f4cd979bcd1b6efb9700cf2a6d5d043d684ab7f2673a59091aece290c8c8', '9c757feb684339d98c296d597c57b3351d84f96f21cdce48bcda89f4e26f186d', '8b8a9e8156b4f7033a762cd0dba6d4d3c67eec5a9c5810433ce92c41abc0cdf1'], '06': ['7a387ded12300b120d6238f9871013204c2e2b15421f50e57b82d33e824ee389', 'eaf927bfe1b578f58a09b304efa43465662fd63156c24272ce52da3a1bbeca4b', '1f9ee05f358a17b94e8e3bb89b77be1e9be40c608796175c03e4ee2b5fdb88ee', '9326bb8edc818acaf18389d75500d5f2f7a0e3beec1014d685c4d8235844bfde'], '07': ['6d90e9b6198ad5d6320dca0884e8cf05162bb4dbe4adea1797dbddb03d4a81ef', '420874584bd2483308c168c310b0017d2596511e37536a0c7e39cd10fce3357f', '420874584bd2483308c168c310b0017d2596511e37536a0c7e39cd10fce3357f', '420874584bd2483308c168c310b0017d2596511e37536a0c7e39cd10fce3357f', '420874584bd2483308c168c310b0017d2596511e37536a0c7e39cd10fce3357f'], '08': ['f2f8bf0e4740afc0cab1e42ae9070d9b62fa01d183d7fd44f7e17d972387e333', '420874584bd2483308c168c310b0017d2596511e37536a0c7e39cd10fce3357f', '420874584bd2483308c168c310b0017d2596511e37536a0c7e39cd10fce3357f', '420874584bd2483308c168c310b0017d2596511e37536a0c7e39cd10fce3357f', '420874584bd2483308c168c310b0017d2596511e37536a0c7e39cd10fce3357f']}
