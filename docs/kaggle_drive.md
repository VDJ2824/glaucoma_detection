# Kaggle execution with private Google Drive run storage

The Drive base is your supplied [acrima folder](https://drive.google.com/drive/folders/1KQv6urPyguduQPK-JNpZNBXS1ivnkero). Every notebook sets `KAGGLE_DRIVE_FOLDER_ID = "1KQv6urPyguduQPK-JNpZNBXS1ivnkero"` and `KAGGLE_DRIVE_ROOT = "gdrive:artifacts/runs"`. The helper overrides `root_folder_id` only in its ephemeral rclone config, so paths resolve inside that exact folder without relying on its displayed name. Your original Secret/local rclone config is not modified. New files go under **acrima/artifacts/runs/<RUN_NAME>/**; existing folder contents and images are not moved or deleted. The folder URL supplies a destination, not authorization; the account configured in the Secret must have access.

The Kaggle notebooks 00–08 use `src/glaucoma/utils/drive_handoff.py`. ACRIMA images remain in the existing read-only Kaggle attachment. Ordinary run files are temporarily staged under `/tmp/glaucoma_artifacts/runs/<RUN_NAME>` and copied to `gdrive:artifacts/runs/<RUN_NAME>`. Nothing creates a public Dataset, changes Drive visibility, deletes remote files, downloads a dataset, or starts training. There is no custom snapshot/archive format.

The helper is part of the repository. All nine notebooks pin helper/source revision `38f93fea2d5386d59e81a35a7ec26607cfa618b8`, which contains the shared module. A clean checkout that predates the helper can fetch and advance to the configured revision; local edits, different origins and divergent source history are preserved and reported instead of reset. Explicit commit pins are never silently replaced with another revision. The original scientific modules, flags and workflow cells are preserved. Colab checks/mounts have been removed from hosted setup. Private Drive is the persistent destination; `/tmp` is temporary staging, not persistent storage. Checkpoints need a real local filesystem path while training: an rclone `gdrive:` address is not a Python filesystem path. Final handoffs upload and verify them on Drive; local-only work can be lost if the runtime ends before a successful handoff.

## One-time authentication and runtime setup

1. On your trusted local computer, install [rclone](https://rclone.org/install/) and run `rclone config`. Create a Google Drive remote named `gdrive`, complete its browser authorization and select your private Drive. An existing preconfigured remote can be used; change `KAGGLE_DRIVE_ROOT` consistently if its name differs. Verify the intended private folder with `rclone lsd gdrive:artifacts/runs --drive-root-folder-id 1KQv6urPyguduQPK-JNpZNBXS1ivnkero` (a new folder may not exist yet).
2. Use `rclone config file` locally to locate the INI. Store the **actual complete, unencrypted INI content** in a Kaggle Secret named `RCLONE_CONFIG`, and enable access to that Secret for each notebook. If pasting removes line breaks, the helper also accepts `base64:` followed by the Base64 encoding of the complete file. On macOS, copy this single-line value without displaying credentials using `python3 -c 'import base64,pathlib; print("base64:" + base64.b64encode(pathlib.Path("~/.config/rclone/rclone.conf").expanduser().read_bytes()).decode(), end="")' | pbcopy`. Base64 is encoding, not encryption: keep this value in Secrets only. Do not paste it into code, logs, Git, or notebook output. The helper accepts a configured `type = drive` remote. It creates a temporary 0600 credential file under runtime temporary storage, then removes it after every operation. OAuth token updates stay there, not in run artifacts. Reauthorize the remote/update the Secret if authorization expires.
3. Each fresh Kaggle runtime needs Internet for Drive/Git. When `RUN_KAGGLE_SETUP` is enabled, the shared helper installs a missing rclone using apt-get if `KAGGLE_INSTALL_RCLONE = True`. Existing binaries are reused. Set that setting to `False` to manage installation yourself, or attach a trusted executable and set `RCLONE_BINARY` to its exact path. Installation failures identify the failed command before any transfer. Keep the runtime's working TensorFlow stack.
4. Attach ACRIMA as before. All notebooks use `KAGGLE_RUN_NAME = "acrima_chain_v1"` by default. Set the actual `KAGGLE_ACRIMA_DIR`, the same reviewed source revision, and `KAGGLE_DRIVE_ROOT`. Enable `RUN_KAGGLE_SETUP` after configuration. All existing scientific execution flags retain their defaults.

The helper uses [`rclone copy`](https://rclone.org/commands/rclone_copy/) with checksum comparison; copy does not delete unrelated destination files. [`rclone check --one-way`](https://rclone.org/commands/rclone_check/) verifies source files against their counterparts (including Drive binary-file hashes). It never uses sync/delete/purge or size-only verification. Session metadata also records SHA-256 for exact byte checking during restore.

## Verify your existing 03 → 04 run before doing any new work

These commands are intended for the actual existing private Kaggle files. Local synthetic tests do **not** establish that those files still exist. Nothing below calls fitting, prediction, augmentation, splitting, checkpoint selection writes or ensemble tuning.

For migration only, the example below reads an already-trained run from its old `/kaggle/working` location. New notebook runs stage under `/tmp/glaucoma_artifacts`; pass that run path instead when applicable. In your still-running Notebook 03 runtime, after importing the reviewed helper, use:

```python
from glaucoma.utils.drive_handoff import upload_existing_training_run

upload_existing_training_run(
    "/kaggle/working/glaucoma_artifacts/runs/acrima_chain_v1",
    repo_dir="/tmp/glaucoma_detection",  # actual reviewed checkout containing the helper
    dataset_root="/kaggle/input/datasets/varimadudeja/acrima-project-data/acrima-project-data/database",
    run_name="acrima_chain_v1",
    drive_root="gdrive:artifacts/runs",
    secret_name="RCLONE_CONFIG",
    load_models=True,  # load and verify the selected Keras models; never train/infer
    # manifest_path="/exact/path/to/the/original/frozen/acrima_metadata.csv",
    # session_file="/exact/path/to/the/original/session.json",
)
```

The run must contain **all three** core models under `checkpoints/core/<model>/<stage>/`. For each model, both stages require `best.keras`, `last.keras`, `state.json`, `contract.json`, epoch CSV and JSON history, plus `metrics/<model>/selection.json`. If models were trained in different locations, select/stage their original files into that ordinary layout first; do not edit contracts/selections to conceal a mismatch. Supply `manifest_path` if the session's original manifest path is unavailable. The importer copies that explicitly selected CSV byte-for-byte into `manifests/`; it never rewrites CSV image paths or split assignments.

Verification uses the existing selection/recovery/checkpoint utilities. It checks both completed stages, actual file presence, stored contract hashes, the canonical training/validation manifest digest, configuration compatibility, and the recorded best-stage/epoch/loss selection. `load_models=True` additionally opens the three selected `.keras` models and checks identity/backbone/head compatibility, then releases them. All best/last files are transferred and integrity-checked; nonselected model graphs are not separately loaded. A mismatched manifest, path, missing file or contract is reported explicitly; no automatic retraining/relocation bypass occurs. Original checkpoint, state, contract, selection and CSV bytes remain unchanged.

The importer publishes `sessions/03/session.json` **only after** the existing run's artifacts upload and verify. Its recorded stage status is complete only after real-file verification succeeds. This is an explicit migration entry point for the already-trained run; it does not require recreating sessions 00–02. Normal notebook startup still follows the strict sequence below.

In a **fresh Notebook 04 runtime**, configure the same run and Drive root, install/attach rclone, attach the same original images, and run its existing startup cell with `RUN_KAGGLE_SETUP=True`. Startup requires the exact Drive session 03, restores its declared files into the writable local run, checks every recorded file hash, and automatically runs training-file/contract verification. Then, for explicit Keras/archived-record verification without inference:

```python
from pathlib import Path

records = {
    "mobilenet_v2": _kg_repo / "docs/experiments/mobilenet_v2_kaggle_2026-11-26/metrics/selection.json",
    "efficientnet_b0": _kg_repo / "docs/experiments/efficientnet_b0_kaggle_2026-11-27/metrics/selection.json",
    "resnet50": _kg_repo / "docs/experiments/resnet50_kaggle_2026-11-27/metrics/selection.json",
}
verified = _kg_drive.verify_training_handoff(expected_records=records, load_models=True)
for name, record in verified.items():
    print(name, record["path"], record["checkpoint_sha256"], record["contract_hash"])
```

If your existing training run intentionally differs from the archived experiments, the explicit archived-record check reports that mismatch; never change records or fabricate agreement. The original Notebook 04 evaluation continues using its original archived-reference checks when explicitly enabled. Historical absolute paths inside selection files are preserved; actual selected-file locations are resolved through the current run layout. Manifest image paths are not rewritten, so incompatible training-path/contract digests still fail explicitly. Runtime filesystem relocation alone cannot justify altering a training contract.

## Session sequence and required files

| Notebook | Exact config source | Other required/readable earlier run files | Handoff outputs |
|---|---|---|---|
| 00 | None: fresh YAML configuration | None: no manifest or checkpoints | Environment records; session 00 |
| 01 | `sessions/00/session.json` | Declared environment records | Optional exploration summaries; session 01 |
| 02 | `sessions/01/session.json` | Declared earlier files | Frozen manifest and validation report if preparation ran; session 02 |
| 03 | `sessions/02/session.json` | Original frozen manifest from 02 | Independently trained core-model checkpoints, contracts, states, histories, metrics, selection records; session 03 |
| 04 | `sessions/03/session.json` | Original frozen manifest plus all three core models' complete training artifacts | Individual validation predictions/provenance, metrics, plots; session 04 |
| 05 | `sessions/04/session.json` | Validation predictions/provenance; original manifest/checkpoints for optional final test | Frozen ensemble configuration, validation comparisons and optional gated test artifacts; session 05 |
| 06 | `sessions/05/session.json` | Frozen ensemble and saved predictions, original manifest/core checkpoints | Private Grad-CAM metadata/heatmaps/panels; session 06 |
| 07 | `sessions/06/session.json` | Declared earlier files | Scaffold status; session 07 |
| 08 | `sessions/07/session.json` | Declared earlier files | Scaffold status; session 08 |

Paths in this table are relative to `gdrive:artifacts/runs/<RUN_NAME>/`. Each session declares its verified run artifacts and their original relative paths. Restore stages those files, preserving bytes, into the writable Kaggle run before original cells read them. It rejects conflicting local files instead of overwriting newer work. Staging a predecessor's declared files can involve multiple large checkpoints; enough Kaggle disk space and transfer time are needed. Existing session JSONs in the Kaggle Dataset and a notebook's own previous session are never config fallbacks. Missing predecessors name the exact Drive path and producing notebook. Use a new run name for a genuinely new experiment.

Skipped training/evaluation remains skipped in session metadata. A saved session is not a claim of scientific completion; 07/08 remain scaffolds. Notebook 03 also lists/stages ordinary checkpoint/history/metric files already present in this same Drive run, so independent model runs retain earlier models. This does not load another session’s configuration: 03 still reads only session 02, and partial existing files are not promoted to completed training. Original resume flags and trainer contract checks still apply. A skipped 02 with no existing frozen manifest cannot supply the manifest required by 03, and a partial single-model 03 cannot satisfy 04's three-core-model preflight. Optional final test and test explanation flags remain separate and disabled by default. Private image-linked files remain on private Drive/working storage, not in Git.

## Upload ordering, failures and retry

The final cell calls `_kg_drive.finish(globals())`. It records current scientific status and prepares a local `sessions/<ID>/session.json`, copies ordinary run files, checks them on Drive, verifies local files did not change during transfer, and **then** copies/checks the notebook's session JSON. It re-downloads that individual JSON to verify agreement before reporting success. Earlier sessions/unrelated files are never deleted. There is no claim of a multi-file atomic Drive transaction: a previous session whose referenced files changed during a failed retry is rejected by restore's recorded-hash checks, so it cannot silently become a usable new handoff.

A transfer error names the failed operation and rclone exit/available HTTP status, without emitting raw stdout/stderr, tokens, signed URLs or config contents. The local pending JSON and artifacts are retained. In the same kernel:

```python
_kg_drive.retry()  # transfers only; does not repeat notebook work
```

For a retry after a kernel restart, the **same original local files must still exist** (otherwise recover them first; do not claim they persisted). After importing the helper:

```python
from glaucoma.utils.drive_handoff import retry_handoff
retry_handoff("03", run_name="acrima_chain_v1",
              drive_root="gdrive:artifacts/runs")
```

For an old-run migration whose files still live under `/kaggle/working/glaucoma_artifacts`, pass `artifact_root="/kaggle/working/glaucoma_artifacts"` explicitly to `retry_handoff`. New runs default to `/tmp/glaucoma_artifacts`.

Retry uses the prepared local JSON and its exact artifact hashes. It refuses missing/changed local files instead of silently substituting a different training result. It never calls training/evaluation. If a session upload failed after artifacts succeeded, retry safely checks/copies again without deleting earlier sessions.

## Verification scope for this implementation

- Local: strict 00 → 01 → 02 dependency tests; scientific notebook-cell/flag preservation (hosted setup and related guidance intentionally changed to remove Colab); mocked artifact/session upload ordering and failures; retry without scientific calls; manifest byte preservation; fake Drive restore conflicts/tampering; credential-file permissions/cleanup and redacted subprocess failures; synthetic three-core-model contracts and 03 → fresh 04 verification using the existing verifier. Synthetic `.keras` byte stubs are not trained models and are not loaded as Keras graphs.
- Not executed on Kaggle/real Drive here: actual rclone authentication/network transfers, the existing private trained files, or real Keras checkpoint loading. No `.keras` files were available in this workspace. Run the two short real-file verification steps above to establish the live 03 → 04 result. No training, dataset download, actual Drive mutation, frozen-split change, or experimental result generation was performed during development.

## Encoded-secret notebook execution

Keep the existing single-line `base64:` value in `RCLONE_CONFIG` and enable it for every notebook. No notebook decoder patch or manual retry cell is required. Enable `RUN_KAGGLE_SETUP`, run the original workflow cells in order, then run the final handoff cell. It prints the verified destination and actual stage status. Notebook 00 creates fresh configuration; 01–08 restore only their exact predecessor session before work. If a transfer fails, run `_kg_drive.retry()` to reuse local files; use `_kg_drive.finish(globals())` after additional workflow cells to refresh the status. Re-running setup creates a new workflow observer, so complete the original workflow cells after setup. Keep 07/08 as scaffolds.

All notebooks explicitly set `KAGGLE_RCLONE_SECRET_FORMAT = "base64"` before their first Drive operation. The secret may include the `base64:` prefix or just the encoded file; surrounding whitespace and Base64 line wrapping are accepted. Keep `RCLONE_CONFIG` enabled separately for each notebook. Errors distinguish reading the Secret, decoding Base64, and parsing the decoded INI. Raw multiline INI remains available to existing helper callers via `secret_format="auto"` or `"ini"`; no workflow configuration is changed.

## Independent RIM-ONE experiment (Notebook 09)

[Notebook 09 setup and verification](rimone_segmentation.md) uses the same pinned-checkout pattern, private Drive folder, Base64 Secret and rclone copy/check primitives, but starts a separate `rimone_seg_v1` run. It does not call `start_notebook("09")` or read session 08. Its opt-in final cell saves derived segmentation tables and a standalone session only; raw images, masks, archives and displayed overlays are excluded. The existing 00–08 ACRIMA chain is unchanged.
