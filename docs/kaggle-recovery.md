# Kaggle-first execution and recovery

Every notebook 00–08 and `experiments/baselines/01_vgg_baseline.ipynb` uses identical startup cells and a shared named-run layout. Only configure the repository source, ACRIMA image mount, run name and optional snapshot mount. Colab and local kernels use the same helpers with an optional artifact-root override. All installation, ImageNet loading, real-data processing, training, final tests and export controls default off.

This change is tested in temporary Kaggle-like directories with synthetic images/models. No live Kaggle runtime, Dataset publication, Files persistence or hosted GPU recovery has been verified. No API uploader, shutdown upload, artifact publication or repository push is included.

## Settings used in every notebook

```python
# Online option: use a reviewed commit that CONTAINS the new bootstrap code.
REPOSITORY_SOURCE = "https://github.com/VDJ2824/glaucoma_detection.git"
REPOSITORY_REVISION = "FULL_40_CHARACTER_REVIEWED_COMMIT"
# Offline option instead:
REPOSITORY_SOURCE = "/kaggle/input/private-project-source/glaucoma-source.zip"
ACRIMA_DIR = "/kaggle/input/your-acrima-dataset/database"
RUN_NAME = "development"  # identical in every notebook and restored version
SNAPSHOT_MOUNT = None     # later: exact mounted private run ZIP
RUN_SETUP = True
INSTALL_DEPENDENCIES = False
```

A source ZIP contains code; a run snapshot contains private experiment state. Do not interchange them. Git acquisition requires a full pinned commit and explicit setup, preserves existing checkouts and never pulls/resets them. The default commit placeholder deliberately fails instead of silently using main. For online execution, pin a reviewed published commit containing these helpers. Offline execution uses the attached source archive.

Build the offline source archive locally without datasets, weights, `.env` or generated runs:

```bash
python scripts/package_source.py artifacts/source/glaucoma-source-v1.zip
```

Upload that code archive as a private input if desired. It includes an inventory of the exact working-tree files and the base Git revision; uncommitted source is represented by hashes, never mislabelled as a clean commit. Source extraction verifies the inventory when supplied and rejects unsafe ZIP paths and conflicts. Compatible installed packages are reused. If a dependency is missing, the error lists it. Explicit `INSTALL_DEPENDENCIES=True` installs the existing training requirements, then requests a kernel restart; disable installation after restart. Python 3.10–3.13 is supported through existing dependency markers. Model execution separately reports missing TensorFlow if it is unavailable.

## Common notebook cells

- **A — Settings:** source, input mount, run name, optional snapshot and flags.
- **B — Acquire source:** pinned online Git or attached offline ZIP; configure Colab Drive mounting explicitly if needed.
- **C — Activate/restore:** initialize a new session or verify and stage the selected snapshot before activating it. Session writes are atomic. `SESSION_FILE` is derived, never pasted per notebook.
- **D — Work:** only the current notebook's responsibilities, under independent explicit flags.
- **E — Export:** create a new private versioned snapshot at a recovery point before stopping.

The default writable Kaggle root is `/kaggle/working/glaucoma_artifacts/runs/<RUN_NAME>/`. `/kaggle/input` is read-only. A mount must name the actual image directory and a snapshot path must identify one ZIP unambiguously. A directory containing several ZIP versions is rejected; select the exact ZIP. Paths/outputs inside the dataset, conflicting runs and accidental renaming of a snapshot's run identity are rejected.

```text
runs/<RUN_NAME>/
  environment/
    session.json                 active resolved configuration and runtime bindings
    runtime.json                 stable run identity
    source.json                  original source provenance
    active-source.json           current kernel's source provenance
    project.yaml                 original central config at initialization/import
    baseline-vgg16.json           standalone baseline session, when applicable
    test-ledger.json              test access policy and known attempts
    restored.json                selected snapshot receipt
  manifests/                     original frozen CSV bytes
  checkpoints/core/<model>/<stage>/
  histories/<model>/<stage>/
  metrics/<model>/
  baselines/vgg16|vgg19/          checkpoints, histories, metrics; outside core paths
  phase4/<evaluation-name>/      04 handoff, 05 freeze and test attempt/completion
  heatmaps/phase5/<name>/         private 06 outputs, if generated
```

Snapshots are outside the live run, under `glaucoma_artifacts/snapshots/`, so an export never recursively includes previous exports.

## First run

Run A → B → C in any notebook with `RUN_SETUP=True`. No other notebook must have run in that kernel. A fresh run creates a saved session/config and source record without processing images. Experiment snapshot export requires a prepared/imported frozen manifest; a setup-only run without one cannot yet produce a complete experiment snapshot. Configure A identically when changing notebooks. Notebook 00 optionally runs `VERIFY_TENSORFLOW`; Kaggle supplies the device, and local CPU remains supported.

Notebook 01: opt into `RUN_EXPLORATION` and optional private `SHOW_SAMPLES` for distribution/dimension/duplicate/corruption analysis. Notebook 02: `RUN_PREPARATION=True` is allowed only when no manifest exists. Recovery never regenerates a split. For the already completed ACRIMA project, restore/import the original frozen manifest instead of preparing a new one. Check the original counts (493/106/106) and byte identity in the baseline path.

Notebook 03: set `MODEL_NAME` independently for each core model. `INSPECT_RECOVERY=True` prints new, resumable, complete or incomplete/corrupt for each model/stage. `RUN_STAGE1` and `RUN_STAGE2` trigger automatic verified reuse/resume/new-stage behavior. A fresh ImageNet Stage 1 additionally requires `ALLOW_IMAGENET_DOWNLOAD=True`; no cached/downloaded weights are requested by default. For offline construction set `WEIGHTS=None`, `BUILD_MODEL=True`, `RUN_FORWARD_SMOKE=True`; this remains synthetic and does not enable fit. Keep ImageNet initialization for actual transfer learning.

VGG: use its dedicated notebook with `BASELINE_MODEL="vgg16"` (or later `"vgg19"`), `VERIFY_FROZEN_MANIFEST=True`, then `RUN_STAGE1` / `RUN_STAGE2`. It uses the same named run, but writes only the standalone baseline directory and persists its own context automatically. `RUN_OFFLINE_SMOKE` is separate. `RUN_TEST` is a separate execution with training disabled. Baseline architectures, sparse targets, VGG preprocessing and original trainability windows are unchanged; see the baseline guide.

## Save before stopping

Finish the current training epoch and return from fit, or deliberately interrupt after a committed epoch. Do not export concurrently with training. Set in A:

```python
EXPORT_SNAPSHOT = True
SNAPSHOT_VERSION = "mobilenet-stage1-epoch04-v1"  # new unique name every time
INCLUDE_GRADCAM_IN_SNAPSHOT = False
```

Run **E**. It verifies stage recovery, training contracts, Phase 4 prediction handoffs/frozen configuration, checks all included file hashes, writes a temporary archive, re-verifies it, and atomically promotes a new versioned ZIP. A failed export does not replace any previous snapshot. Existing ZIP filenames are refused. A training lock blocks export while fit is active; a stale lock from an abrupt process death needs explicit inspection (verify committed state, ensure no fit is running, preserve the stale record before removing it). No automatic kernel-shutdown handler is relied upon.

Included: resolved session/config, source revision/archive identity, canonical frozen manifest, contracts, state, best/last models including optimizer state, epoch CSV/JSON, measured summaries, selections, aggregate plots, Notebook 04 cached predictions/provenance, Notebook 05 weights/threshold and test markers, and applicable baseline records. Per-image predictions are private. Notebook 06 maps/overlays/panels are included **only** when `INCLUDE_GRADCAM_IN_SNAPSHOT=True`; this may bundle retinal imagery. Raw input images, credentials, unrelated files, package caches, source ZIPs and temporary/uncommitted epoch outputs are excluded. Credential-like JSON/YAML fields cause export to fail rather than leak them.

A successfully created ZIP is still only a **local working file**. Durable manual workflows:

1. Download the completed ZIP and retain its returned SHA-256 independently. Create a **private** Kaggle Dataset containing that versioned ZIP, or add a new version to your existing private run Dataset. Retain previous versions and filenames. Confirm the uploaded version/file and independently compare the downloaded hash before reporting it durable.
2. Alternatively, capture the produced ZIP in saved notebook outputs and verify it from that saved version's Output/Files browser, then attach that explicit saved output as an input in the next notebook. Do not assume a notebook-only/quick save captures arbitrary working files. If capture requires Save & Run All, that execution must restore a previously mounted durable snapshot first, then explicitly export a new version.
3. Reattach the private Dataset version or saved notebook output through Kaggle inputs and select the exact versioned ZIP path. Test a fresh kernel restore before deleting any earlier backup.

If your Kaggle UI offers Files persistence, it can make same-notebook restarts convenient; inspect the actual files after restart. Treat it as a convenience, not as a verified cross-notebook or disaster-recovery guarantee. Unsaved work is not durable. Kaggle UI labels/options may vary. See [official Notebook documentation](https://www.kaggle.com/docs/notebooks) and [Dataset documentation](https://www.kaggle.com/docs/datasets); no live UI/publication behavior was verified here.

## Recover the same notebook, another notebook, or a lost working directory

With a surviving working run: set the same A settings, leave `SNAPSHOT_MOUNT=None`, and run B → C. Existing identity/session is reused; original data remains read-only. Enable recovery inspection before work.

After loss of `/kaggle/working`, or in a different notebook/kernel: attach the source and private snapshot, then set `SNAPSHOT_MOUNT="/kaggle/input/.../development-version.zip"` and run A → B → C. Every inventory member is checked **before activation**. Restore stages into a temporary directory and atomically activates only a verified complete snapshot. Corrupt/partial archives, wrong run names and conflicting nonempty targets fail without replacing usable outputs. Repeat restores of the same snapshot are idempotent and preserve newer local outputs. To inspect a different snapshot version, use a separate empty ARTIFACT_ROOT with the same RUN_NAME; never merge versions by hand.

Canonical manifest bytes and sealed records are not rewritten. Runtime bindings map original run/checkpoint roots and image basenames to current mounts. Training uses original canonical rows for contract checks and a physical view for pixel loading. This extends `relocate_frozen_session(..., preserve_manifest=True)` without changing its existing derived-CSV behavior for legacy callers. Saved baseline contexts keep their original scientific settings. Genuine head/preprocessing/labels/manifest/contract/checkpoint mismatches still fail.

State behavior:

| Status | Action |
| --- | --- |
| new | Fresh explicitly enabled Stage 1, or Stage 2 from a verified completed Stage 1 |
| resumable | Restore last committed epoch, optimizer and callback/history state automatically |
| complete | Verify/reuse best checkpoint; no repeat fit |
| incomplete/corrupt | Preserve evidence; restore a previous verified snapshot into separate empty storage; never delete files to force a new run |

The published recovery CSV is reconstructed from committed history after the learning-rate callback; a transient CSVLogger line may differ until publication. The learning-rate schedule and all archived historical CSVs are unchanged. New epochs are immutable checksummed generations containing last/best checkpoints, history, CSV and state, activated with one atomic recovery pointer. Two completed generations are retained locally. Compatibility best/last/state files are published from that commit and can be repaired from it if publication failed. The original training contract is not overwritten on resume; the resumed environment is recorded separately. Legacy checkpoints remain supported when their state, history, contract, ZIP integrity and optimizer state are consistent. Missing legacy files cannot be reconstructed by guessing.

## 04 → 05 → 06 in separate kernels

04: restore all original selected models and the frozen manifest, opt into `RUN_MODEL_VALIDATION`, then export a completed handoff snapshot. Individual validation reports and original scores remain unchanged.

05: restore that exact snapshot with the same run/evaluation names. `RUN_ENSEMBLE_LEARNING` reuses 04 predictions without CNN inference, freezes the original search/threshold protocol and writes the six-method reports. Export before final test. Disable ensemble learning before a separate `RUN_FINAL_TEST` opt-in. After testing, export again including test-start/completion records.

06: restore the post-evaluation snapshot, including all selected model checkpoints and private prediction files. Validation explanations can run after freezing; test explanations additionally require matching test completion and `ALLOW_TEST_ANALYSIS=True`. They are post-hoc only. Enable `RUN_GRADCAM` deliberately and include maps in the next snapshot only when required. Original geometry, target classes, fusion semantics and limitations are unchanged.

07/08: shared setup/restore/export are usable, while cross-dataset validation and TensorFlow.js conversion remain clearly scaffolded.

### Final-test access and older snapshots

A local test-start marker alone cannot detect an attempt made **after** an older snapshot was created if that newer state was lost. No offline implementation can establish that fact automatically. Every restored/legacy run therefore starts with test policy **requires_resolution**, even if an older ZIP has no test marker. The shared ledger preserves known attempts, and original Phase 4/VGG one-attempt directory gates still apply. Restoring onto a surviving newer run does not overwrite its evidence.

Before enabling any new final test, audit independently saved Dataset/notebook versions and the original run's records. If an attempt already occurred, restore that consumed version and reuse its results; do not authorize another attempt. If the audit establishes an unused protocol, explicitly record the resolution in A and run C:

```python
RESOLVE_TEST_HISTORY = True
TEST_HISTORY_CONFIRMATION = "I audited all private run versions and resolved unrecorded test attempts"
TEST_HISTORY_EVIDENCE = "Identify the independently saved versions and what establishes this protocol is unused."
```

This is an explicit user resolution, not cryptographic proof. Disable the flag afterward and preserve the resolution in subsequent snapshots. Without sufficient evidence leave the gate blocked. Known consumed protocols cannot be reopened by that resolution. No threshold, weight or model tuning is permitted using test outcomes.

## Legacy run import and CLI

Existing core-session/run layouts can be imported read-only without manual directory reconstruction. Select the full source run, original session and (if applicable) its separate standalone baselines root:

```bash
python scripts/run_snapshot.py import-legacy /kaggle/input/prior-run/runs/development \
  --session /kaggle/input/prior-run/runs/development/environment/session.json \
  --artifact-root /kaggle/working/legacy_import --run-name development \
  --baseline-root /kaggle/input/prior-baselines/baselines
python scripts/run_snapshot.py export /kaggle/working/legacy_import/runs/development \
  /kaggle/working/development-import-v1.zip
```

The importer preserves the original identity, configuration/contracts and frozen manifest and rejects partial/corrupt stages. Missing source provenance is marked unknown, never fabricated. It does not copy raw images. Baseline contexts are reconstructed from their actual saved contracts, not guessed hyperparameters. Restore the resulting ZIP through C into the standard named-run root. A session JSON alone cannot restore checkpoints/history and is rejected as a complete recovery source.

```bash
python scripts/run_snapshot.py verify /kaggle/input/private-run/development-v1.zip
python scripts/run_snapshot.py restore /kaggle/input/private-run/development-v1.zip \
  --artifact-root /kaggle/working/glaucoma_artifacts --run-name development \
  --image-root /kaggle/input/acrima/database
python scripts/train_core.py --run-name development --acrima-dir /kaggle/input/acrima/database \
  --model mobilenet_v2 --stage stage1 --enable-training --allow-imagenet-download
python scripts/train_baseline.py --run-name development --acrima-dir /kaggle/input/acrima/database \
  --model vgg16 --stage stage1 --enable-training --allow-imagenet-download
python scripts/evaluate.py --run-name development --acrima-dir /kaggle/input/acrima/database \
  --stage ensemble --enable-execution
```

All named-run commands accept `--snapshot` and `--artifact-root`; old explicit `--session` invocation remains supported. No CLI publishes artifacts. Current checkpoint paths/recovery status are derived from the run, not supplied per notebook.

## Local verification and live smoke checklist

Tests simulate read-only snapshot files, empty writable directories, remounted synthetic images, corrupt archives, target conflicts, immutable epoch writes, legacy import, standalone VGG state, optimizer recovery, completed-stage reuse, 04→05→06 and older-snapshot test blocking. Both experiment archive verifiers must pass. This is not a live Kaggle validation.

On Kaggle, verify: (1) offline source extraction or pinned online checkout; (2) bootstrap creates only the selected working run; (3) inspect a real completed stage without fitting; (4) export a unique private ZIP and independently save/hash-check it; (5) a fresh kernel restores it with the same manifest hash and stage status; (6) Notebook 05 reuses 04 scores and 06 finds original models; (7) restored final tests remain blocked pending explicit audit. Do not use real test evaluation as a bootstrap smoke test.
