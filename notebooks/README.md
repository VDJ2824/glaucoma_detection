# Shared Kaggle-first notebooks

Every notebook 00–08 uses the same A–E startup/work/export cells. The standalone [VGG notebook](../experiments/baselines/01_vgg_baseline.ipynb) shares the runtime but keeps baseline artifacts separate.

Read [the complete Kaggle execution and recovery guide](../docs/kaggle-recovery.md) for exact settings, private snapshot save/reattach steps, legacy import and CLI invocation.

| Notebook | Responsibility |
| --- | --- |
| 00 | Shared setup, optional TensorFlow/GPU verification, saved named run |
| 01 | Opt-in class/dimension/sample and duplicate/corruption exploration |
| 02 | Opt-in initial preparation only; refuses to overwrite an existing frozen manifest |
| 03 | Independent core training with verified new/resume/completed-reuse status |
| 04 | Selected checkpoint verification, individual validation predictions and reports |
| 05 | Cached-score ensemble selection/freeze and separate guarded final test |
| 06 | Private individual Grad-CAM, equal/frozen-weight fusion and panels |
| 07 | Setup/restore/export works; cross-dataset validation remains scaffolded |
| 08 | Setup/restore/export works; TensorFlow.js conversion remains scaffolded |

In A set REPOSITORY_SOURCE (pinned Git or attached offline source ZIP), ACRIMA_DIR, RUN_NAME, optional SNAPSHOT_MOUNT, and RUN_SETUP=True. B acquires source. C initializes/restores `/kaggle/working/glaucoma_artifacts/runs/<RUN_NAME>/environment/session.json` before D's explicitly enabled work. E exports a new private versioned ZIP with EXPORT_SNAPSHOT=True. All execution/installation/download/export flags default off. No per-notebook session path is pasted. Local/Colab use the same settings with an explicit ARTIFACT_ROOT; mount Drive only when requested.

Before stopping, export at a completed epoch/evaluation point, then independently save and verify the ZIP through a private Kaggle Dataset version or saved notebook outputs. Files persistence is a convenience, not a durable backup claim. Save & Run All starts separately: attach a durable snapshot and keep RUN_SETUP=True so C restores before D. Never rely on shutdown uploads or assume unsaved working files are durable.

After a lost working directory, attach source and exact private run ZIP and run A→B→C in the same or any later notebook. Restore verifies all inventory hashes before activation, preserves canonical CSV/contract/frozen bytes, and rebinds physical mounts. Partial/conflicting restores fail without replacing usable data. Original test gates and known consumed attempts survive. Restored runs additionally require explicit test-history resolution because an older snapshot cannot prove no later attempt occurred. See the guide before enabling a final test.

Training order remains 00→01→02→03→04→05 validation/freeze→05 separate test→06→07→08. For the existing completed project, restore the original manifest/models instead of running 02. VGG is optional and outside this core sequence. Keep retinal images, predictions, model weights, snapshots, overlays and executed outputs private. All notebooks in Git remain output-free.
