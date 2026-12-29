# Notebook 10 — one RIM-ONE DL U-Net baseline

This is a separate segmentation experiment under the existing private `gdrive:artifacts/runs/rimone_seg_v1/` run, not an ACRIMA model or ensemble member. [Notebook 10](../notebooks/10_unet_segmentation.ipynb) uses the current Base64 `RCLONE_CONFIG` transport and pinned checkout pattern. It never calls the 00–08 session-chain entry point. Notebook 09 and all classifier, ensemble, Grad-CAM and website code are unchanged. No measured retinal-model performance is supplied; actual training and final evaluation remain for your Kaggle run.

## Original references, exclusions and frozen assignments

Restore `sessions/09/session.json` and its two exact declared artifacts with copy/check and SHA-256 verification. The helper stages them under `/tmp/glaucoma_artifacts/runs/rimone_seg_v1/` without changing their bytes and rebinds relative image/mask paths to the current `rim-one-dl-research` attachment. It does not trust old absolute roots in JSON. Missing, conflicting or altered files stop processing.

Enable `ACCEPT_REFERENCE_EXCLUSIONS=True` only after reviewing this predefined rule: exclude exactly `r2_Im347`, `r2_Im357`, `r2_Im422`, `r2_Im427` (official train) and `r2_Im319` (official test), each for “cup is not contained in full disc”. The masks are neither repaired nor relabeled. The original 09 manifest remains 311 train/174 test; the separate exclusion log records these five IDs/reasons. Unexpected IDs, reasons or coverage stop rather than silently expanding the policy. Valid coverage must be 307 official training references and 173 official test references.

Seed 42 and `validation_fraction=0.15` split **only those 307 training images** into **260 train and 47 validation**. The saved assignments retain the original `official_split` and dataset-relative paths. Test IDs never move. An optional CSV containing `image_id,patient_id` is used only with `PATIENT_IDS_VERIFIED=True`; it must cover every included image. GroupShuffleSplit then separates verified patients, checks for overlap with official test, and reports the realized counts. No patient IDs are inferred. Without such annotations, this is explicitly image-level validation with unknown patient independence.

## Explainable baseline settings

- Default input: 512×512 RGB, one normalization to [0,1]; lower batch size from 4 if needed. Dimensions must be multiples of 8. Config changes require a new `EXPERIMENT_NAME`.
- Geometry: resize with preserved aspect ratio and zero padding. Integer reference classes use nearest-neighbor interpolation. Save original/resized dimensions and top/left offsets. Train/validation transforms are recorded before fitting; test transforms are recorded only during final evaluation.
- Classes: 0 background, 1 optic rim = full disc minus cup, 2 cup. Predicted full disc is rim OR cup. Reference masks must remain binary, aligned, nonempty and contained when loaded; reference vCDR is rechecked against the original manifest.
- Augmentation: seeded horizontal flip probability 0.5 and rotation ±10°, identically applied to training images/classes. RGB interpolation is linear, class interpolation nearest; background padding is zero. Validation/test never augment. Finite datasets retain the final partial batch.
- U-Net: encoder channels 16/32/64, bottleneck 128, symmetric upsampling with skip connections; each block has two 3×3 ReLU convolutions. Final 1×1 convolution gives three-class softmax. No pretrained encoder or weight download.
- Loss: mean sparse categorical cross-entropy over pixels plus one minus mean soft Dice for rim and cup, averaged per image. Adam starts at 0.001; full run maximum 50 epochs.
- Selection: maximize validation mean of hard-argmax full-disc Dice and cup Dice, equally weighted per image in the padded network grid. First best epoch wins. Early stopping patience 8; learning rate halves after 3 non-improving validation epochs, minimum 1e-6. Selection uses no test pixels. Loss/metrics are registered for [Keras serialization](https://www.tensorflow.org/guide/keras/serialization_and_saving).
- Prediction rule: fixed argmax; no class threshold search or postprocessing/component filtering. Remove padding, restore classes with nearest-neighbor resizing, and evaluate in original coordinates. Validation checkpoint scores and final original-coordinate scores need not match.

## Kaggle sequence and controls

Enable the existing Base64 `RCLONE_CONFIG` Secret checkbox for Notebook 10 and attach the authorized RIM-ONE DL research folders. Keep `RIMONE_IMAGE_ROOT=None` and `RIMONE_MASK_ROOT=None` for named-attachment discovery, or provide both explicit extracted roots. Keep the notebook's pinned checkout and configured private Drive folder. No real Kaggle/Drive run was performed for this notebook wiring change.

Run the eight sections in order: **1 Settings → 2 Kaggle checkout/runtime → 3 Restore/input roots → 4 optional new preparation → 5 selected diagnostic → 6 optional smoke/full training → 7 optional history/final test → 8 optional Drive save**. No fitting, final test or publishing is enabled by default. `DIAGNOSTIC='off'` leaves all diagnostics idle. Internal flags are derived in Settings before restore/input resolution. Rerun Settings and the diagnostic guard/import cell whenever changing the mode; do not edit internal flags.

| Work | Settings | Cells to run |
|---|---|---|
| Restore existing experiment | `RUN_KAGGLE_SETUP=True`, `RESTORE_SESSION09=True`, `RESTORE_TRAINED_RUN=True`, `ACCEPT_REFERENCE_EXCLUSIONS=True`; `PREPARE_EXPERIMENT=False` | Settings → checkout/runtime → restore; skip preparation |
| Prepare NEW experiment | Explicit `PREPARE_EXPERIMENT=True`, reviewed exclusion policy and session 09 | Sections 1–4; preparation never runs merely because a diagnostic is selected |
| Diagnostics | One `DIAGNOSTIC` value; normal smoke/full/test/plot/publishing flags False | Section 5 guard/import → selected action only |
| Original smoke | `DIAGNOSTIC='off'`, `RUN_SMOKE_TEST=True` | Section 6 original smoke cell; optional private contours |
| Full training | `DIAGNOSTIC='off'`, `RUN_FULL_TRAINING=True`; smoke/test disabled | Section 6 full-training cell; frozen assignments/settings |
| History/final evaluation | `DIAGNOSTIC='off'`; explicitly enable `SHOW_HISTORY` or `RUN_FINAL_TEST` as needed | Section 7; held-out evaluation is never diagnostic work |
| Production Drive save/retry | `DIAGNOSTIC='off'`, `PUBLISH_TO_DRIVE=True` | Section 8 only; reuse existing local artifacts, no refitting |

The original smoke path still selects six seeded valid TRAIN images (configurable 4–8), disables augmentation and uses up to the saved 100 epochs. Its measured mean disc/cup target remains 0.90, without assuming success. Original smoke/full artifacts, checkpoint selection, overwrite protection, final-test coverage and transfer-only retries are unchanged. Local research uses explicit roots and the original local handoffs; leave Kaggle setup and Drive flags off when unavailable.

## Artifacts and run protection

For `unet_v1`, the run contains:

```text
manifests/rimone_segmentation.csv                    original 09 CSV, unchanged
metrics/rimone_segmentation_validation.json          original 09 report, unchanged
sessions/09/session.json                             original verified source
manifests/unet_v1/assignments.csv                     exact train/validation/test assignments
manifests/unet_v1/excluded.csv                        five fixed exclusions
manifests/unet_v1/transforms.csv                      accessed training/validation transforms
environment/unet_v1/config.json                     model/loss/data policy and settings
checkpoints/segmentation/unet_v1/best.keras           validation-selected model
histories/unet_v1/{epochs.csv,history.json}           measured histories
metrics/unet_v1/training.json                        selected epoch/hash, TF/Keras versions/status
metrics/unet_v1/{test_per_image.csv,test.json}        optional final metrics and test transforms
sessions/10/session.json                             verified standalone handoff, predecessor 09
```

Any existing fitting directory/history/state blocks a new fit, including failed/partial attempts. Identical preparation is idempotent; changed settings/splits fail. Use a new experiment name for a new model. Checkpoint hashes, source-session/manifest hashes, config and exact assignment hashes bind selection and evaluation. Restoring completed training checks recorded artifact hashes; final evaluation reloads `best.keras` and verifies input/head shape. There is no implicit training resume. If training is interrupted, preserve the incomplete run for review and explicitly choose a new experiment name rather than overwrite it.

The final cell uses a fixed allowlist, uploads/checks artifacts first, rechecks local hashes, and publishes/verifies/read-backs session 10 last. It includes model weights, JSON/CSV records and original derived 09 tables only; raw images, reference PNG/TXT masks, archives, smoke weights and overlays are excluded. Remote copy never deletes files. A completed remote experiment cannot be downgraded or overwritten by a different set of files under the same experiment name; restore it or choose a new name. Fresh kernels should restore a previous training handoff to avoid needless fitting. Session status distinguishes `prepared`, `training_incomplete`, `trained` and `test_evaluated`, with separate training-attempted/completed and test-evaluated fields.

A failed transfer can be retried by rerunning only section 10. It never calls fitting or evaluation. This requires the same original local files to survive; `/tmp` is ephemeral. A previously published session may remain after a failed multi-file copy; recorded hashes prevent mismatched files being silently accepted. No multi-file atomic Drive transaction is claimed.

## Final metrics and limitations

Each of the 173 included official test images gets full-disc Dice, cup Dice, reference/predicted vCDR, vCDR absolute error, empty/unusable flags, and its recorded inverse transform. Dice is averaged over all included images; empty predictions against a nonempty reference score zero. vCDR uses inclusive vertical bounding-box heights in original coordinates. Empty/unusable predictions have no predicted vCDR or absolute error. Aggregate JSON reports their counts, **vCDR MAE denominator**, and `null` MAE if no usable predictions exist; unusable cases are never silently discarded from coverage. The excluded official test reference is separately disclosed, so coverage is always reported as **173/174**, not a complete official-test benchmark.

Per-image data and overlays remain private. Test overlays are post-hoc only and require recorded final evaluation first. In a restored, already evaluated run, set both `SHOW_PRIVATE_OVERLAYS=True` and `SHOW_TEST_OVERLAYS=True` to review them without rerunning evaluation. Final evaluation refuses an existing result, preventing accidental reruns/overwrites; review saved outputs instead. This is one single-dataset baseline with an explicitly filtered reference set and potentially image-level validation. It provides neither clinical validation nor evidence that a geometric vCDR estimate is diagnostic. No actual retinal-model metrics or successful real-data smoke convergence were fabricated.

## Development verification

Synthetic checks exercise class conversion, paired augmentation, nearest-neighbor masks, inverse geometry/vCDR, exact exclusions, deterministic split/test isolation, verified patient grouping, finite partial batches, validation augmentation guards, U-Net gradients/loss/metric serialization, fitting/checkpoint save/reload, smoke/full artifact separation, completed-run protection, original-coordinate test coverage/empty counts/MAE denominator, verified handoff restore and failed-upload retry. Synthetic TensorFlow updates and tiny fitting cycles are functional tests, not measured research performance. No real retinal training/evaluation or live Kaggle/Drive writes were performed during implementation.

A read-only live check of the configured private Drive on 21 December 2026 successfully restored and checksum/hash-verified the actual session 09 and its two declared metadata files. The original manifest had 485 rows and exactly the five expected exclusions; the fixed image-level split produced 260 train, 47 validation and 173 test assignments. The check used temporary local staging, fetched no raw images/masks, and made no remote writes. The local full suite passed 291 tests. Kaggle execution, real-data smoke convergence, baseline training and held-out segmentation performance remain unverified until explicitly run by the researcher.

## Training-only diagnostic controls

Restore the existing run with `PREPARE_EXPERIMENT=False`. Diagnostics use its frozen settings and TRAIN assignments. Set `DIAGNOSTIC`, rerun Settings and the **Diagnostic guard / round-trip** cell, then run only the action cell listed below. All normal smoke/full/test, normal plot and publishing flags must stay off. No mode automatically launches another mode. The guard/import cell reloads the checked-out helpers; it only runs a round trip when that mode is selected.

| DIAGNOSTIC | Required settings/evidence | Action cell after guard/import |
|---|---|---|
| `off` | none | none |
| `roundtrip` | `DEBUG_IMAGE_ID`, `DEBUG_TAG` | Diagnostic guard / round-trip |
| `one_image` | same image/tag as reviewed round trip; `ROUNDTRIP_REVIEWED=True`; epochs/LR | Baseline one-image |
| `weighted_one_image` | failed audited baseline; same image/tag, seed, epochs and LR; `DEBUG_CLASS_WEIGHTS` | Weighted one-image |
| `six_image` | passed matching one-image and reviewed round trip under `DEBUG_TAG`; matching `DEBUG_SIX_LOSS_MODE`, weights/LR | Generic six-image |
| `weighted_six_image` | passed `WEIGHTED_ONE_IMAGE_TAG`, reviewed source round trip, original six-ID smoke record; new output `DEBUG_TAG`; LR scale 0.1; up to 300 epochs | Dedicated weighted six-image |

**Immediate small-cup walkthrough:** restore `rimone_seg_v1` / `unet_v1` with preparation off. Set `DEBUG_IMAGE_ID='r3_N-74-L_left_half'`, a fresh `DEBUG_TAG` (for example `small_cup_lr01_v1`), `DEBUG_EPOCHS=300`, `DEBUG_LR_SCALE=0.1`. Select `roundtrip` and inspect the overlay, cup retention, class counts, Dice and vCDR difference. A vanished cup or shifted/clipped/rectangular restored reference must be investigated before fitting. Then select `one_image`, keep the same image/tag/budget/LR, and set `ROUNDTRIP_REVIEWED=True`. Only if either mask fails, select `weighted_one_image` with the same evidence, image/tag, seed, LR and 300-epoch budget and the existing `[1,1,4]` weights. Rerun Settings and guard/import after each mode change; run only that mode's fitting cell. Do not enable a six-image mode for this single-cup comparison.

**Evidence and geometry:** reference masks go through the real loader, letterbox and original-coordinate restoration; target IDs are background 0, rim 1, cup 2, and full disc is rim OR cup. Outputs live under `diagnostics/<experiment>/<DEBUG_TAG>/`, with separate `one_image`, `one_image_weighted`, `six_image` and `six_image_weighted` folders. Existing fits are never overwritten. A new LR comparison needs a new tag and round-trip review. Generic six-image checks use recorded IDs or the existing seeded selection and require the matching passed one-image loss/LR/weights.

**Post-update audit:** one forward pass immediately after each optimizer update on the exact frozen training tensor supplies cached hard labels, pixel counts, manual disc/cup Dice, restoration and panels. No checkpoint reload or second final evaluation is used. The ordinary Keras epoch Dice aggregates hard pre-update forwards; the baseline loss uses soft Dice. Inspect the per-image post-update curves; falling combined loss alone is not success. Weighted fallback changes only the diagnostic loss to true-class-weighted sparse CE, normalized by pixel weights, and verifies matching initial weights. Production architecture/loss/settings remain unchanged.

**Dedicated weighted six-image:** automatic report-only Drive restoration and explicit attached evidence paths remain supported. The exact original smoke record is still required; missing evidence stops training rather than inventing IDs. `DEBUG_TAG` must differ from the successful source tag. `DEBUG_EPOCHS=None` means 300 here. The helper enforces scale 0.1 / effective LR 0.0001, same weights/seed and augmentation off. Per-epoch selection maximizes the worst of all 12 hard disc/cup Dice, first tie; `best.keras`, tables and overlays refer to the same selected output. With batch size 4, epoch 150 is 300 updates/150 exposures per image; continue up to 300 epochs if needed for 300 exposures/600 updates. Mean Dice cannot establish simultaneous success.

Panels are private notebook output only. Diagnostic/smoke artifacts are not included in the normal production Drive save; `/tmp` can disappear. Preserve the needed evidence privately before ending a runtime. No diagnostic reads test pixels or authorizes a production change automatically.

### Immediate single-small-cup run

In section 1 use:

```python
RUN_KAGGLE_SETUP = True
RESTORE_SESSION09 = True
RESTORE_TRAINED_RUN = True
ACCEPT_REFERENCE_EXCLUSIONS = True
PREPARE_EXPERIMENT = False
KAGGLE_RUN_NAME = 'rimone_seg_v1'
EXPERIMENT_NAME = 'unet_v1'
DIAGNOSTIC = 'roundtrip'
DEBUG_IMAGE_ID = 'r3_N-74-L_left_half'
DEBUG_TAG = 'small_cup_lr01_v1'  # choose an unused tag
DEBUG_EPOCHS = 300
DEBUG_LR_SCALE = 0.1
ROUNDTRIP_REVIEWED = False
```

Leave standard smoke/full training, final testing, plots and publishing disabled. Run the first four code cells: Settings, checkout/runtime, restore/roots, preparation (a no-op with preparation off). Then run **Diagnostic guard / round-trip**. The ID must be in the restored frozen TRAIN assignments; the helper rejects otherwise.

After reviewing the reference/restored contours and cup retention, change only `DIAGNOSTIC='one_image'` and `ROUNDTRIP_REVIEWED=True`. Rerun Settings → diagnostic guard/import → **Baseline one-image**. Do not rerun restore or preparation in the same initialized kernel. This is a fresh baseline fit, 300 epochs at effective LR 0.0001, augmentation off.

If either mask fails, change only `DIAGNOSTIC='weighted_one_image'`. Rerun Settings → guard/import → **Weighted one-image**. Keep the same image, tag, seed, LR, 300-epoch budget and existing class weights `[1,1,4]`. The helper requires the failed audited baseline and reviewed round trip; successful weighted convergence is not presumed. It verifies the same initialization and leaves production settings untouched. Existing fit folders cannot be overwritten; a new comparison needs a new tag and its own baseline/round-trip evidence.

### Weighted-six evidence and private persistence

The dedicated `weighted_six_image` mode still requires the original six TRAIN IDs in `metrics/<EXPERIMENT_NAME>_smoke/training.json`; no missing record is fabricated. Keep `WEIGHTED_ONE_IMAGE_TAG` as the passed source, use `DEBUG_TAG` for a distinct new destination, and `DEBUG_EPOCHS=300` (or None for 300). This change intentionally does not relax the existing cohort, review, hash or success checks.

With `RESTORE_WEIGHTED_ONE_FROM_DRIVE=True`, a missing local weighted-one report is fetched and verified from the existing report-only location:

```text
gdrive:artifacts/runs/<RUN_NAME>/metrics/diagnostic_reports/<EXPERIMENT_NAME>/<WEIGHTED_ONE_IMAGE_TAG>/one_image_weighted/report.json
```

`WEIGHTED_ONE_REPORT_FILE`, `WEIGHTED_ROUNDTRIP_FILE` and `ORIGINAL_SMOKE_RECORD_FILE` still accept explicit original attached JSON paths. The existing staging helper validates provenance and refuses conflicting local evidence. A weighted-one report contains only one ID and cannot replace the original six-ID record. Unsaved `/tmp` diagnostic evidence cannot be restored merely from a production session; retain it privately before ending the runtime. The normal section 8 publisher still excludes diagnostics and smoke artifacts. This UI-only update adds neither automatic diagnostic uploads nor new transfer formats.

## Production loss: baseline or weighted CE

The production controls beside `SETTINGS` are `LOSS_MODE='baseline'` and `CLASS_WEIGHTS=None` by default. `prepare_experiment()` validates and saves the corresponding `settings.loss_mode` and `settings.class_weights` for new experiments. Existing configs missing those fields still mean baseline. Equivalent legacy configs are returned without rewriting their files or invalidating checkpoint hashes. Changing a saved experiment's loss/settings remains an error; use a new name.

| Saved mode | Loss used by smoke AND full training | Weights |
|---|---|---|
| `baseline` | Original sparse CE plus foreground soft Dice | `None` |
| `cup_weighted_ce` | Existing registered `WeightedSparseCE`, per-image weighted pixel CE normalized by pixel-weight sum; no Dice term | Exactly three positive finite values: background, optic rim, cup |

No new loss class or Keras registry name is introduced. Production and diagnostics share `unet_debug_losses.WeightedSparseCE`; that small module has no dependency on either caller and therefore needs no circular import. Keeping its registration preserves older custom-loss checkpoints. The normal `load_best()` evaluation entry point registers and validates the weighted loss during compiled checkpoint reload; baseline evaluation remains unchanged.

### New `unet_weighted_ce_v2` example

In the existing Settings cell, keep the standard Kaggle/Notebook 09 restore and reviewed exclusion policy, then set:

```python
EXPERIMENT_NAME = 'unet_weighted_ce_v2'
LOSS_MODE = 'cup_weighted_ce'
CLASS_WEIGHTS = [1.0, 1.0, 4.0]
DIAGNOSTIC = 'off'
PREPARE_EXPERIMENT = True
RUN_SMOKE_TEST = False
RUN_FULL_TRAINING = False
RUN_FINAL_TEST = False
PUBLISH_TO_DRIVE = False
```

`SETTINGS` now receives `loss_mode=LOSS_MODE, class_weights=CLASS_WEIGHTS`. Run Settings → runtime → restore/input roots → preparation. Inspect `environment/unet_weighted_ce_v2/config.json`: both fields must appear in its settings. This normal mode uses the existing U-Net split logic and evaluation protocol; it requires no SegFormer artifacts. Do not change an existing baseline config or use `unet_v1` for the weighted run. Keep the full-fit LR/epochs explicit in the existing `SETTINGS`; selecting a loss does not silently change them.

For weighted smoke, set `PREPARE_EXPERIMENT=False`, `RUN_SMOKE_TEST=True`, rerun Settings and run the original smoke cell. It uses the saved weighted settings, augmentation-off training examples, and a separate `*_smoke` directory. A completed smoke fit need not meet the overfit target. Keep full training/final testing off until review. When ready for a full run, disable smoke and explicitly enable the existing full-training flag; only the saved loss changes. Validation metrics, early stopping, checkpoint selection, original-coordinate test evaluation and test isolation remain unchanged.

### Optional compiled checkpoint preflight and frozen-source compatibility

`RUN_PREFLIGHT=True` separately tests the configured weighted U-Net on synthetic CPU tensors after preparation, with zero optimizer updates and no retinal/test reads. Keep smoke/full/test/publishing disabled for that cell. It verifies weighted configuration, compiled `.keras` save/reload, all weights and forward/loss equality; its report is `metrics/<experiment>/preflight.json`. It is a serialization check, not evidence of convergence. This ordinary weighted mode does not require a preflight gate or a SegFormer run.

The earlier explicit frozen-source profile remains available: set `SEGFORMER_ASSIGNMENTS='segformer_b0_v1'` and `RESTORE_SEGFORMER_ASSIGNMENTS=True` if you intentionally want to copy that verified assignment CSV instead of using the normal split path. Only metadata is restored, not source weights. Existing source-bound weighted configs keep their source/provenance checks and matching-preflight gate. Leave these optional source controls at their defaults (`None` / `False`) for the standalone v2 example.

Private Drive saving includes a preflight report if present. New weighted experiments use scoped `sessions/10/<experiment>/session.json` handoffs, preserving the baseline pointer. Legacy baseline handoffs remain readable; no saved experiment, checkpoint or Notebook 11 file is migrated or modified. Transfer-only retry, overwrite protection and fixed upload allowlists remain in place.

### Verification scope

Tests use only synthetic data. They verify baseline defaults and legacy-config preservation, valid/invalid mode/weight handling, weighted smoke and full-path loss selection, compiled checkpoint reload, and a fresh Python process loading `best.keras` through `load_best()` without importing diagnostic code first. The fresh process compares predictions with the parent and checks the recovered `WeightedSparseCE` and class weights. No real training, test evaluation or private Drive write is performed. Kaggle's actual TensorFlow/Keras/CUDA environment, memory use, optional Drive transfer and retinal overfit/full-fit behavior still require the user's opt-in run.

Local verification for this production-loss update: **400 repository tests passed**. Focused tests include invalid/positive finite weights, explicit baseline defaults, byte-preserving legacy config reuse, real synthetic weighted smoke optimizer updates, and fresh-process normal-path `best.keras` reload with matching predictions and class weights. Notebook 11, the U-Net architecture and the shared loss/diagnostic implementation were compared byte-for-byte with the prior main and are unchanged. No real retinal fit, held-out test evaluation or private Drive operation ran. Kaggle-specific TensorFlow/Keras/CUDA behavior and real-data convergence remain unverified.
