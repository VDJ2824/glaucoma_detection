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

## Kaggle sequence and flags

Enable the existing `RCLONE_CONFIG` Secret checkbox for Notebook 10 and attach the same authorized extracted research folders. Leave `RIMONE_IMAGE_ROOT=None` and `RIMONE_MASK_ROOT=None` for your named attachment, or set both explicit paths. Keep `KAGGLE_RUN_NAME='rimone_seg_v1'`, `EXPERIMENT_NAME='unet_v1'`, the notebook's reviewed pinned revision and configured Drive folder. The code prepares a missing rclone only when a transfer is requested. Use the runtime's working TensorFlow; the implementation was tested locally with TensorFlow 2.20.0. Kaggle/Python 3.13 with 2.21 uses the same public APIs, but no live 2.21/Kaggle run was performed during implementation.

Run notebook sections in numerical order. Every scientific/restore/save flag defaults False.

| Stage | Enable | Keep disabled | Cells/sections to run |
|---|---|---|---|
| Restore and prepare | `RUN_KAGGLE_SETUP`, `RESTORE_SESSION09`, `ACCEPT_REFERENCE_EXCLUSIONS`, `PREPARE_EXPERIMENT` | Both training flags, `RUN_FINAL_TEST`, `PUBLISH_TO_DRIVE` | 1 settings → 2 checkout → 3 restore → 4 freeze; read 5 model explanation |
| Smoke | Above plus `RUN_SMOKE_TEST`, optionally `SHOW_PRIVATE_OVERLAYS` | `RUN_FULL_TRAINING`, `RUN_FINAL_TEST` | Through 6 smoke; inspect target result and training contours |
| Full training, same kernel | `RUN_FULL_TRAINING`, optionally `SHOW_HISTORY` | Set `RUN_SMOKE_TEST=False`; keep `RUN_FINAL_TEST=False` | Run 7 full training → 8 history. Do not rerun a completed fitting cell |
| Final evaluation, same kernel | `RUN_FINAL_TEST`, optionally `SHOW_PRIVATE_OVERLAYS` | Both training flags | 9 final test; inspect reported coverage and denominator |
| Drive save/retry | `PUBLISH_TO_DRIVE` | Training/evaluation need not be enabled | Only 10 final save; reuse existing local artifacts |
| Fresh-kernel evaluation/review | `RUN_KAGGLE_SETUP`, `RESTORE_SESSION09`, `RESTORE_TRAINED_RUN`, `ACCEPT_REFERENCE_EXCLUSIONS`; optionally `RUN_FINAL_TEST` if not already evaluated | Both training flags, `PREPARE_EXPERIMENT` | 1–3 restore → skip fitting → 9 optional final test → 10 save |

The smoke experiment selects six seeded valid training images (configurable 4–8), disables augmentation, and attempts up to 100 epochs. It then measures Dice on those training examples with the final smoke weights. `overfit_target_met` reports whether mean disc/cup Dice reached 0.90; reaching the epoch limit is not treated as passing. Review contours and loss before proceeding if the target is missed. Running both training flags together refuses the full run if that current smoke attempt did not pass. Smoke histories/model/transform records use `unet_v1_smoke` paths and never replace the full model or enter its Drive handoff. An old smoke directory is also protected against overwrite; use a new experiment name for another attempt.

Locally, use the existing research dependencies, set both explicit image/mask roots, keep `RUN_KAGGLE_SETUP=False`, and use the original local Notebook 09 run artifacts under `LOCAL_ARTIFACT_ROOT/runs/rimone_seg_v1`. Leave Drive restore/publish flags False when Kaggle Secrets/cloud access is unavailable. All fitting/evaluation remains separately opt-in.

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

## Training-only debugging before the existing smoke cell

Notebook 10 now has section **5a**, immediately before the original section 6 smoke test. No baseline architecture, loss, optimizer, geometry, normal smoke/full-training cell, final-test cell or Drive publisher is changed. All debug flags default False. Existing settings and assignments are read and hash-verified; do not regenerate them for a diagnostic run. Keep this notebook private when displaying references/predictions.

For a fresh Kaggle kernel, use the updated notebook's published source pin and enable the existing Base64 Secret. Set:

```python
RUN_KAGGLE_SETUP = True
RESTORE_SESSION09 = True
RESTORE_TRAINED_RUN = True  # restore the saved session 10 config and frozen assignments
ACCEPT_REFERENCE_EXCLUSIONS = True
PREPARE_EXPERIMENT = False  # preserve the existing config, source revision and splits
RUN_TARGET_ROUNDTRIP = True
RUN_ONE_IMAGE_OVERFIT = False
RUN_DEBUG_SIX_IMAGE = False
ROUNDTRIP_REVIEWED = False
DEBUG_IMAGE_ID = None       # fixed first recorded/seeded smoke TRAIN image
DEBUG_TAG = 'debug_v1'
DEBUG_EPOCHS = None         # saved smoke_epochs; override only for a new debug attempt
RUN_SMOKE_TEST = RUN_FULL_TRAINING = RUN_FINAL_TEST = False
SHOW_TEST_OVERLAYS = SHOW_PRIVATE_OVERLAYS = SHOW_HISTORY = False
PUBLISH_TO_DRIVE = False
```

If the frozen run is already present in the current runtime, restore flags can remain False. In a new kernel, `RESTORE_TRAINED_RUN` can restore a published `prepared` session too; no full training is required. It restores declared artifacts and can include full model weights if previously published, but diagnostics never load them. Do not set `PREPARE_EXPERIMENT=True` against an older frozen config just because this notebook uses a newer helper pin. `EXPERIMENT_NAME` and `KAGGLE_RUN_NAME` must match the original run.

Cell order:

1. Run settings, checkout/imports and section 3 restore/current-root resolution. Skip section 4 preparation. Read section 5's unchanged model explanation.
2. In **5a**, run the round-trip cell. It exercises `load_sample()` and the real `make_dataset(..., augment=False)` path and checks their tensors agree. It prints the TRAIN ID; dimensions/resizing/padding; float32 RGB range; int32 sparse target shape/IDs; all class counts before/after resizing; perfect-target existing loss; and restored disc/cup Dice and signed/absolute vCDR difference. It uses the actual argmax and `inverse_classes()` inference path, not an alternative restoration. Inspect the three panels. A vanished cup blocks fitting; any visible shift/clipping/box-shaped reference boundary requires investigation, not a guessed correction.
3. Once reviewed, set `ROUNDTRIP_REVIEWED=True` and `RUN_ONE_IMAGE_OVERFIT=True`, leave the six-image and all normal training/test flags False, and run the one-image cell. It creates a fresh existing U-Net with the saved seed, dimensions, filters, unchanged loss and Adam learning rate. No augmentation, validation or test inputs are used. Inspect separate disc/cup scores and contours in model and original coordinates, predicted pixel counts, cup component count, foreground in padding, probability on the reference cup and learning curves. Completing epochs is not proof of overfit.
4. Only if BOTH one-image model-resolution Dice meet the saved target (normally 0.90), set `RUN_ONE_IMAGE_OVERFIT=False` and `RUN_DEBUG_SIX_IMAGE=True`, then run the six-image debug cell. It uses the original saved smoke IDs when available, otherwise the exact original sample procedure on frozen assignments with its saved seed. An incompatible smoke record stops. The same six examples are freshly fitted with augmentation off and per-image disc/cup metrics; every failed/empty cup remains visible. The original section 6 cell stays disabled and its artifacts are untouched.
5. Stop for evidence review. Do not run full training, final evaluation or Drive publishing during diagnostics. Guards reject combining diagnostics with those execution/plot flags. No target mask is corrected and no loss, threshold, architecture or interpolation method is automatically changed.

Diagnostic artifacts live only under `diagnostics/<EXPERIMENT_NAME>/<DEBUG_TAG>/` within the existing temporary run. `roundtrip.json` contains reference geometry/contract evidence; `one_image/` and `six_image/` contain their own selected IDs, settings, history, per-image table, report and diagnostic-only model. Panels are notebook output only. The publisher's fixed allowlist excludes this entire tree. Original full/smoke files, frozen manifests, config and session handoffs are preserved. Fit directories cannot be overwritten: retain an earlier failed attempt and use a new `DEBUG_TAG`, repeating the round trip and its review before another fit.

Interpretation: a good perfect-target round trip with a bad one-image fit points to learning/targets/loss-contract or class-balance evidence to inspect, rather than justifying a geometry change. Fragmented/rectangular predictions already present at model resolution originate before restoration. Good model-grid predictions but distorted original-coordinate output focus attention on restoration or plotting. Contours include the image border for all-foreground predictions, so an all-rim prediction is explicitly visible as a rectangle rather than silently omitted. Component counts are diagnostic only; no component filtering is applied.

Development checks used synthetic off-centre non-square references with noninteger resizing/padding, an intentionally vanishing tiny cup, real sparse loss/dataset paths, isolated one-/six-image synthetic fits, source-file preservation, training-only selection and execution guards. A read-only check also used one local archive TRAIN image selected from the actual frozen Drive assignments: target IDs/cup retention and the perfect-target original-coordinate agreement were healthy. This check establishes neither that every target is correct nor that the reported smoke model learned correctly. Per-image identifiers, retinal panels and raw data were not committed. No actual retinal model was fitted, no held-out test pixels were accessed, no Drive data was written, and no Kaggle/GPU execution occurred during development. Actual one-image convergence and the reported six-image model failure still require the researcher's opt-in Kaggle diagnostics.

The diagnostic update passed the full 302-test local regression suite on 22 December 2026. Its own flags display the private diagnostic panels; leave normal `SHOW_PRIVATE_OVERLAYS=False` so the later baseline plotting cell does not load another model or validation images. No change to geometry, loss or architecture was justified by the checked perfect-target round trip. One-/six-image real-data fitting still needs the opt-in Kaggle run.

### Retry the one-image diagnostic at a lower learning rate

A file-exists error intentionally protects the previous attempt. Do not delete its files or edit the frozen baseline `SETTINGS['learning_rate']`. The diagnostic-only `DEBUG_LR_SCALE` defaults to `1.0` (unchanged saved rate). To compare one-tenth of that rate, use the updated notebook with:

```python
DEBUG_TAG = 'debug_lr_0p1_v1'  # new name; retain debug_v1 and its evidence
DEBUG_LR_SCALE = 0.1          # saved 0.001 becomes diagnostic Adam LR 0.0001
RUN_TARGET_ROUNDTRIP = True
ROUNDTRIP_REVIEWED = False
RUN_ONE_IMAGE_OVERFIT = False
RUN_DEBUG_SIX_IMAGE = False
```

Run the round-trip cell for this new tag, inspect it, then set `ROUNDTRIP_REVIEWED=True` and `RUN_ONE_IMAGE_OVERFIT=True` and run only the one-image cell. Keep the original smoke/full/final-test/publishing flags off. `DEBUG_EPOCHS` remains an independent diagnostic setting; the saved image, seed, targets, architecture and loss remain unchanged. The helper copies saved settings in memory and records both the original and effective learning rates in its own settings/report JSON. It never changes the baseline config. A six-image diagnostic under that tag must use the same scale as its passed one-image diagnostic. Each fit directory is still protected: use another new tag for another attempt. A reduced learning rate is a controlled comparison, not evidence that it will improve convergence.

You can keep the current Kaggle runtime and its existing local diagnostic files. After the updated pinned checkout/import setup, the diagnostic guard/import cell reloads the helper so an older cached function does not reject the new LR argument. In an already restored runtime, session restore flags can remain False. Run the guard/round-trip cell before the fit cell; no runtime reset, file deletion or baseline configuration edit is needed.

### Post-update prediction audit and optional cup-weighted loss

Use a **new `DEBUG_TAG`** (for example `debug_postupdate_v1`) for this audit; older reports without its post-update verification cannot authorize a weighted trial. Preserve the current LR scale when comparing losses. Keep `RUN_FULL_TRAINING`, `RUN_FINAL_TEST`, `SHOW_TEST_OVERLAYS`, the normal smoke flag and Drive publishing False.

The one-image diagnostic freezes the exact real-loader RGB/label tensor and feeds that constant batch to the unchanged baseline U-Net. After **each optimizer update**, a callback performs one inference forward on that same tensor. The final captured probabilities are reused for hard argmax, class counts, manual numpy Dice, padding reversal, overlays and final loss computation. There is no checkpoint reload, `predict()` call or second final `evaluate()` pass. The report records model identity, optimizer iteration, input/target/output hashes and agreement between independent numpy Dice and the existing Keras Dice functions. This is runtime provenance, not evidence of convergence.

`post_update_hard_dice.csv` is appended after each update, per image, and includes optimizer iteration, hard disc/cup Dice and predicted cup pixels. Epoch CSV/history also include `post_update_disc_dice` and `post_update_cup_dice`. The diagnostic plots use those post-update hard curves. The existing Keras `disc_dice` and `cup_dice` are already **hard argmax** metrics; epoch logs aggregate outputs from training forward passes made before their corresponding updates. The soft Dice calculation belongs to the baseline loss, not those logged metrics. A falling baseline combined loss alone does not establish a better hard cup mask.

Run settings/checkout/restore with `PREPARE_EXPERIMENT=False`, then section 5a in this order:

1. `RUN_TARGET_ROUNDTRIP=True`; inspect the fixed TRAIN target and restoration, then set `ROUNDTRIP_REVIEWED=True`.
2. `RUN_ONE_IMAGE_OVERFIT=True`, `RUN_WEIGHTED_ONE_IMAGE=False`; run the audited baseline one-image cell. Inspect final per-image hard Dice and its audit. No full training or held-out images are used.
3. Only if either hard mask still fails the saved target, set `RUN_ONE_IMAGE_OVERFIT=False`, `RUN_WEIGHTED_ONE_IMAGE=True`, and `DEBUG_CLASS_WEIGHTS=[1.0,1.0,4.0]`. Run the new weighted one-image cell. It requires a failed audited baseline on the same tag, image, frozen config and LR scale. It starts fresh with the same seed, verifies identical initial network weights, and keeps Adam, LR, architecture, image and augmentation-off inputs fixed. It replaces only the **diagnostic** loss with sparse pixel cross-entropy weighted by true class and normalized by the sum of pixel weights per image. Cup errors have 4× the relative weight of background/rim errors; no soft Dice term is added in this trial. No weights are selected from test results and improvement is not assumed.
4. If BOTH weighted one-image hard masks pass, disable its flag, set `RUN_DEBUG_SIX_IMAGE=True` and `DEBUG_SIX_LOSS_MODE='cup_weighted_ce'`, retaining the same class weights and LR scale. Run the six-image diagnostic. For a passed baseline one-image fit, use `DEBUG_SIX_LOSS_MODE='baseline'` instead. The fixed TRAIN cohort and per-image hard checks remain mandatory before proposing any production change.

Weighted outputs go to `one_image_weighted/` and `six_image_weighted/`, alongside rather than over the baseline diagnostic folders. The model settings, loss mode, class weights and initial-weight hash are recorded. Existing fit directories still cannot be overwritten. All debug outputs remain outside the production/Drive allowlist. The production factory, combined loss, checkpoint selection and final-test workflow are unchanged. These new checks were exercised with synthetic inputs only during implementation; actual post-update masks and weighted-loss convergence require the opt-in Kaggle run.

The post-update/weighted diagnostic update passed 312 local regression tests on 23 December 2026. Tests verified a single final cached forward as the source of metrics/counts/panels, no reload or second evaluation, manual/Keras hard Dice agreement, weighted-CE arithmetic/serialization, matching initial weights and input tensors, fallback eligibility, and original-artifact preservation. No real retinal fitting or held-out evaluation was run; no production setting or private Drive data was changed.

### Dedicated weighted six-image exposure comparison

`RUN_WEIGHTED_SIX_IMAGE=False` is a new, separate opt-in flag. It reuses the multi-image `fit_debug()` path with per-epoch worst-image checkpoint selection. It does not replace the original smoke test, the earlier generic six-image diagnostic or any production setting.

Keep the existing Kaggle runtime/files when possible. Two local evidence sources must exist: the actual successful weighted one-image tag (`one_image_weighted/report.json` plus its round-trip evidence), and the original smoke record `metrics/<EXPERIMENT_NAME>_smoke/training.json`. The latter supplies the exact six returned TRAIN IDs; this mode refuses seeded reconstruction or a missing/ambiguous record. Those diagnostic/smoke files were not included in normal Drive publishing, so a fresh runtime may need their original private files attached/staged. Do not fabricate replacements.

Use these settings after the normal pinned checkout/import and restored frozen config/assignments (leave preparation off):

```python
PREPARE_EXPERIMENT = False
RUN_TARGET_ROUNDTRIP = False
RUN_ONE_IMAGE_OVERFIT = RUN_WEIGHTED_ONE_IMAGE = False
RUN_DEBUG_SIX_IMAGE = RUN_SMOKE_TEST = False
RUN_WEIGHTED_SIX_IMAGE = True
WEIGHTED_ONE_IMAGE_TAG = 'YOUR_ACTUAL_SUCCESSFUL_WEIGHTED_TAG'
WEIGHTED_SIX_TAG = 'weighted_six_v1'  # new tag, different from source
WEIGHTED_SIX_EPOCHS = 300
DEBUG_LR_SCALE = 0.1
ROUNDTRIP_REVIEWED = True           # the source round trip was already inspected
RUN_FULL_TRAINING = RUN_FINAL_TEST = False
SHOW_TEST_OVERLAYS = SHOW_PRIVATE_OVERLAYS = SHOW_HISTORY = False
PUBLISH_TO_DRIVE = False
```

Run sections 1–3 to configure checkout/imports/current roots (restore only needed existing files); skip section 4 preparation. Run the section 5a diagnostic guard/import cell, leave the earlier one-/six-image fitting cells disabled, then run the new **weighted-six** cell immediately before the original smoke section. Class weights and seed are read from the passed source experiment; the new mode enforces weighted sparse CE, LR scale 0.1 / effective LR 0.0001, identical seeded initial network weights, a fresh U-Net and no augmentation. The generic `DEBUG_CLASS_WEIGHTS` and `DEBUG_SIX_LOSS_MODE` do not override this source. Old source artifacts remain unchanged.

After each complete epoch, all six references are scored together using hard argmax in the model grid from the final post-update output. The epoch score is the **minimum of all 12 disc/cup Dice values**. Save `best.keras` only when that worst score strictly improves; the first best tie is retained. The per-image table and both-coordinate overlays use the cached prediction from those exact saved weights, not a mixture of per-image best epochs and not an inference pass with the final epoch's weights. Restored original-coordinate Dice are additionally reported; the 0.90 selection/pass criterion is explicitly model-grid Dice.

Updates and exposures are distinct. With six images and batch size 4, each epoch has two updates (including the final two-image batch) and one training exposure per image. Epoch **150 = 300 updates = 150 exposures/image**; its per-image results and simultaneous pass/fail are printed and saved to `comparison_300_updates.json`. If the saved one-image fit had 300 updates, that one image had 300 exposures, not 150. Continue to epoch **300 = 600 updates = 300 exposures/image** if necessary. The actual update count is checked at runtime. Other batch sizes derive their comparison epoch from the actual finite batch count. The source one-image update/exposure count is printed from its audit instead of assumed.

The run always reaches its update-budget comparison (subject to the configured epoch cap); at or after that point it can stop if a single saved epoch already fitted every image on both masks at 0.90. Otherwise it runs to the cap of 300 epochs. The report states whether this simultaneous condition was ever met, its first epoch, the selected epoch/update count, total updates and actual exposures. A good mean or masks passing at different epochs is not success.

The new target's `six_image_weighted/` contains `epoch_per_image.csv`, `epoch_selection.csv`, the update-comparison JSON, `best.keras`, histories, per-image table and a selection/provenance report. It remains inside the separate diagnostic tree and outside Drive publishing. Choose a new `WEIGHTED_SIX_TAG` for another attempt; keep `WEIGHTED_ONE_IMAGE_TAG` pointing at the successful source. No full training or final test is launched. Development verification uses short synthetic fits and reloads a synthetic best checkpoint to compare its output to the selected cached output; no 300-epoch retinal run or Kaggle convergence is claimed.

The weighted-six update passed 313 local regression tests on 23 December 2026. Short synthetic fits verified recorded-ID enforcement, worst-image/first-tie epoch selection, exact selected-checkpoint outputs, actual update/exposure accounting and the batch-size-4 epoch-150 plan. No real 300-epoch fit, Kaggle convergence, held-out evaluation or private Drive write was performed during development.

### Restore downloaded evidence without rebuilding directories manually

The weighted-six cell now accepts explicit file paths and stages verified JSON copies into the layout the helper expects:

```python
WEIGHTED_ONE_IMAGE_TAG = 'debug_postupdate_v1_1'
WEIGHTED_ONE_REPORT_FILE = '/kaggle/input/YOUR_PRIVATE_EVIDENCE/unet_v1_debug_postupdate_v1_1_report.json'
WEIGHTED_ROUNDTRIP_FILE = '/kaggle/input/YOUR_PRIVATE_EVIDENCE/roundtrip.json'
ORIGINAL_SMOKE_RECORD_FILE = '/kaggle/input/YOUR_PRIVATE_EVIDENCE/training.json'
```

Use the actual mounted paths (Kaggle's Copy Path action can help), not these placeholders. Leave each path `None` if that evidence already exists in the expected local run. After restoring the frozen config/assignments and running the updated diagnostic guard/import cell, run the weighted-six cell. It validates supplied config/split hashes, the passed weighted-one result, and the original six-ID smoke record; copies bytes into the writable `/tmp` run; and lists all remaining missing files before training. It neither modifies the attached inputs nor overwrites differing existing evidence. Only existing original metadata is accepted: the downloaded one-image report cannot supply the other five original smoke IDs. If the round-trip or original smoke record was not retained, recover those files from the prior runtime/private outputs first; no missing results or cohort assignments are fabricated. This staging does not upload to Drive or retrain the single image.

### Automatically restore the weighted-one report from Drive

The weighted-six cell now defaults `RESTORE_WEIGHTED_ONE_FROM_DRIVE=True`. When its local source report is missing and `WEIGHTED_ONE_REPORT_FILE=None`, it uses the existing Base64-authenticated transport to read:

```text
gdrive:artifacts/runs/<RUN_NAME>/metrics/diagnostic_reports/<EXPERIMENT_NAME>/<WEIGHTED_ONE_IMAGE_TAG>/one_image_weighted/report.json
```

This is the exact location used by the standalone report-save snippet. Set the actual successful source tag, keep the explicit report-file override `None`, and run the updated checkout/import setup, diagnostic guard/import cell and weighted-six cell. rclone copy/check and byte comparison verify the report, its saved config/split fingerprints and passed audited result are validated, and it is staged under the original local diagnostic layout. Existing local evidence is reused; different existing evidence is never overwritten. Set the restore flag False to work entirely with local/attached evidence instead.

The report must have been successfully saved by the earlier snippet. If it is absent, the error names its exact Drive path; the notebook never reports a successful restore on failure. This is a report-only read, not a new Drive upload or retraining operation. It does not recover an unsaved round-trip report or the original six-ID smoke record: those missing dependencies are still listed before training, with no fabricated cohort fallback. The update was checked with mocked Drive copy/check, correct staging, missing remote reports, mismatched provenance, and disabled notebook defaults.
