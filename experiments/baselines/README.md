# Standalone VGG transfer-learning baselines

[01_vgg_baseline.ipynb](01_vgg_baseline.ipynb) prepares **VGG16 first**, with `BASELINE_MODEL="vgg19"` supporting a later independent experiment. The supplied synopsis (§4.2 and §6.2) calls for standalone baselines. They are never registered as core models or admitted to the MobileNetV2/EfficientNetB0/ResNet50 ensemble, core Grad-CAM/fusion, conversion or browser/report application. No actual VGG ACRIMA results have been measured during implementation; see the [pending comparison](vgg16_comparison.md).

## Protocol and exact dataset identity

[vgg.yaml](vgg.yaml) documents the protocol; reusable modules live in `src/glaucoma/models/baselines.py` and `src/glaucoma/baselines/workflow.py`. Shared training/data/callback/inference/metric utilities are reused through explicit baseline options; their core-model defaults are preserved.

Use the **unchanged original frozen ACRIMA CSV**, not a regenerated or path-rewritten copy: 493 train, 106 validation, 106 test, with SHA-256 `9420bbb997d647d50276e028ab5e4206387e2509092ffaa0c417bcaec230ee53`, as recorded by the archived Phase 4 frozen protocol. The baseline workflow rejects another hash or count. No CSV or original image is renamed, moved or modified. `FLAT_IMAGE_ROOT` supports a new physical image location by changing paths only in the in-memory train/validation loader or evaluation view. All keys, labels and assignments remain fixed. Dataset files and patient IDs are not fabricated or downloaded.

Load the original saved core session. The baseline makes an in-memory copy, checks frozen preprocessing/seed/batch size, retains the existing project training-only augmentation, and uses separate baseline artifact paths. The original session/core configurations are not overwritten. Validation and test images never receive augmentation. The training metadata loader discards test rows before checking image paths; exact manifest validation checks counts/labels but never test pixels.

Images follow existing RGB conversion, 224×224 letterboxing (same rounding, padding and interpolation), and training-only flips/rotation/brightness. The existing VGG preprocessing converts RGB to BGR and subtracts `[103.939, 116.779, 123.68]` exactly once. The model adds no normalization layer.

Head: ImageNet VGG backbone (`include_top=False`) → global average pooling → Dense(128, ReLU) → Dropout(0.5) → Dense(2, softmax). Class order is `[non_glaucoma, glaucoma]`; report `output[:,1]` as the glaucoma score. Labels are sparse **integer 0/1 vectors of shape (batch,)**, with `SparseCategoricalCrossentropy` (not binary cross-entropy over two outputs and not one-hot labels). Accuracy uses sparse categorical accuracy; precision/recall/AUC receive class-1 probabilities through serializable wrappers. As in existing Keras metrics, precision/recall training thresholds use strict `>0.5`; categorical accuracy uses argmax (ties select class 0). Final reports deliberately use the predefined **class-1 score ≥0.5** rule, so exact 0.5 ties may differ from training metrics. Final ROC-AUC uses scikit-learn scores and may differ slightly from Keras' threshold-binned training AUC.

Stage 1 freezes the entire backbone, then trains the head with Adam at 0.001 for at most 10 epochs. Stage 2 restores the **best Stage 1 checkpoint**, enables up to the last 20 backbone layers, recompiles with fresh Adam at 0.0001, and trains at most 20 epochs. EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger, seeded batches, final partial batches and epoch-boundary recovery are shared with core training. Selection minimizes validation loss across both completed stages; it may legitimately select Stage 1. No test outcomes affect selection or threshold.

### Literal fine-tuning windows

The window counts all backbone layers, including parameter-free input/pooling layers. VGG has no BatchNormalization. Exact names/indices/types/trainable parameter counts are written to `checkpoints/<stage>/trainability.json`.

- **VGG16:** 19 total backbone layers, start index 0. All 13 convolutional layers become trainable: `block1_conv1`, `block1_conv2`, `block2_conv1`, `block2_conv2`, `block3_conv1`, `block3_conv2`, `block3_conv3`, `block4_conv1`, `block4_conv2`, `block4_conv3`, `block5_conv1`, `block5_conv2`, `block5_conv3`. The input layer and five pooling layers are also within the window but have no learned parameters.
- **VGG19:** 22 total backbone layers, start index 2. The input and `block1_conv1` remain frozen. Trainable convolutions are `block1_conv2`, `block2_conv1`, `block2_conv2`, `block3_conv1`–`block3_conv4`, `block4_conv1`–`block4_conv4`, `block5_conv1`–`block5_conv4` (15 total); all five pooling layers are in the window without parameters.

This is substantially more of the VGG feature extractor than the same literal last-20 rule covers in ResNet50. It is the requested protocol, not a recommendation based on measured VGG performance.

## Exact Kaggle cell order and flags

Use Kaggle GPU acceleration for actual training. Attach your private original manifest/session and image directory; keep CPU support for offline smoke checks. Set `REPO_ROOT`, `BUNDLE_ROOT`, `SESSION_FILE`, `MANIFEST_CSV`, `FLAT_IMAGE_ROOT` and a fresh writable `OUTPUT_ROOT` in Cell 1. Do not point outputs at core checkpoints or `docs/`. `BASELINE_MODEL="vgg16"` is the initial setting.

The notebook has nine numbered executable cells, separated by explanatory Markdown:

1. **Flags and paths.** All flags are False initially. For first setup, set `RUN_PLATFORM_SETUP=True`; set `CLONE_REPOSITORY=True` only for an absent clone and `INSTALL_DEPENDENCIES=True` only if dependencies are needed. Existing requirement markers support Python 3.10–3.13 / TensorFlow 2.20 or 2.21. Kaggle Internet is needed for uncached dependency/ImageNet loading, not dataset downloading.
2. **Setup/import path.** Run. After package installation, restart and disable installation/cloning before continuing. Colab optionally mounts Drive; local execution finds the repository from the current directory's ancestors.
3. **Session/manifest/configuration.** Set `VERIFY_FROZEN_MANIFEST=True` in Cell 1 and rerun 1–3. This verifies the original CSV and prepares the isolated in-memory configuration without creating outputs.
4. **Offline smoke.** Optionally set `RUN_OFFLINE_SMOKE=True` and run 1–4. This uses `weights=None`, checks actual VGG shape, sparse loss and layer windows, and discards the model. It cannot be passed into real Stage 1. Synthetic output is not ACRIMA performance.
5. **Stage 1.** Set `ALLOW_IMAGENET_DOWNLOAD=True`, `RUN_STAGE1=True`, `RUN_STAGE2=False`, `RUN_TEST=False`; run Cells 1–5. Fresh Stage 1 explicitly constructs the ImageNet model. For an interrupted stage use `RESUME_STAGE1=True` instead; never overwrite existing artifacts.
6. **Stage 2.** Disable `RUN_STAGE1`, set `RUN_STAGE2=True`, `RESUME_STAGE2=False`, `RUN_TEST=False`; rerun Cells 1–3 and run Cell 6. The wrapper restores best Stage 1. To recover interrupted Stage 2, use `RESUME_STAGE2=True`. Both training flags may also be enabled for an intentional sequential fresh run through Cells 1–6.
7. **Checkpoint selection.** Disable both training flags, set `SHOW_SELECTION=True`; run Cells 1–3 then 7 after both stages finish. Review the saved validation-selected stage/epoch/loss/hash. No test pixels are accessed.
8. **History plot.** Optionally set `SAVE_HISTORY_PLOT=True`; run Cells 1–3 then 8 to persist measured curves.
9. **Separate test.** Only after selection review, keep `RUN_STAGE1=False`, `RUN_STAGE2=False`, set `RUN_TEST=True`; run Cells 1–3 then 9. It loads the selected checkpoint, records its hash/selection before test inference and uses class-1 score ≥0.5. A test attempt directory prevents accidental repeat evaluation/overwrite. Do not remove markers or retune based on test observations.

Set `ALLOW_IMAGENET_DOWNLOAD=False`, `RUN_OFFLINE_SMOKE=False` and all other execution flags back to False and clear notebook outputs before committing. For VGG19 later, change `BASELINE_MODEL` to `"vgg19"`; its directory is independent. Use a fresh output root for any new repeat of the same model. Kaggle `/kaggle/working` is ephemeral: save a private notebook version with outputs, or export to private Drive before ending the runtime. On Colab, set `OUTPUT_ROOT` to mounted Drive.

## Artifacts and measured comparison

```text
<OUTPUT_ROOT>/baselines/vgg16/          # or vgg19; no core directories touched
  checkpoints/stage1|stage2/
    best.keras, last.keras
    state.json, contract.json, trainability.json
  histories/stage1|stage2/
    epochs.csv, history.json
  metrics/
    stage1.json, stage2.json, selection.json
    training_history.png
    test/
      selected_before_test.json        # written before accessing test pixels
      private_predictions.csv          # image IDs/labels/scores: PRIVATE
      metrics.json                     # aggregate metrics + confusion matrix
      resnet50_comparison.json         # actual baseline vs original archived ResNet50
      evaluation.png                   # aggregate confusion matrix and ROC
      complete.json                    # only after successful test completion
```

Contracts include model/head, loss/label mapping, frozen source manifest hash, augmentation, callbacks and physical training-view metadata hash. The exact original manifest itself is not rewritten. Preserve checkpoint/state/history files together for interrupted training. Custom class-1 metric registrations are imported by the existing recovery helper before loading a compiled baseline checkpoint.

Final aggregate test metrics include accuracy, precision, recall, specificity, F1, ROC-AUC where defined, BCE and the confusion matrix. Undefined single-class metrics are null, never invented. The ResNet50 reference comes from the original Phase 4 test record on the same frozen split; no core inference or retraining is performed. Training validation metrics and held-out test metrics stay distinct. The [comparison template](vgg16_comparison.md) remains **pending** for VGG16 until you supply actual measured results.

Run `python -m pytest -q`. Tests use synthetic images/labels and actual VGG forward construction with `weights=None`; a tiny synthetic two-output classifier exercises training, checkpoint recovery, metrics serialization, inference and test opt-in. No full VGG training or real ACRIMA execution is performed locally.

Optional CLI (training remains disabled without `--enable-training`):

```bash
python scripts/train_baseline.py --session /private/session.json \
  --manifest /private/original_acrima_metadata.csv --output-root /private/artifacts \
  --flat-image-root /private/acrima_images --model vgg16 --stage stage1 \
  --enable-training --allow-imagenet-download
```

Retinal images, per-image predictions, model weights and ZIP files must remain under ignored `artifacts/` or private external storage. Never commit them. Image-level splitting does not establish patient independence, and one dataset does not establish clinical/external generalization. Baseline accuracy is not assumed to exceed any core model.
