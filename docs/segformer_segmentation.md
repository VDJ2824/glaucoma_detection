# Notebook 11 — SegFormer-B0 on the frozen RIM-ONE DL experiment

[Notebook 11](../notebooks/11_segformer_b0_segmentation.ipynb) adds a separate `segformer_b0_v1` experiment inside `rimone_seg_v1`. It does not change Notebook 09, Notebook 10, their measured results, the U-Net, ACRIMA classifiers/ensemble, or the website. All retinal data, per-image outputs and model weights remain private. No performance numbers are prefilled.

## Frozen data and provenance

The setup restores Notebook 09's verified hospital-partition manifest and validation summary, followed by Notebook 10's verified `unet_v1` configuration, assignments and exclusion log. It downloads only those source metadata files, not U-Net weights. Use the existing Base64 `RCLONE_CONFIG` Kaggle Secret and configured private Drive folder; never paste its value into code or output.

The five predefined containment failures stay excluded: four official training images (`r2_Im347`, `r2_Im357`, `r2_Im422`, `r2_Im427`) and one official test image (`r2_Im319`). The 311/174 official partition becomes 307/173 valid references. Notebook 10's saved assignment CSV is copied **byte-for-byte**, never regenerated: normally 260 train / 47 validation / 173 test. Actual saved counts are reported; verified patient grouping, if originally present, is retained and checked. Otherwise patient independence remains unknown. Path preflight validates the current attachment and relative file paths without reading test pixels.

SegFormer records hashes for the original config/assignments/exclusions and source sessions. Changed source artifacts or conflicting existing experiment settings stop execution. The small-cup rule is fixed before fitting: original reference cup/full-disc pixel area ratio at or below the 25th percentile of TRAIN ratios, including ties. It never uses validation/test masks to choose this cutoff.

## Model and preprocessing

The [NVIDIA MiT-B0 checkpoint](https://huggingface.co/nvidia/mit-b0) is an ImageNet-pretrained encoder, not a trained retinal segmenter. The factory resolves the requested revision to an immutable Hugging Face commit; requires every encoder tensor to load without missing/mismatched/error keys; permits only discarded classification-head keys; records the encoder hash; and verifies that attaching a new three-class segmentation decoder preserves those tensors. It raises if the pretrained checkpoint cannot be retrieved or verified. There is no random fallback. Synthetic tests use explicitly mocked or tiny randomly initialized models and are not evidence of successful real checkpoint retrieval.

Use the existing `load_sample`, class decoding, paired augmentation, letterbox and inverse mapping. Classes remain 0 background, 1 optic rim (disc minus cup), 2 cup; full disc = rim OR cup. The loader already converts RGB and divides by 255. Apply the checkpoint's [RGB mean/std](https://huggingface.co/nvidia/mit-b0/raw/main/preprocessor_config.json) once: mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`. Do not call a second rescaling/resizing processor. Reference masks use nearest-neighbor interpolation. Only TRAIN samples receive the shared seeded image/mask geometric augmentation. A vanished cup in a dataset target raises an error instead of silently fitting it.

[SegFormer logits](https://huggingface.co/docs/transformers/v4.52.1/en/model_doc/segformer) can be below input resolution; bilinearly resize logits to the target grid before CE/Dice or argmax. Undo padding and map class predictions to original coordinates with the existing nearest-neighbor inverse function. No raw reference is modified.

Defaults: 512×512, batch 2, AdamW at 0.0001, weight decay 0.01, maximum 50 epochs, patience 8. Loss is unweighted sparse CE plus one minus mean foreground **rim/cup** soft Dice, with Dice weight 1. Configurable `ce`/`ce_dice` and explicit class weights are available, but the U-Net diagnostic cup weight of 4 is **not** inherited. All encoder and decoder parameters are trained. Validation selection maximizes mean original-coordinate **raw full-disc/cup Dice**, first best tie. Keep every batch; for a singleton last batch, freeze only BatchNorm running statistics for that batch. Do not compare differently defined U-Net training-log metrics directly to these original-coordinate measurements.

## First Kaggle smoke run

1. Import Notebook 11 from the project repository. Attach the existing extracted RIM-ONE DL research input (read-only). Enable Internet and a GPU. In **Add-ons → Secrets**, check the existing Base64 `RCLONE_CONFIG` Secret.
2. Edit the existing first Settings cell:

```python
RUN_STAGE = 'smoke'
RUN_KAGGLE_SETUP = True
RUN_LOCAL_SETUP = False
RUN_NAME = 'rimone_seg_v1'
SOURCE_EXPERIMENT = 'unet_v1'
EXPERIMENT_NAME = 'segformer_b0_v1'
ACCEPT_REFERENCE_EXCLUSIONS = True
RESTORE_FROM_DRIVE = True
RESTORE_SEGFORMER_RUN = False
INSTALL_DEPENDENCIES = True  # first runtime only if optional packages are absent/incompatible
SAVE_TO_DRIVE = False
COMPARE_UNET = False
COMPARE_CLEANUP = False
CHECK_ONNX = False
RIMONE_IMAGE_ROOT = None  # discovers the named rim-one-dl-research attachment
RIMONE_MASK_ROOT = None
```

Keep the published pinned repository revision and existing Drive folder settings. Leave model settings at their defaults. Prefer the hosted working PyTorch/CUDA; `requirements-segformer.txt` is separate from the TensorFlow stack. If installation requests a kernel restart, restart and rerun the first cells with installation disabled.

3. Run code cells **1 Settings → 2 checkout/runtime → 3 restore/resolve → 4 verify/cutoff → 5 smoke**. This verifies the source provenance, copies exact assignments, derives the TRAIN cutoff, loads pretrained MiT-B0, executes one finite forward/backward optimizer update on TRAIN, then displays a few training predictions. A smoke pass proves execution, not learning or clinical performance.
4. Stop and inspect the printed source/pretrained revision, counts, finite-step record and contours. Smoke artifacts go to `*_smoke` and do not replace the full run. Existing complete/incomplete smoke directories are protected. Do not enable test evaluation to check setup.

Local research: set `RUN_LOCAL_SETUP=True`, `RUN_KAGGLE_SETUP=False`, `RESTORE_FROM_DRIVE=False`, and explicit extracted image/mask roots. Place the original verified 09/10 source records in `LOCAL_ARTIFACT_ROOT/runs/rimone_seg_v1`. Install `requirements-segformer.txt` in a separate environment if desired. CPU smoke execution is supported, but 512×512 pretrained smoke can be slow.

## Later cell order and comparison

- Full training: change only `RUN_STAGE='train'`, rerun Settings and the full-training action cell in the same initialized kernel. No test inference follows it. A fresh kernel needs checkout/restore/verification again. Existing attempts are never overwritten or implicitly resumed.
- Validation: choose `RUN_STAGE='validate'`, rerun Settings, then validation. In a fresh kernel set `RESTORE_SEGFORMER_RUN=True` after the previous full run was explicitly saved. Reload the selected full checkpoint. Report raw metrics for all validation images and the TRAIN-defined small-cup subset. Optional `COMPARE_CLEANUP=True` reports raw and cleaned results side by side; cleanup is largest disc followed by largest cup inside that disc. It does not alter the final raw prediction protocol.
- U-Net comparison: `COMPARE_UNET=True` during validation. Need the original full `checkpoints/segmentation/unet_v1/best.keras`, `metrics/unet_v1/training.json`, config, assignments, exclusions and original source handoff. Use Notebook 10's existing `restore_experiment` helper if these are only on Drive. The comparison recomputes original-coordinate validation metrics from the selected U-Net on CPU using the same metric code, cohort and small-cup cutoff. It lists missing files rather than fabricating baseline values. TensorFlow is optional and needed only for this step. Describe the result as a comparison of **complete setups**, including pretrained vs random initialization, rather than an architecture-only experiment.
- Final test: explicitly choose `RUN_STAGE='test'`, leave comparison/export flags off, and run its cell after validating the selected checkpoint. Freeze raw argmax and selected hashes before accessing any test pixels. Report 173/174 official coverage; the excluded test reference remains excluded. A started or completed final evaluation cannot silently rerun. No cleanup, threshold or model selection uses test results.

Per-image metrics: original-coordinate full-disc Dice, cup Dice, cup precision, cup recall, predicted/reference cup pixel area ratio, reference/predicted vCDR and absolute vCDR error. Empty cup predictions have zero precision/recall/Dice against nonempty references; empty/unusable vCDRs are counted, never replaced by zero error. Each all/small-cup summary reports its own vCDR MAE denominator. Ratios, precision/recall and Dice are macro means across images. Private overlay panels are notebook output only.

## Private artifacts and verified handoff

```text
environment/segformer_b0_v1/config.json
manifests/segformer_b0_v1/{assignments,excluded}.csv
checkpoints/segmentation/segformer_b0_v1/best.pt
histories/segformer_b0_v1/{history.json,epochs.csv}
metrics/segformer_b0_v1/{training,validation,test,comparison}.json
metrics/segformer_b0_v1/*_per_image.csv
metrics/segformer_b0_v1/*_transforms.json
exports/segformer_b0_v1/{model.onnx,feasibility.json}
sessions/11/segformer_b0_v1/session.json
```

Full checkpoint files are private PyTorch state dictionaries plus Hugging Face config and recorded pretrained/source provenance. Reload uses `weights_only=True` and strict state matching. Existing full, smoke, evaluation and export attempts are protected. State/history are saved each epoch; interrupted fitting is marked incomplete, not auto-resumed. Model selection is independent of optional ONNX export.

Set `SAVE_TO_DRIVE=True` and run **only section 10's final code cell** to copy/check the fixed allowlist under `gdrive:artifacts/runs/rimone_seg_v1/`, then publish/check/read back the experiment-scoped session **last**. Session status accurately distinguishes prepared, incomplete training, trained, validated and test evaluated. Failed transfer leaves local files for a save-cell retry; never rerun fitting/evaluation to retry a copy. It uses rclone copy, never deletes remote files, and refuses to replace different published evidence. Raw images, reference masks, notebook overlays, unrecognized files and smoke artifacts are excluded. Original U-Net and 09/10 sessions are untouched. `/tmp` is temporary: verify the Drive handoff before ending the runtime. Use `RESTORE_SEGFORMER_RUN=True` to recover its declared artifacts in a fresh kernel after restoring source 09/10.

## Optional ONNX website feasibility

After validation, set `RUN_STAGE='setup'`, `CHECK_ONNX=True` and run only section 9. It reloads the selected checkpoint onto CPU and uses a fixed batch-one input at the saved size. The output is target-grid logits; no browser-side resize assumption. It records file size, maximum logit difference, disc/cup Dice differences, vCDR difference and usable-vCDR agreement on sorted validation examples, plus PyTorch/ONNX Runtime model-only CPU timing after warmup. Tolerances are logged (logits rtol 1e-3/atol 1e-4, Dice and vCDR absolute differences 1e-3). A failed/parity-failed export is recorded separately; training results stay unchanged. Existing export attempts are preserved.

The [PyTorch ONNX exporter](https://docs.pytorch.org/docs/stable/onnx.html) is invoked with explicit fixed-shape legacy export (`dynamo=False`, opset 17), then CPU ONNX Runtime checks the actual artifact. This is a feasibility check, not production browser certification. WASM/WebGPU operator support, memory, load time, end-to-end latency and parity on real browser/device combinations still need testing. No website integration or 384×384 training is added. Check the pretrained model's license before redistributing a derived web checkpoint.

## Development checks and limits

Offline tests cover exact frozen-source copies and exclusion policy, train/test isolation, path/provenance rejection, single RGB normalization, shared geometry/class mapping, sparse loss and logit resizing, finite synthetic backward pass, verified encoder attachment and explicit failure without pretrained access, separate smoke/full output namespaces, selected-checkpoint reload, measured synthetic validation/cleanup, CPU ONNX parity and timings, fixed-allowlist Drive restore/publish and failed-upload session ordering. The notebook is syntax checked, output-free and idle by default; stage dispatch selects one action.

No real retinal training, held-out test evaluation, live Kaggle/Drive transfer or real pretrained checkpoint download was performed during implementation. Synthetic metrics are tests, not experiment results. Real Kaggle compatibility, full 512×512 GPU memory use, pretrained download and model performance remain to be measured. Single-dataset results and image-level splits do not establish patient-independent or external clinical generalization.

Local verification on 27 December 2026: the full repository suite passed **374 tests**, followed by **18 focused SegFormer tests** after final hardening and selector checks. The synthetic selected-checkpoint export passed ONNX Runtime parity. Tested locally with PyTorch 2.6.0 and Transformers 4.57.6 on CPU; no real MiT-B0 weights were downloaded. The fixed-shape legacy exporter emitted a tensor-shape tracing warning; dynamic shapes and browser execution are deliberately not claimed. Existing notebooks and segmentation helper files were compared byte-for-byte against the inspected main and remain unchanged.
