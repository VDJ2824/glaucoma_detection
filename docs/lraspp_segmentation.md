# Notebook 12 — LR-ASPP / MobileNetV3-Large

[Notebook 12](../notebooks/12_lraspp_mobilenetv3_segmentation.ipynb) adds `lraspp_mobilenetv3_v1` under the existing `rimone_seg_v1` run. It is a standalone lightweight CNN challenger to SegFormer-B0. Notebooks 10/11, their code and saved runs, and the ACRIMA/website pipelines are unchanged. No performance or improvement over the other models is assumed.

## Frozen data and matched recipe

Setup reads Notebook 09's original verified hospital-partition manifest, validation summary and session, plus Notebook 11's exact assignment CSV and source config. The Drive path restores **metadata only**, using the existing Base64 `RCLONE_CONFIG` Secret, configured Drive folder, rclone copy/check and hash-verification primitives. It never downloads raw images/masks or native source-model weights. Source files already present locally must match; conflicts stop without overwriting them.

Assignment bytes are copied under the LR-ASPP namespace; there is no splitter and no cutoff recalculation. Verify the expected saved hash, all IDs/relative paths/official splits, and **260 train / 47 validation / 173 test** coverage before fitting. The original four train and one test cup-containment exclusions remain fixed. The small-cup subgroup uses the existing TRAIN-derived original cup/full-disc pixel area ratio cutoff **0.08727388641313731**, including ties. It is never selected from validation/test results.

Local CSV support: set `ASSIGNMENTS_CSV` to the original file and `SOURCE_CONFIG_FILE` to Notebook 11's saved config. If the config is unavailable, explicitly supply its original `EXPECTED_ASSIGNMENTS_SHA256`; do not compute a hash from the candidate CSV and treat that as verification. This fallback records that the documented Notebook 11 default recipe, rather than a verified source config, supplied its settings. Original verified 09 metadata is still needed to check IDs, exclusions and paths. Explicit config mode checks that the source is the unweighted CE + Dice experiment and shares the original 09 provenance and normalization.

The source config supplies input size, batch size, seed, paired augmentation, optimizer settings and training budget. The intended run is 512×512, batch 2, seed 42, AdamW at 0.0001, weight decay 0.01, maximum 50 epochs and patience 8. Use unweighted sparse cross-entropy plus foreground soft Dice (rim/cup, weight 1), exactly the Notebook 11 helper. No U-Net diagnostic cup weight is inherited. Full checkpoint selection maximizes mean **original-coordinate raw full-disc/cup validation Dice**, first maximum. Full training starts independently from pretrained backbone weights and a fresh head, never from the smoke checkpoint.

## Model and normalization

Use Torchvision's [LR-ASPP MobileNetV3-Large builder](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.lraspp_mobilenet_v3_large.html) with `weights=None`, `weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1`, and `num_classes=3`. `weights=None` prevents use of a COCO/VOC segmentation head. All backbone tensors are checked against the selected ImageNet state dictionary (download hash checked), and its identifier, URL, tensor hash, new-head flag and exact torch/torchvision/Python versions are recorded. Failure stops explicitly; there is no random fallback. Strict reload constructs an unweighted architecture and loads the saved complete state, without another ImageNet download.

The [selected ImageNet weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html) use RGB mean `[0.485,0.456,0.406]` and std `[0.229,0.224,0.225]`. Read those normalization parameters from the selected weights and verify compatibility with the shared normalizer. Reuse the existing RGB letterbox and its one division by 255, then normalize once. Do **not** apply the ImageNet classifier resize/224 center crop; retain the 512×512 aspect-preserving resize/padding. Masks use nearest-neighbor interpolation. Existing seeded paired geometry applies to TRAIN only. Target IDs remain background 0, rim 1, cup 2; full disc is rim OR cup.

LR-ASPP differs architecturally in its convolutional backbone, BatchNorm and lightweight multi-resolution segmentation head. It returns input-resolution logits, whereas SegFormer can return a lower-resolution grid. A thin `pixel_values -> .logits` adapter lets both use the unchanged target-grid loss/evaluator and inverse mapping. Keep every final partial batch; as in Notebook 11, freeze BatchNorm statistics for a singleton training batch. All model parameters remain trainable. Different ImageNet pretraining recipes/backbones mean this is a comparison of complete setups, not an isolated architecture-only claim.

## First Kaggle smoke: exact settings and cell order

Attach the existing extracted RIM-ONE DL research dataset, enable Internet/GPU, and enable the checkbox for the existing Base64 `RCLONE_CONFIG` Secret in this new notebook. Keep the published pinned repository revision and Drive folder settings. In the first code cell use:

```python
RUN_STAGE = 'smoke'
RUN_KAGGLE_SETUP = True
RUN_LOCAL_SETUP = False
RUN_NAME = 'rimone_seg_v1'
EXPERIMENT_NAME = 'lraspp_mobilenetv3_v1'
SOURCE_EXPERIMENT = 'segformer_b0_v1'
ACCEPT_REFERENCE_EXCLUSIONS = True
RESTORE_FROM_DRIVE = True
RESTORE_OWN_RUN = False
ASSIGNMENTS_CSV = None
SOURCE_CONFIG_FILE = None
EXPECTED_ASSIGNMENTS_SHA256 = None
INSTALL_DEPENDENCIES = True  # only if optional packages are absent/incompatible
VALIDATION_REVIEWED = False
RESTORE_REFERENCE_EXPORT = False
```

Run code cells **1 Settings → 2 checkout/runtime → 3 restore/resolve → 4 verify/freeze → 5 smoke**. No later stage runs automatically. The smoke action performs exactly one finite optimizer update on a seeded TRAIN batch without augmentation, displays a few TRAIN contours, saves/reloads its checkpoint and compares logits. It is an execution/serialization check, not an overfit target or evidence of convergence. Smoke artifacts are separate and protected against accidental reruns. If dependency installation requests a kernel restart, restart and rerun setup with installation disabled.

Prefer Kaggle's working matched torch/torchvision pair. `requirements-lraspp.txt` is separate from TensorFlow and does not require Transformers for LR-ASPP. Local synthetic verification used torch 2.6.0 / torchvision 0.21.0; CPU execution is supported. For local/offline research, set `RUN_LOCAL_SETUP=True`, `RUN_KAGGLE_SETUP=False`, `RESTORE_FROM_DRIVE=False`, explicit extracted roots and original 09 metadata under the local run, plus the saved CSV/config or explicit original assignment hash.

## One stage at a time

| RUN_STAGE | Action cell | Purpose |
|---|---|---|
| `setup` (default) | Settings → runtime → source restore → verification | Prepare/reuse immutable metadata; no model weights or fitting |
| `smoke` | Section 5 | One TRAIN forward/backward update and native checkpoint reload |
| `train` | Section 6 | Fresh ImageNet backbone/head, source-matched full fit |
| `validate` | Section 7 | Reload selected full checkpoint and measure raw original-coordinate validation results |
| `test` | Section 8, with `VALIDATION_REVIEWED=True` | One-time held-out evaluation after validation review |
| `export` | Section 9 | Validation-only ONNX parity and controlled CPU benchmarking |
| `save` | Section 10 | Explicit fixed-allowlist Drive upload, verify, session-last publish/readback |

In the same initialized kernel, change the stage in Settings and run Settings then only the selected action cell. Do not refit to retry a transfer. A fresh kernel needs the first setup cells again; set `RESTORE_OWN_RUN=True` after a saved own run. Setup reuses its recorded assignment bytes/config and refuses different explicit CSV hashes. All source pixels remain at the current read-only input attachment. `/tmp` is ephemeral: explicitly save/verify a handoff before ending the runtime.

## Evaluation and held-out protection

The unchanged Notebook 11 evaluator computes raw argmax masks, reverses letterbox padding and restores class maps with nearest-neighbor interpolation to original coordinates. Per-image and all/small-cup summaries include full-disc Dice, cup Dice, cup precision/recall, predicted/reference cup pixel area ratio, vCDR absolute error and MAE denominator, empty disc/cup counts and unusable-vCDR counts. No zero errors are invented for empty predictions. Group means are macro image means; an empty subgroup has null metrics and denominator 0.

The selected checkpoint and assignment hashes are checked before evaluation. Validation is required before a reviewed final test. A test-start reservation is written before test pixels are accessed; existing attempts/results are preserved. Coverage is **173/174 official test images**, one predefined exclusion. No test threshold, cleanup, small-cup cutoff or checkpoint selection is performed. Private reference/prediction overlays are notebook output only, never committed or uploaded by the helper. Image-level splits do not establish patient-independent or external clinical generalization.

## Export and fair CPU comparison

After validation, select `RUN_STAGE='export'`. Batch-one static ONNX at the saved 512×512 input uses the same target-grid wrapper, opset 17 and `dynamo=False` conventions as Notebook 11. Check logits (`rtol=1e-3`, `atol=1e-4`), original-coordinate disc/cup Dice differences (<=1e-3), vCDR difference (<=1e-3 where both usable), and agreement on vCDR usability. Report file bytes, PyTorch/ONNX Runtime model-only CPU time and runtime versions. Export/parity failure leaves training status and native checkpoint unchanged. A new simple `EXPORT_TAG='onnx_v2'` retries conversion without deleting the old attempt or retraining.

Use `CPU_THREADS=1`, `WARMUP=2`, `TIMING_REPEATS=5` by default. The comparative table re-benchmarks **both ONNX models in one process**, using identical normalized input, ONNX Runtime CPU provider, intra-op threads, inter-op 1, sequential execution, warmup and repeated `session.run` scope. Record machine/CPU and runtime information. Preprocessing, model/session loading, transfer and browser execution are excluded. Do not compare LR-ASPP's new timing against historical Notebook 11 numbers with unknown thread/hardware conditions; native PyTorch timing is separately labeled.

A reference must be a passed SegFormer export declared in a verified published Notebook 11 session, with matching source config, native selected-checkpoint hash, validation/assignment hashes and exported file hash. Existing local files are read-only. Optionally set `RESTORE_REFERENCE_EXPORT=True` during export to read that source ONNX and metadata into `exports/<LRASPP>/reference_segformer/`; no native source weights are downloaded and source directories are never rewritten. An unavailable verified reference is reported explicitly and LR-ASPP timing still runs. After publishing/restoring the reference, rerun export with the same passed tag: reuse the existing LR-ASPP ONNX and create `cpu_comparison.json`. Existing comparative results are preserved. The reference cache is excluded from LR-ASPP uploads.

Browser WASM/WebGPU operator coverage, memory, load time, real-device parity and end-to-end latency remain untested; no website integration is changed.

## Private artifacts and persistence

```text
environment/lraspp_mobilenetv3_v1/{config,source_segformer_config}.json
manifests/lraspp_mobilenetv3_v1/{assignments,excluded}.csv
checkpoints/segmentation/lraspp_mobilenetv3_v1/best.pt
histories/lraspp_mobilenetv3_v1/{history.json,epochs.csv}
metrics/lraspp_mobilenetv3_v1/{training,validation,test}.json
metrics/lraspp_mobilenetv3_v1/*_per_image.csv
metrics/lraspp_mobilenetv3_v1/*_transforms.json
exports/lraspp_mobilenetv3_v1/onnx_v1/{model.onnx,feasibility.json,cpu_comparison.json}
sessions/12/lraspp_mobilenetv3_v1/session.json
```

Save via its explicit stage. Copy/check the fixed own-artifact allowlist before publishing the session last, then check and read back the individual JSON. Preserve remote contents and completed evidence; never delete/sync. Accurate statuses distinguish prepared/incomplete/trained/validated/test-evaluated. Raw images, reference masks, overlays, archives, smoke outputs and cached reference models are excluded. Retry the save cell on existing local files after transfer failure. All weights and per-image results remain private and excluded from Git.

## Verification limits

Development tests use synthetic tensors/images and mocked source pretraining/Drive transfers. Real ImageNet loading is guarded but not downloaded during implementation; no real full fit or final held-out evaluation is launched. Synthetic checks cover full-architecture forward/backward at 64 and 512, native checkpoint reload, exact saved split/ID/cutoff/recipe preservation, hash/path rejection, one-update TRAIN smoke, validation metrics, test-review gate, source/own Drive handoffs and failed-upload ordering, ONNX parity, reference availability/verification and identical comparative CPU timing settings. Kaggle's actual pretrained download, torch/torchvision/CUDA compatibility, 512 GPU memory use, real metrics and deployment performance remain to be measured.

Local verification: **419 repository tests passed**, including **19 LR-ASPP checks**. Native full-architecture synthetic forward/backward and checkpoint reload passed at both 64×64 and 512×512. Synthetic ONNX parity and a mocked verified-reference comparison ran through real CPU ONNX Runtime; no real model performance figures are claimed. Torch 2.6.0 / torchvision 0.21.0 were used locally. The existing static-shape logit wrapper emitted tracing warnings during export; dynamic inputs/browser execution are not claimed. All 69 pre-existing notebook/Python source files were compared byte-for-byte against the inspected main and remain unchanged. No real pretrained weights, datasets or private Drive files were downloaded or published during this implementation.
