# Notebook 09: RIM-ONE DL reference segmentation preparation

`notebooks/09_rimone_segmentation_data.ipynb` starts the independent `rimone_seg_v1` experiment. It requires no ACRIMA session or model and performs no training. The reusable implementation is `glaucoma.segmentation.rimone`.

## Verified conventions and permissions

The [authors' repository](https://github.com/miag-ull/rim-one-dl) describes two official partitions: randomly selected images, or training on HUC and testing on HUMS/HCSC. This experiment defaults to the hospital partition. Do not combine both variants, generate another split, or infer patients from filenames. The authors supply PNG and DCSeg TXT annotations and restrict use to research/education; copying and redistribution are prohibited. Keep raw data local or within an appropriately permitted private research environment. Notebook 09 never uploads images, masks or archives. Displayed overlays are private notebook outputs and must be cleared before sharing.

The locally available archives were inspected on 21 December 2026 without modifying them:

- `RIM-ONE_DL_images.zip`: `RIM-ONE_DL_images/partitioned_by_hospital/{training_set,test_set}/{normal,glaucoma}/<image_id>.png`; the archive also contains a separate random partition.
- `RIM-ONE_DL_reference_segmentations.zip`: `RIM-ONE_DL_reference_segmentations/{normal,glaucoma}/<image_id>-1-Disc-T.png` and `<image_id>-1-Cup-T.png`, plus TXT references.
- All 970 PNG reference masks are uint8 single-channel with values 0 and 255. The disc PNG represents the full disc reference; the code uses it directly, never constructs a disc by silently unioning masks.
- The actual hospital partition paired 485 images: 311 training and 174 test. All image/mask dimensions agreed; no empty or nonbinary reference PNGs were found.
- Strict cup containment failed for five references (four train, one test). The other 480 passed all checks. The valid reference vCDR range was 0.0753768844–0.9183673469. These are annotation-quality observations, not model performance results.

These measurements are specific to the local archives. Uploaded or differently repackaged files must be checked again; their provenance is not established merely by matching directory names. The PNG mask suffix is deliberately explicit. Unsupported/ambiguous naming stops instead of guessing an annotator or label.

## Exact first-cell settings: Kaggle

Attach **extracted** authorized image/mask folders using Add Input. Set these settings in the first code cell. For your `rim-one-dl-research` attachment, leave roots as `None` to resolve its actual mount automatically:

```python
RUN_KAGGLE_SETUP = True
RUN_PREPARATION = True
SAVE_DERIVED_OUTPUTS = True
SAVE_TO_DRIVE = True
SHOW_TRAINING_EXAMPLES = True  # only in a private notebook
KAGGLE_INSTALL_RCLONE = True
KAGGLE_RUN_NAME = 'rimone_seg_v1'
RIMONE_IMAGE_ROOT = None  # find images/ in the named research attachment
RIMONE_MASK_ROOT = None  # find annotations/ in the same attachment
SPLIT_VARIANT = 'partitioned_by_hospital'
KAGGLE_RCLONE_SECRET = 'RCLONE_CONFIG'
KAGGLE_RCLONE_SECRET_FORMAT = 'base64'
```

Keep the notebook's published pinned revision, configured `gdrive:artifacts/runs` root and folder ID. Enable access to the existing Base64 `RCLONE_CONFIG` Secret for this notebook. Internet is needed for source checkout, installing a missing rclone and Drive transfer. Leave all saving/plotting flags False if you only want validation, or set `SAVE_TO_DRIVE=False` if cloud use is unavailable. No automatic raw-data extraction, download or dependency-stack replacement occurs. Existing project NumPy, Pandas, OpenCV and Matplotlib are sufficient; TensorFlow is not imported.

Run every section in order: settings → pinned checkout/imports → layout → pairing → mask checks/vCDR → optional five training panels → local derived files → optional Drive copy. Review invalid cases; do not repair, drop them silently, or train from them without a separately documented policy. Test references are inspected only for data integrity and reference measurement, never for model tuning.

## Exact first-cell settings: extracted local folders

Open the notebook from a local project checkout with the existing research dependencies. Use:

```python
RUN_KAGGLE_SETUP = False
RUN_PREPARATION = True
SAVE_DERIVED_OUTPUTS = True
SAVE_TO_DRIVE = False
SHOW_TRAINING_EXAMPLES = True
KAGGLE_INSTALL_RCLONE = False
KAGGLE_RUN_NAME = 'rimone_seg_v1'
RIMONE_IMAGE_ROOT = '/absolute/path/RIM-ONE_DL_images'
RIMONE_MASK_ROOT = '/absolute/path/RIM-ONE_DL_reference_segmentations'
SPLIT_VARIANT = 'partitioned_by_hospital'
LOCAL_ARTIFACT_ROOT = 'artifacts'
```

No Google or Kaggle credentials are needed for this local workflow. Output roots must be outside both reference-data roots. No input directory is created, renamed or modified. The image root can also point directly to its selected `partitioned_by_hospital` directory. Paths recorded in the manifest are relative to the resolved image and mask roots printed by the notebook; a future runtime must explicitly rebind those two roots.

## Outputs, status and retry

Kaggle stages derived files under `/tmp/glaucoma_artifacts/runs/rimone_seg_v1/`; local default is `<checkout>/artifacts/runs/rimone_seg_v1/`:

- `manifests/rimone_segmentation.csv`: image ID, official split, dataset-relative image/disc/cup paths, reference vCDR, inclusive disc/cup heights, valid flag and errors. Invalid cases are retained with blank vCDR.
- `metrics/rimone_segmentation_validation.json`: pairing counts, validation summary and invalid cases.
- `sessions/09/session.json`: standalone configuration and file hashes for future training, with `predecessor=null`, `training_performed=false`, and status `prepared` or `needs_review`.

There is no required session 08 and no call to `start_notebook('09')`. The final cell has a fixed three-file allowlist: it uses the existing rclone copy/check primitives to upload and verify the two derived files, then publish, check and read back the session JSON. No deletion/sync operation is used. Raw images/masks, arbitrary run contents, overlays and archives are never selected. The same Drive folder receives the separate `artifacts/runs/rimone_seg_v1/` subtree. Saving a session does not claim model training or approval of invalid references.

If transfer fails, rerun only the final cell; it reuses existing local files and their recorded hashes. Set `SAVE_TO_DRIVE=True`, but preparation does not need rerunning. If the runtime has ended, `/tmp` may be lost; recover original derived files or rerun the read-only preparation explicitly. Changing partition variant within an existing run is rejected; select a new run name instead.

## Verification scope

Synthetic tests cover exact pairing, missing/duplicate/orphan masks and IDs, official variant isolation, both binary encodings, empty/corrupt/nonbinary/misaligned masks, containment, inclusive vCDR, reproducible training examples, source preservation, output isolation, disabled notebook defaults, derived-only transfer ordering and retry after failure. The reusable preparation path was also run on all 485 locally extracted hospital-partition images and 970 masks; temporary extracted files and generated manifests were removed afterward. No Kaggle runtime or real Drive write was used for development verification, and no training was performed.

Kaggle discovery is restricted to directories named `rim-one-dl-research` containing both `images/` and `annotations/`. It supports short and nested `/kaggle/input/datasets/<owner>/...` mounts, prints the actual roots, and stops on missing/ambiguous attachments. Both explicit roots bypass discovery. This resolves storage paths only: the image tree must retain the selected official partition and train/test directories; the notebook never invents splits. Local runs still require explicit paths.
