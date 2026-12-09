# Pending VGG16 / archived ResNet50 comparison

VGG16 has **not yet been trained/evaluated** in this implementation. Every VGG16 value below remains pending. Populate only from actual Kaggle outputs; never use synthetic smoke measurements as performance results. The references below are original measured ResNet50 results, not new experiments.

Both use the original frozen ACRIMA manifest (493 train / 106 validation / 106 test), SHA-256 `9420bbb997d647d50276e028ab5e4206387e2509092ffaa0c417bcaec230ee53` and predefined test glaucoma threshold 0.5. Results use image-level splits; patient independence and external generalization are not established.

## Stage-wise validation selection

| Model / stage | Best epoch | Completed epochs | Validation accuracy | Validation AUC (Keras) | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| VGG16 Stage 1 | pending | pending | pending | pending | pending |
| VGG16 Stage 2 | pending | pending | pending | pending | pending |
| ResNet50 stage1 | 10 | 10 | 0.924528 | 0.984601 | 0.190144 |
| ResNet50 stage2 | 18 | 20 | 1.000000 | 1.000000 | 0.012717 |

ResNet50 selected Stage 2 epoch 18 by validation loss. VGG16 selection is pending and may select either stage. Keras training AUC is threshold-binned and can differ from the score-based scikit-learn AUC below. VGG uses sparse categorical loss; core ResNet50 uses binary loss.

## Fixed-checkpoint validation and held-out test

| Partition / model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | BCE | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Validation / VGG16 | pending | pending | pending | pending | pending | pending | pending | pending |
| Validation / ResNet50 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.012717 | 46 / 0 / 0 / 60 |
| Held-out test / VGG16 | pending | pending | pending | pending | pending | pending | pending | pending |
| Held-out test / ResNet50 | 0.924528 | 0.932203 | 0.932203 | 0.914894 | 0.932203 | 0.980166 | 0.317995 | 43 / 4 / 4 / 55 |

[Original ResNet50 training record](../../docs/experiments/resnet50_kaggle_2026-11-27/README.md) · [Original Phase 4 validation/test report](../../docs/experiments/phase4_kaggle_2026-11-27/README.md). VGG validation comparison can be filled from a separately reported validation evaluation or best-epoch logs with their metric definitions explicitly retained; do not substitute logs for fixed-checkpoint score-based AUC without noting that difference. The notebook's final test cell writes a measured `resnet50_comparison.json` when actually executed.

## Architecture and methodology differences

| Property | Standalone VGG16 synopsis baseline | Archived core ResNet50 |
| --- | --- | --- |
| Backbone | ImageNet VGG16, top excluded | ImageNet ResNet50, top excluded |
| Image geometry | RGB letterbox, 224×224 | Same frozen preprocessing geometry |
| Input normalization | VGG Caffe RGB→BGR, subtract 103.939/116.779/123.68 once | ResNet50 Caffe convention, numerically the same transformation here |
| Head | GAP → Dense(128, ReLU) → Dropout(0.5) → Dense(2, softmax) | GAP → Dropout(0.2) → Dense(1, sigmoid) |
| Labels/loss | Integer vector 0/1; sparse categorical cross-entropy | Float column 0/1; binary cross-entropy |
| Glaucoma score | Softmax output column 1 | Sigmoid output column 0 |
| Final classification | p(glaucoma) ≥0.5 | Same threshold rule |
| Fine-tuning window | Last up to 20 layers covers all 19 backbone layers, including 13 convs | Last 20 backbone layers; BatchNormalization remains frozen |
| Augmentation | Existing project augmentation, training only | Existing project augmentation, training only |
| Ensemble role | None; optional standalone baseline | One of the three core members |

Because heads, losses and trainable fractions differ, this is the specified project baseline comparison, not a controlled ablation of backbone choice alone. No VGG superiority, statistical significance, anatomical correctness or clinical validity is claimed. Preserve all original core checkpoints, ensemble configuration and archived scores. Do not retune either baseline or core models using held-out test results.
