"""Torchvision LR-ASPP with a verified ImageNet MobileNetV3-Large backbone."""
import platform
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .segformer_data import MEAN,STD
from .segformer_model import seed_everything,encoder_digest

WEIGHTS_ID='MobileNet_V3_Large_Weights.IMAGENET1K_V1'


class LRASPPAdapter(nn.Module):
    """Match the existing pixel_values -> .logits interface without changing Notebook 11."""
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,pixel_values):return SimpleNamespace(logits=self.model(pixel_values)['out'])


def architecture():
    """No downloads: used only for strict saved-checkpoint reload and synthetic tests."""
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    return LRASPPAdapter(lraspp_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=3,progress=False))


def build_pretrained(seed=42):
    import torchvision
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    seed_everything(seed)
    weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1
    try:
        transform=weights.transforms()
        if not np.allclose(transform.mean,MEAN) or not np.allclose(transform.std,STD):
            raise ValueError('Selected backbone normalization differs from shared RGB normalization')
        # weights=None prevents loading a COCO/VOC segmentation head.
        model=lraspp_mobilenet_v3_large(weights=None,weights_backbone=weights,num_classes=3,progress=False)
        reference=weights.get_state_dict(progress=False,check_hash=True)
        actual=model.backbone.state_dict()
        for key,value in actual.items():
            expected=reference.get('features.'+key)
            if expected is None or not torch.equal(value.cpu(),expected.cpu()):
                raise ValueError('Pretrained backbone tensor missing or changed: '+key)
        if model.classifier.low_classifier.out_channels!=3 or model.classifier.high_classifier.out_channels!=3:
            raise ValueError('Expected a fresh three-class LR-ASPP head')
    except Exception as exc:
        raise RuntimeError(f'Cannot verify pretrained {WEIGHTS_ID} ({type(exc).__name__}). '
                           'Check Internet/torch cache and matching torch/torchvision versions; no random fallback was used.') from None
    record=dict(architecture='lraspp_mobilenet_v3_large',weights_identifier=WEIGHTS_ID,
        weights_url=weights.url,weights_hash_checked=True,backbone_verified=True,
        backbone_sha256=encoder_digest(model.backbone),new_segmentation_head=True,
        segmentation_weights=None,torch_version=str(torch.__version__),torchvision_version=str(torchvision.__version__),
        python_version=platform.python_version(),mean=list(transform.mean),std=list(transform.std))
    return LRASPPAdapter(model),record
