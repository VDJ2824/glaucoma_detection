"""PyTorch SegFormer factory and shared paired preprocessing; no download at import."""
import copy
import hashlib
import os
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .segformer_data import CLASSES, MEAN, STD, normalize_rgb
from .unet_data import load_sample, augment_pair


def seed_everything(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True, warn_only=True)


def encoder_digest(encoder):
    digest=hashlib.sha256()
    for key,value in sorted(encoder.state_dict().items()):
        digest.update(key.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def build_pretrained(revision='main',seed=42):
    """Load every encoder tensor; construct a NEW three-class decoder; never fall back."""
    from huggingface_hub import HfApi
    from transformers import SegformerModel, SegformerForSemanticSegmentation, SegformerImageProcessor
    seed_everything(seed)
    name='nvidia/mit-b0'
    try:
        resolved=HfApi().model_info(name,revision=revision).sha
        if not resolved or len(resolved)!=40:
            raise ValueError('Cannot resolve immutable encoder revision')
        encoder,info=SegformerModel.from_pretrained(name,revision=resolved,output_loading_info=True)
        if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
            raise ValueError('Incomplete pretrained encoder tensors')
        # Transformers releases return loading keys as either lists or sets.
        # Keep strict checks, but store deterministic JSON-safe provenance.
        ignored_keys=sorted(info.get('unexpected_keys') or [])
        if any(not key.startswith('classifier.') for key in ignored_keys):
            raise ValueError('Unexpected non-classifier encoder checkpoint keys')
        processor=SegformerImageProcessor.from_pretrained(name,revision=resolved)
        if (not np.allclose(processor.image_mean,MEAN) or not np.allclose(processor.image_std,STD)
            or getattr(processor,'do_reduce_labels',False)):
            raise ValueError('Pretrained normalization/class contract differs')
        config=copy.deepcopy(encoder.config)
        if list(config.hidden_sizes)!=[32,64,160,256] or list(config.depths)!=[2,2,2,2]:
            raise ValueError('Expected MiT-B0 encoder architecture')
        config.num_labels=3
        config.id2label={value:key for key,value in CLASSES.items()}
        config.label2id=CLASSES.copy()
        before=encoder_digest(encoder)
        model=SegformerForSemanticSegmentation(config)
        model.segformer=encoder
        if encoder_digest(model.segformer)!=before:
            raise ValueError('Encoder tensors changed during head construction')
    except Exception as exc:
        raise RuntimeError(f'Pretrained nvidia/mit-b0 could not be verified ({type(exc).__name__}). '
                           'Enable Internet/check the requested Hugging Face revision. No random fallback was used.') from None
    return model,dict(model_id=name,requested_revision=revision,resolved_revision=resolved,
                      encoder_sha256=before,encoder_verified=True,new_decoder=True,
                      ignored_classification_keys=ignored_keys,mean=MEAN,std=STD)


class FundusDataset(Dataset):
    def __init__(self,frame,image_root,mask_root,settings,*,split,augment=False):
        if split not in {'train','validation','test'} or (augment and split!='train'):
            raise ValueError('Augmentation is allowed only for TRAIN')
        self.rows=frame.loc[frame.split.eq(split)].sort_values('image_id').to_dict('records')
        if not self.rows: raise ValueError(f'No frozen {split} images')
        self.image_root=image_root;self.mask_root=mask_root;self.settings=settings
        self.augment=augment;self.epoch=0

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        image,classes,_,_=load_sample(row,self.image_root,self.mask_root,self.settings['input_size'])
        if self.augment:
            rng=np.random.default_rng(np.random.SeedSequence([self.settings['seed'],self.epoch,index]))
            image,classes=augment_pair(image,classes,rng,**self.settings['augmentation'])
        if not np.any(classes==2):
            raise ValueError(f'Cup vanished on the training grid: {row["image_id"]}; inspect resolution/geometry')
        return torch.from_numpy(normalize_rgb(image)),torch.from_numpy(classes.astype(np.int64))


def resize_logits(logits,size):
    if logits.ndim!=4 or logits.shape[1]!=3:
        raise ValueError('Expected NCHW three-class logits')
    return F.interpolate(logits,size=tuple(size),mode='bilinear',align_corners=False)


def segmentation_loss(logits,target,mode='ce_dice',dice_weight=1.0,class_weights=None):
    """Sparse CE + soft foreground rim/cup Dice, unweighted by default."""
    if mode not in {'ce','ce_dice'} or dice_weight<0:
        raise ValueError('Use ce or ce_dice with nonnegative Dice weight')
    logits=resize_logits(logits,target.shape[-2:])
    weights=None if class_weights is None else torch.as_tensor(class_weights,dtype=logits.dtype,device=logits.device)
    if weights is not None and (weights.shape!=(3,) or not torch.isfinite(weights).all() or (weights<=0).any()):
        raise ValueError('Three positive finite class weights required')
    ce=F.cross_entropy(logits,target,weight=weights)
    probabilities=logits.softmax(dim=1)
    reference=F.one_hot(target,num_classes=3).permute(0,3,1,2).to(logits.dtype)
    dice=(2*(probabilities*reference).sum((2,3))+1e-6)/(probabilities.sum((2,3))+reference.sum((2,3))+1e-6)
    return ce if mode=='ce' else ce+dice_weight*(1-dice[:,1:].mean())


class GridLogits(nn.Module):
    """Fixed batch-one ONNX output is already resized to the configured target grid."""
    def __init__(self,model,size):super().__init__();self.model=model;self.size=tuple(size)
    def forward(self,pixel_values):return resize_logits(self.model(pixel_values=pixel_values).logits,self.size)
