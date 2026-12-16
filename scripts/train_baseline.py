"""Explicit optional VGG CLI. No processing or download without opt-in."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output-root',required=True)
    parser.add_argument('--flat-image-root')
    parser.add_argument('--model',choices=['vgg16','vgg19'],default='vgg16')
    parser.add_argument('--stage',choices=['stage1','stage2'],required=True)
    parser.add_argument('--enable-training',action='store_true')
    parser.add_argument('--allow-imagenet-download',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if not args.enable_training:
        parser.error('Training disabled; --enable-training is required')
    from glaucoma.utils.notebook_runtime import load_session
    from glaucoma.baselines.workflow import prepare_config,run_stage
    cfg=prepare_config(load_session(args.session),args.manifest,args.output_root,args.model,args.flat_image_root)
    print(run_stage(cfg,args.stage,enabled=True,resume=args.resume,allow_imagenet_download=args.allow_imagenet_download))


if __name__=='__main__':
    main()
