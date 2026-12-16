"""Explicit optional VGG CLI. No processing or download without opt-in."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    from glaucoma.utils.cli_runtime import add_runtime_arguments,resolve_runtime
    add_runtime_arguments(parser)
    parser.add_argument('--manifest')
    parser.add_argument('--output-root')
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
    source=resolve_runtime(args)
    cfg=prepare_config(source,args.manifest or source['metadata']['output'],args.output_root or source['artifacts']['root'],args.model,args.flat_image_root or source.get('_runtime',{}).get('image_root'))
    if cfg.get('_runtime'):
        from glaucoma.utils.kaggle_runtime import execute_training_stage
        print(execute_training_stage(cfg,args.stage,enabled=True,baseline=True,allow_imagenet=args.allow_imagenet_download))
    else:
        print(run_stage(cfg,args.stage,enabled=True,resume=args.resume,allow_imagenet_download=args.allow_imagenet_download))


if __name__=='__main__':
    main()
