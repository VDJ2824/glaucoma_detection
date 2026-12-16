"""Explicit opt-in core training; never download datasets or regenerate splits."""
import argparse
import copy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from glaucoma.models.registry import CORE_APPLICATIONS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    from glaucoma.utils.cli_runtime import add_runtime_arguments, resolve_runtime
    add_runtime_arguments(parser)
    parser.add_argument('--metadata', help='Override frozen metadata CSV path')
    parser.add_argument('--model', choices=list(CORE_APPLICATIONS), required=True)
    parser.add_argument('--stage', choices=['stage1','stage2','both'], default='stage1')
    parser.add_argument('--weights', choices=['imagenet','none'], default='imagenet')
    parser.add_argument('--enable-training', action='store_true')
    parser.add_argument('--allow-imagenet-download', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume selected single stage from last complete epoch')
    args=parser.parse_args()
    if not args.enable_training:
        parser.error('Training disabled. Add --enable-training only when deliberately ready to fit.')
    if args.resume and args.stage=='both':
        parser.error('Resume a single explicit stage, not both.')
    from glaucoma.utils.notebook_runtime import load_session
    from glaucoma.models.factory import build_model
    from glaucoma.training.trainer import train_stage, select_best_checkpoint
    from glaucoma.utils.reproducibility import set_random_seed
    cfg=copy.deepcopy(resolve_runtime(args))
    cfg['model']['selected']=args.model
    cfg['model']['weights']=None if args.weights=='none' else 'imagenet'
    if args.metadata:
        cfg['metadata']['output']=args.metadata
    stages=['stage1','stage2'] if args.stage=='both' else [args.stage]
    for stage in stages:
        model=None
        if stage=='stage1' and not args.resume and not cfg.get('_runtime'):
            if args.weights=='imagenet' and not args.allow_imagenet_download:
                parser.error('Add --allow-imagenet-download or choose --weights none for offline experiments.')
            set_random_seed(cfg['seed'])
            model=build_model(args.model,weights=cfg['model']['weights'])
        if cfg.get('_runtime'):
            from glaucoma.utils.kaggle_runtime import execute_training_stage
            result=execute_training_stage(cfg,stage,enabled=True,allow_imagenet=args.allow_imagenet_download)
        else:
            result=train_stage(cfg,stage,model=model,enabled=True,resume=args.resume)
        print(result)
    print(select_best_checkpoint(cfg,save_selection=True))


if __name__=='__main__':
    main()
