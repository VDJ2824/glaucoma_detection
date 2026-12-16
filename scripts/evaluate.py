"""Opt-in Phase 4 stages with shared named-run/snapshot startup."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    from glaucoma.utils.cli_runtime import add_runtime_arguments,resolve_runtime
    p=argparse.ArgumentParser(description=__doc__);add_runtime_arguments(p)
    p.add_argument('--stage',choices=['models','ensemble','test'],required=True)
    p.add_argument('--evaluation-name',default='acrima_phase4_v1');p.add_argument('--enable-execution',action='store_true')
    a=p.parse_args()
    if not a.enable_execution:p.error('Disabled; deliberate --enable-execution is required')
    cfg=resolve_runtime(a)
    from glaucoma.evaluation.workflow import run_model_validation,run_ensemble_validation,run_final_test
    action={'models':run_model_validation,'ensemble':run_ensemble_validation,'test':run_final_test}[a.stage]
    print(action(cfg,enabled=True,name=a.evaluation_name,output_root=cfg['artifacts']['root'],flat_image_root=cfg.get('_runtime',{}).get('image_root')))


if __name__=='__main__':main()
