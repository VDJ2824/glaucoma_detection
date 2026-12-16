"""Private snapshot export/verify/restore/import; never publish to Kaggle."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    export=sub.add_parser('export');export.add_argument('run_root');export.add_argument('destination');export.add_argument('--include-explanations',action='store_true')
    verify=sub.add_parser('verify');verify.add_argument('snapshot')
    restore=sub.add_parser('restore');restore.add_argument('snapshot');restore.add_argument('--artifact-root',required=True);restore.add_argument('--run-name',required=True);restore.add_argument('--image-root',required=True)
    legacy=sub.add_parser('import-legacy');legacy.add_argument('source_root');legacy.add_argument('--session',required=True);legacy.add_argument('--artifact-root',required=True);legacy.add_argument('--run-name',required=True);legacy.add_argument('--baseline-root');legacy.add_argument('--include-explanations',action='store_true')
    args=p.parse_args();from glaucoma.utils.snapshots import export_snapshot,verify_snapshot,restore_snapshot,import_legacy_run
    if args.action=='export':result=export_snapshot(args.run_root,args.destination,include_explanations=args.include_explanations)
    elif args.action=='verify':result=verify_snapshot(args.snapshot)
    elif args.action=='restore':result=restore_snapshot(args.snapshot,args.artifact_root,args.run_name,args.image_root)
    else:result=str(import_legacy_run(args.source_root,args.session,args.artifact_root,args.run_name,baseline_root=args.baseline_root,include_explanations=args.include_explanations))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
