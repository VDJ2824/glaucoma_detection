"""Shared named-run/snapshot options; legacy --session invocation remains supported."""
from pathlib import Path
from .notebook_runtime import load_session


def add_runtime_arguments(parser):
    parser.add_argument('--session',help='Legacy explicit session JSON; otherwise use named-run startup')
    parser.add_argument('--run-name',default='development')
    parser.add_argument('--acrima-dir')
    parser.add_argument('--snapshot',help='Explicit mounted private snapshot ZIP or unique-ZIP mount')
    parser.add_argument('--artifact-root')


def resolve_runtime(args):
    if args.session:
        if args.snapshot:raise ValueError('Choose named-run --snapshot or legacy --session, not both')
        return load_session(args.session)
    if not args.acrima_dir:raise ValueError('Set --acrima-dir for named-run startup, or supply legacy --session')
    from .kaggle_runtime import bootstrap
    return bootstrap(Path(__file__).resolve().parents[3],args.acrima_dir,args.run_name,
                     artifact_root=args.artifact_root,snapshot=args.snapshot)
