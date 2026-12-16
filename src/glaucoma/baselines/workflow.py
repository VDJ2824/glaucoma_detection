"""Standalone VGG orchestration reusing training, data, inference and metrics."""
import copy
import json
from pathlib import Path
import numpy as np
import yaml
from glaucoma.models.baselines import BASELINE_APPLICATIONS, BASELINE_HEAD, build_baseline
from glaucoma.config import load_config
from glaucoma.utils.reproducibility import set_random_seed
from glaucoma.training.artifacts import stage_paths, write_json
from glaucoma.training.trainer import train_stage, select_best_checkpoint, recover_best_model, plot_training_history
from glaucoma.evaluation.checkpoints import canonical_hash, sha256_file, read_manifest
from glaucoma.evaluation.inference import manifest_partition, predict_model
from glaucoma.evaluation.metrics import classification_metrics, roc_points

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = ROOT/'experiments/baselines/vgg.yaml'


def protocol():
    return yaml.safe_load(PROTOCOL_PATH.read_text())


def validate_frozen_manifest(path):
    """Require the exact original bytes; never rewrite/relocate/resplit the CSV."""
    rules = protocol()
    frozen = json.loads((ROOT/rules['reference_frozen']).read_text())
    if canonical_hash({k:v for k,v in frozen.items() if k != 'seal_sha256'}) != frozen['seal_sha256']:
        raise ValueError('Archived core frozen protocol checksum mismatch')
    if sha256_file(path) != frozen['manifest_sha256']:
        raise ValueError('Supply the exact frozen core ACRIMA manifest; no reconstructed or path-rewritten CSV')
    frame = read_manifest(path)
    if frame.split.value_counts().to_dict() != rules['split_counts'] or not frame.dataset_name.eq('acrima').all():
        raise ValueError('Expected ACRIMA counts: 493 train, 106 validation, 106 test')
    if frame.duplicated(['dataset_name','image_id']).any() or not frame.label.isin(['0','1']).all():
        raise ValueError('Invalid frozen ACRIMA image keys or labels')
    return frame, frozen


def prepare_config(session_cfg, manifest_path, output_root, model_name='vgg16', flat_image_root=None):
    if model_name not in BASELINE_APPLICATIONS:
        raise ValueError('Standalone baseline model must be vgg16 or vgg19')
    _, frozen = validate_frozen_manifest(manifest_path)
    if session_cfg.get('_runtime'):
        from glaucoma.utils.run_context import bind_session
        from glaucoma.utils.notebook_runtime import load_session
        run_root=Path(session_cfg['_runtime']['run_root'])
        prior=run_root/f'environment/baseline-{model_name}.json'
        if prior.is_file():
            restored=bind_session(load_session(prior),run_root,session_cfg['_runtime']['image_root'],manifest_path)
            if restored['model']['selected']!=model_name or restored['preprocessing']!=session_cfg['preprocessing']:
                raise ValueError('Baseline context/preprocessing conflict')
            return restored
    cfg = copy.deepcopy(session_cfg)
    if (cfg['datasets']['selected'] != 'acrima' or cfg['model']['input_shape'] != [224,224,3]
        or cfg['preprocessing'] != frozen['inference_contract']['preprocessing']
        or cfg['augmentation'] != load_config(ROOT/'configs/project.yaml')['augmentation']
        or cfg['seed'] != frozen['inference_contract']['seed']
        or cfg['training']['batch_size'] != frozen['inference_contract']['batch_size']):
        raise ValueError('Preserve the ACRIMA core input/preprocessing settings')
    # The saved core session carries the original training-only augmentation.
    cfg['model'].update(selected=model_name, weights='imagenet', head=copy.deepcopy(BASELINE_HEAD))
    cfg['metadata']['output'] = str(Path(manifest_path).resolve())
    cfg['checkpoints']['baselines'] = str(Path(output_root).expanduser().resolve()/'baselines')
    cfg['baseline'] = {'source_manifest_sha256':frozen['manifest_sha256'],
                       'class_mapping':{'0':'non_glaucoma','1':'glaucoma'},
                       'label_format':'sparse_integer', 'loss':'sparse_categorical_crossentropy',
                       'threshold':0.5, 'flat_image_root':str(Path(flat_image_root).resolve()) if flat_image_root else None,
                       'reference_frozen_seal':frozen['seal_sha256']}
    for stage in ('stage1','stage2'):
        cfg['training'][stage].update(epochs=protocol()[stage]['epochs'],learning_rate=protocol()[stage]['learning_rate'])
    cfg['training']['stage2'].update(unfreeze_last_n_layers=20,freeze_batch_normalization=True)
    base = stage_paths(cfg,'stage1')['directory'].parents[1].resolve()
    images = Path(flat_image_root or cfg['datasets']['acrima']['root']).resolve()
    if base.is_relative_to(images) or images.is_relative_to(base):
        raise ValueError('Baseline output must be separate from original images')
    if base.is_relative_to(ROOT) and not base.is_relative_to(ROOT/'artifacts'):
        raise ValueError('Private baseline outputs inside the repository must use ignored artifacts/')
    core_root = Path(cfg['checkpoints']['core']).resolve()
    if base.is_relative_to(core_root) or core_root.is_relative_to(base):
        raise ValueError('Baseline outputs must not overlap core checkpoints')
    if cfg.get('_runtime'):
        from glaucoma.utils.notebook_runtime import save_session
        canonical=copy.deepcopy(cfg);canonical.pop('_runtime',None)
        cfg['_runtime']['canonical_session']=canonical
        save_session(cfg,Path(cfg['_runtime']['run_root'])/f'environment/baseline-{model_name}.json')
    return cfg


def run_stage(cfg, stage, *, enabled=False, resume=False, allow_imagenet_download=False, verbose=1):
    if enabled is not True:
        raise PermissionError('Baseline training disabled; explicitly opt in')
    validate_frozen_manifest(cfg['metadata']['output'])
    if cfg['model']['weights'] != 'imagenet':
        raise ValueError('Presentation baseline requires ImageNet initialization')
    model = None
    if stage == 'stage1' and not resume:
        if allow_imagenet_download is not True:
            raise PermissionError('Explicitly allow ImageNet weight loading/download for fresh Stage 1')
        paths=stage_paths(cfg,stage)
        if paths['directory'].exists() and any(paths['directory'].iterdir()):
            raise FileExistsError('Preserve existing run; explicitly resume or use a fresh output root')
        set_random_seed(cfg['seed'])  # seed new Dense weights before constructing the model
        model = build_baseline(cfg['model']['selected'],weights='imagenet')
    result = train_stage(cfg,stage,model=model,enabled=True,resume=resume,baseline=True,verbose=verbose)
    if stage == 'stage2':
        write_json(stage_paths(cfg,'stage1')['selection'],selected_checkpoint(cfg))
    return result


def selected_checkpoint(cfg):
    """Require both stages completed, then select minimum validation loss only."""
    for stage in ('stage1','stage2'):
        paths=stage_paths(cfg,stage)
        state=json.loads(paths['state'].read_text())
        contract=json.loads(paths['contract'].read_text())
        digest=canonical_hash({k:v for k,v in contract.items() if k != 'runtime'})
        if not state['complete'] or digest != state['contract_hash']:
            raise ValueError('Both stages must be complete with intact training contracts')
        if any(contract[key] != cfg[key] for key in ('model','training','preprocessing','augmentation','seed','baseline')):
            raise ValueError('Saved baseline contract differs from requested settings/model/manifest')
    selection=select_best_checkpoint(cfg)
    if not selection['complete']:
        raise ValueError('Selected checkpoint is incomplete')
    return {**selection,'checkpoint_sha256':sha256_file(selection['checkpoint']),
            'manifest_sha256':cfg['baseline']['source_manifest_sha256'],'threshold':0.5,
            'class_mapping':{'0':'non_glaucoma','1':'glaucoma'}}


def save_history_plot(cfg):
    fig=plot_training_history(cfg)
    path=stage_paths(cfg,'stage1')['metrics'].parent/'training_history.png'
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return str(path)


def _comparison(cfg, metrics):
    reference=json.loads((ROOT/protocol()['resnet50_test_metrics']).read_text())['methods']['resnet50']
    return {'split':'test', 'manifest_sha256':cfg['baseline']['source_manifest_sha256'],
            'threshold':0.5, cfg['model']['selected']:metrics, 'resnet50_archived':reference,
            'note':'Standalone comparison on identical image-level ACRIMA split; not a new ensemble or clinical validation.'}


def evaluate_test(cfg, *, enabled=False):
    """One explicit held-out test attempt after validation-only selection."""
    if enabled is not True:
        raise PermissionError('Baseline test disabled; explicitly opt in after both training stages')
    validate_frozen_manifest(cfg['metadata']['output'])
    selected=selected_checkpoint(cfg)
    directory=stage_paths(cfg,'stage1')['metrics'].parent/'test'
    if directory.exists():
        raise FileExistsError('Test already started; do not retune or overwrite the evaluated baseline')
    from glaucoma.utils.snapshots import reserve_test_attempt
    reserve_test_attempt(cfg,'baseline/'+cfg['model']['selected']+'/'+selected['contract_hash'])
    directory.mkdir(parents=True)
    write_json(directory/'selected_before_test.json',selected)  # before reading test pixels/rows
    model=recover_best_model(cfg,selected['stage'])
    if model.name != cfg['model']['selected'] or model.output_shape != (None,2):
        raise ValueError('Selected baseline identity/output mismatch')
    if sha256_file(selected['checkpoint']) != selected['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed during recovery')
    frame=manifest_partition(cfg['metadata']['output'],cfg,'test',cfg['baseline']['flat_image_root'])
    predictions=predict_model(model,frame,cfg,cfg['model']['selected'],'test',allow_baseline=True)
    scores=predictions.score.to_numpy();labels=predictions.label.to_numpy()
    metrics=classification_metrics(labels,(scores>=0.5).astype(int),scores)
    predictions.to_csv(directory/'private_predictions.csv',index=False)
    write_json(directory/'metrics.json',{'split':'test','threshold':0.5,'class_1':'glaucoma','metrics':metrics})
    write_json(directory/'resnet50_comparison.json',_comparison(cfg,metrics))
    _plots(labels,scores,metrics,directory)
    write_json(directory/'complete.json',{'n':len(predictions),'checkpoint_sha256':selected['checkpoint_sha256']})
    return metrics


def _plots(labels,scores,metrics,directory):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(8,4));FigureCanvasAgg(fig);axes=fig.subplots(1,2)
    cm=np.asarray(metrics['confusion_matrix']);axes[0].imshow(cm,cmap='Blues')
    for (i,j),value in np.ndenumerate(cm):axes[0].text(j,i,str(value),ha='center',va='center')
    axes[0].set(xlabel='Predicted',ylabel='True',xticks=[0,1],yticks=[0,1],title='Test confusion matrix')
    points=roc_points(labels,scores)
    axes[1].plot([p['false_positive_rate'] for p in points],[p['true_positive_rate'] for p in points])
    axes[1].plot([0,1],[0,1],'--',color='gray')
    axes[1].set(xlabel='False positive rate',ylabel='True positive rate',title="Test ROC-AUC: " + (f"{metrics['roc_auc']:.6f}" if metrics['roc_auc'] is not None else "undefined (one class)"))
    fig.tight_layout();fig.savefig(directory/'evaluation.png',dpi=150);fig.clear()
