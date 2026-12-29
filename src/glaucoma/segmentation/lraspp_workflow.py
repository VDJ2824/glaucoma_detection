"""Standalone LR-ASPP training/evaluation; reuse Notebook 11's tensors and metrics."""
import json

import numpy as np
import pandas as pd

from .lraspp_data import EXPERIMENT,paths,verify
from .segformer_data import write_json
from .segformer_workflow import evaluate_model
from glaucoma.utils.drive_handoff import sha256_file


def fit(run,image_root,mask_root,*,experiment=EXPERIMENT,smoke=False,smoke_count=4):
    import torch
    from torch.utils.data import DataLoader
    from .lraspp_model import build_pretrained,architecture
    from .segformer_model import FundusDataset,seed_everything,segmentation_loss
    p,config,frame=verify(run,experiment);settings=config['settings'];seed_everything(settings['seed'])
    out=paths(run,experiment+'_smoke') if smoke else p
    if out['state'].exists() or out['checkpoint'].parent.exists():raise FileExistsError('Existing LR-ASPP fit preserved; choose a new experiment for another attempt')
    selected=frame.loc[frame.split.eq('train')]
    if smoke:
        if not 2<=smoke_count<=8:raise ValueError('Smoke uses 2–8 frozen TRAIN examples')
        selected=selected.sample(n=smoke_count,random_state=settings['seed'])
    dataset=FundusDataset(selected,image_root,mask_root,settings,split='train',augment=not smoke)
    loader=DataLoader(dataset,batch_size=settings['batch_size'],shuffle=True,num_workers=0,drop_last=False,
                      generator=torch.Generator().manual_seed(settings['seed']))
    model,pretrained=build_pretrained(settings['seed'])
    device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    state=dict(status='incomplete',smoke=smoke,config_sha256=sha256_file(p['config']),
        assignments_sha256=sha256_file(p['splits']),pretrained=pretrained,device=device,
        image_ids=selected.image_id.tolist() if smoke else None)
    out['checkpoint'].parent.mkdir(parents=True,exist_ok=False);write_json(out['state'],state)
    rows=[];updates=0;best=-1.0;wait=0;smoke_input=None
    for epoch in range(1,2 if smoke else settings['epochs']+1):
        dataset.epoch=epoch;model.train();total=0.0;count=0
        for x,y in loader:
            model.train()
            # Same final-partial-batch convention as Notebook 11.
            if len(x)==1:
                for layer in model.modules():
                    if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
            x=x.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True)
            loss=segmentation_loss(model(pixel_values=x).logits,y,settings['loss'],settings['dice_weight'],settings['class_weights'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite LR-ASPP loss; incomplete attempt retained')
            loss.backward()
            if any(not torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):raise ValueError('Nonfinite LR-ASPP gradient')
            optimizer.step();updates+=1;total+=float(loss.detach())*len(x);count+=len(x)
            if smoke:smoke_input=x.detach().cpu();break
        summary,records,_=evaluate_model(model,selected if smoke else frame,image_root,mask_root,config,
                                        split='train' if smoke else 'validation',show=min(3,smoke_count) if smoke else 0)
        score=(summary['raw']['all']['disc_dice']+summary['raw']['all']['cup_dice'])/2
        row=dict(epoch=epoch,loss=total/count,selection_mean_disc_cup_dice=score,
            disc_dice=summary['raw']['all']['disc_dice'],cup_dice=summary['raw']['all']['cup_dice'],updates=updates)
        rows.append(row);print(row)
        if score>best:
            best=score;wait=0
            saved=dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},pretrained=pretrained,
                architecture='lraspp_mobilenet_v3_large',classes=config['classes'],
                config_sha256=state['config_sha256'],assignments_sha256=state['assignments_sha256'])
            torch.save(saved,out['checkpoint'])
            state.update(best_epoch=epoch,best_score=score,best_sha256=sha256_file(out['checkpoint']))
        else:wait+=1
        write_json(out['history'],rows);out['epochs'].parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(out['epochs'],index=False)
        write_json(out['state'],dict(state,completed_epochs=epoch,optimizer_updates=updates))
        if not smoke and wait>=settings['patience']:break
    if smoke:
        # Strict native checkpoint reload with no ImageNet download or optimizer update.
        model.eval()
        with torch.no_grad():expected=model(pixel_values=smoke_input.to(device)).logits.cpu()
        reloaded=architecture();saved=torch.load(out['checkpoint'],map_location='cpu',weights_only=True)
        reloaded.load_state_dict(saved['model_state'],strict=True);reloaded.to(device).eval()
        with torch.no_grad():actual=reloaded(pixel_values=smoke_input.to(device)).logits.cpu()
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        state['checkpoint_reload_verified']=True
        write_json(out['metrics']/'smoke.json',dict(finite_forward_backward=True,checkpoint_reload_verified=True,
            max_logit_difference=float((actual-expected).abs().max()),optimizer_updates=updates,summary=summary,records=records))
    state.update(status='complete',completed_epochs=len(rows),optimizer_updates=updates)
    write_json(out['state'],state)
    return state


def load_selected(run,experiment=EXPERIMENT,device=None):
    import torch
    from .lraspp_model import architecture,WEIGHTS_ID
    p,config,frame=verify(run,experiment);state=json.loads(p['state'].read_text())
    if (state.get('status')!='complete' or state.get('smoke') or not state['pretrained'].get('backbone_verified')
        or state['pretrained']['weights_identifier']!=WEIGHTS_ID
        or state['config_sha256']!=sha256_file(p['config']) or state['assignments_sha256']!=sha256_file(p['splits'])
        or state['best_sha256']!=sha256_file(p['checkpoint'])):raise ValueError('Selected LR-ASPP checkpoint/provenance mismatch')
    saved=torch.load(p['checkpoint'],map_location='cpu',weights_only=True)
    if (saved.get('architecture')!='lraspp_mobilenet_v3_large' or saved.get('classes')!=config['classes']
        or any(saved.get(k)!=state[k] for k in ('pretrained','config_sha256','assignments_sha256'))):
        raise ValueError('Checkpoint architecture/class/selection metadata mismatch')
    model=architecture();model.load_state_dict(saved['model_state'],strict=True)
    model.to(device or ('cuda' if torch.cuda.is_available() else 'cpu')).eval()
    return model,p,config,frame,state


def evaluate(run,image_root,mask_root,*,experiment=EXPERIMENT,split='validation',validation_reviewed=False,show=0):
    if split not in {'validation','test'}:raise ValueError('Use validation or explicit test')
    model,p,config,frame,state=load_selected(run,experiment)
    destination=p['metrics']/f'{split}.json'
    if destination.exists():raise FileExistsError('Existing evaluation preserved; do not retune/repeat held-out testing')
    if split=='test':
        if not validation_reviewed:raise ValueError('Review validation, then explicitly set VALIDATION_REVIEWED=True')
        validation=json.loads((p['metrics']/'validation.json').read_text())
        if validation['best_sha256']!=state['best_sha256'] or validation['assignments_sha256']!=state['assignments_sha256']:
            raise ValueError('Validation checkpoint/split differs')
        reservation=p['metrics']/'test_started.json'
        if reservation.exists():raise FileExistsError('Final test already started; preserve its prior attempt')
        write_json(reservation,dict(best_sha256=state['best_sha256'],prediction='raw argmax'))
    summary,records,_=evaluate_model(model,frame,image_root,mask_root,config,split=split,show=show)
    summary.update(best_sha256=state['best_sha256'],assignments_sha256=state['assignments_sha256'],
                   small_cup=config['small_cup'],official_test_coverage=config['official_test_coverage'] if split=='test' else None)
    flat=[{k:v for k,v in r.items() if k!='transform'} for r in records]
    pd.DataFrame(flat).to_csv(p['metrics']/f'{split}_per_image.csv',index=False)
    write_json(p['metrics']/f'{split}_transforms.json',[dict(image_id=r['image_id'],**r['transform']) for r in records])
    summary['per_image_sha256']=sha256_file(p['metrics']/f'{split}_per_image.csv')
    write_json(destination,summary)
    return summary
