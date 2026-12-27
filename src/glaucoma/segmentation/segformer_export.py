"""Separate opt-in ONNX feasibility check; training success never depends on export."""
from pathlib import Path
import time

import numpy as np

from .segformer_data import normalize_rgb,measure,write_json
from .segformer_workflow import load_selected
from .unet_data import load_sample,inverse_classes


def check_export(run,image_root,mask_root,*,experiment='segformer_b0_v1',examples=3,repeats=5):
    """Fixed batch-one target-grid logits; CPU timing and original-coordinate validation parity."""
    model,p,config,frame,state=load_selected(run,experiment,device='cpu')
    if not (p['metrics']/'validation.json').is_file():raise ValueError('Validate the selected checkpoint before export')
    if p['exports'].exists():raise FileExistsError('Existing export attempt preserved; inspect its feasibility.json')
    p['exports'].mkdir(parents=True)
    report=dict(status='failed',best_sha256=state['best_sha256'],batch_size=1,
                input_size=config['settings']['input_size'],browser_tested=False,
                limitations='CPU model-only timing excludes preprocessing/transfers; browser WebGPU/WASM, memory, load time and device parity remain untested')
    try:
        import torch
        import onnxruntime as ort
        from .segformer_model import GridLogits
        if type(examples)!=int or examples<1 or type(repeats)!=int or repeats<1:raise ValueError('Positive examples/repeats required')
        selected=frame.loc[frame.split.eq('validation')].sort_values('image_id').head(examples)
        row=selected.iloc[0].to_dict()
        x,_,_,_=load_sample(row,image_root,mask_root,config['settings']['input_size'])
        tensor=torch.from_numpy(normalize_rgb(x))[None]
        wrapper=GridLogits(model,config['settings']['input_size']).eval()
        destination=p['exports']/'model.onnx'
        with torch.no_grad():
            torch.onnx.export(wrapper,(tensor,),str(destination),input_names=['pixel_values'],output_names=['logits'],
                              opset_version=17,dynamo=False,external_data=False)
        session=ort.InferenceSession(str(destination),providers=['CPUExecutionProvider'])
        records=[]
        for row in selected.to_dict('records'):
            x,_,transform,reference=load_sample(row,image_root,mask_root,config['settings']['input_size'])
            array=normalize_rgb(x)[None];tensor=torch.from_numpy(array)
            with torch.no_grad():expected=wrapper(tensor).numpy()
            actual=session.run(['logits'],{'pixel_values':array})[0]
            pred1=inverse_classes(expected.argmax(1)[0],transform);pred2=inverse_classes(actual.argmax(1)[0],transform)
            m1=measure(reference,pred1,config['small_cup']['cutoff']);m2=measure(reference,pred2,config['small_cup']['cutoff'])
            agreement=measure(pred1,pred2,config['small_cup']['cutoff']) if (pred1==2).any() and (pred1>0).any() else None
            usable1=m1['predicted_vcdr'];usable2=m2['predicted_vcdr']
            difference=abs(usable1-usable2) if usable1 is not None and usable2 is not None else None
            records.append(dict(image_id=row['image_id'],max_logit_absolute_error=float(np.abs(expected-actual).max()),
                logits_close=bool(np.allclose(expected,actual,rtol=1e-3,atol=1e-4)),
                pytorch=m1,onnx=m2,disc_dice_difference=abs(m1['disc_dice']-m2['disc_dice']),
                cup_dice_difference=abs(m1['cup_dice']-m2['cup_dice']),vcdr_difference=difference,
                vcdr_usability_agrees=(usable1 is None)==(usable2 is None),
                between_predictions=agreement))
        for _ in range(2):
            with torch.no_grad():wrapper(tensor)
            session.run(None,{'pixel_values':array})
        timings={}
        for name in ('pytorch','onnx'):
            started=time.perf_counter()
            for _ in range(repeats):
                if name=='pytorch':
                    with torch.no_grad():wrapper(tensor)
                else:session.run(None,{'pixel_values':array})
            timings[name+'_cpu_ms']=(time.perf_counter()-started)*1000/repeats
        passes=all(r['logits_close'] and r['disc_dice_difference']<=1e-3 and r['cup_dice_difference']<=1e-3
                   and r['vcdr_usability_agrees'] and (r['vcdr_difference'] is None or r['vcdr_difference']<=1e-3) for r in records)
        report.update(status='passed' if passes else 'parity_failed',file_bytes=destination.stat().st_size,
                      onnxruntime_version=ort.__version__,timing_repeats=repeats,**timings,examples=records,
                      tolerances=dict(logit_rtol=1e-3,logit_atol=1e-4,dice_absolute=1e-3,vcdr_absolute=1e-3))
    except Exception as exc:
        # Keep failure separate from training state; no credentials are included.
        report.update(error_type=type(exc).__name__,error='Export/parity failed; inspect this runtime and optional ONNX dependencies. Training artifacts are unchanged.')
    write_json(p['exports']/'feasibility.json',report)
    return report
