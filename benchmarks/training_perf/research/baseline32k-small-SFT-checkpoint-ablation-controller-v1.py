"""Original controller lifecycle; stopped preclip comparison is diagnostic only."""
from pathlib import Path
import hashlib
import time
worker=__import__('baseline32k-small-SFT-checkpoint-ablation-worker-v1')
prior=__import__('baseline32k-small-SFT-native-window-pilot-controller-v1')
old=prior.old
POLICY=prior.POLICY

def compare(output,results,plan,deadline):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1);began=time.monotonic();reports=[]
    for rank,row in enumerate(results):
        value=row['rows'][1]
        worker.require(value['finite_gradient_count']==100 and value['preclip'] is True
            and value['optimizer_step']==0 and value['initial_adapter_sha256']==plan['baseline']['initial_adapter_sha256'][rank],
            'All100 original preclip grads before measured Adam')
        path=output/f'rank{rank}.gradients.safetensors';provenance=output/f'rank{rank}.checkpoint-provenance.json'
        worker.require(provenance.stat().st_size<=2*2**20 and not worker.read(provenance)['restoration_errors'],
            'Bounded owned replay provenance and original restoration')
        comparisons={}
        actual_digest=hashlib.sha256()
        with safe_open(str(path),framework='pt',device='cpu') as actual:
            worker.require(set(actual.keys())=={f'parameter_{i}' for i in range(100)},'Actual100 saved gradients')
            for name,reference in plan['gradient_controls'].items():
                worker.require(prior.stat(reference['path'])==reference['stat'],'Retained gradient control stat')
                with safe_open(reference['path'],framework='pt',device='cpu') as control:
                    metrics=[];control_digest=hashlib.sha256()
                    for i in range(100):
                        worker.require(time.monotonic()-began<45 and time.monotonic()<deadline,
                            'Original bounded stopped CPU comparison and110s total controller')
                        key=f'parameter_{i}';a,b=actual.get_tensor(key),control.get_tensor(key)
                        worker.require(a.shape==b.shape and a.dtype==b.dtype,'Same represented gradient geometry')
                        if name=='native':actual_digest.update(a.contiguous().view(torch.uint8).numpy().tobytes())
                        if rank==0:control_digest.update(b.contiguous().view(torch.uint8).numpy().tobytes())
                        metric=prior.metrics(torch,a,b,'raw_gradient');metric.update(key=key,parameter_name=value['parameter_names'][i]);metrics.append(metric)
                    if rank==0:worker.require(control_digest.hexdigest()==reference['gradient_sha256'],
                        'Actual retained preclip control payload joins paid digest')
                    comparisons[name]=prior.summarize(metrics)
                worker.require(prior.stat(reference['path'])==reference['stat'],'Retained control unchanged after read')
        worker.require(actual_digest.hexdigest()==value['gradient_sha256'],'Actual saved preclip payload joins original computed digest')
        reports.append(dict(rank=rank,comparisons=comparisons,gradient_sha256=value['gradient_sha256'],
            norm=value['adapter_grad_norm'],global_loss_contribution=value['global_loss_contribution'],
            provenance_complete=worker.read(provenance)['capture_complete']))
    worker.require(len({r['gradient_sha256'] for r in reports})==1,'All6 actual DDP reduced raw gradients agree')
    result=dict(completed=True,per_rank=reports,comparison_policy=POLICY,CPU_seconds=time.monotonic()-began,
        measured_Adam_steps=0,original_bounds_unchanged=True,numerical_qualified=False,quality_qualified=False,
        performance_qualified=False,useful_MFU=None)
    worker.write(output/'checkpoint-ablation.json',result)
    return result

EDITS=[("all(len(r['rows']) == 2 and r['rows'][1]['optimizer_step'] == 1 for r in results)",
    "all(len(r['rows']) == 2 and r['rows'][1]['optimizer_step'] == 0 and r['rows'][1]['preclip'] is True for r in results)",1),
    ('full_training_fit=passed','full_training_fit=False',1),
    ("    worker.require(passed, 'Native group operation did not complete on all six ranks')\n",
     "    worker.require(passed, 'Native group operation did not complete on all six ranks')\n    compare(output,results,plan,deadline=began+110)\n",1)]
main=worker.observer.private(old.main,None,EDITS,globals_override=dict(WORKER=worker.ENTRY,compare=compare))
if __name__=='__main__':main()
