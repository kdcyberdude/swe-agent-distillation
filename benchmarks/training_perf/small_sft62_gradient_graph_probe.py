"""Bounded actual100gradient native/graph/native operation screen; no useful SFT credit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

from gpu_queue import UUIDS
import small_sft62_gradient_batch as original
import small_sft62_gradient_graph as candidate

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent/'results/training_perf/gpu_queue/jobs/small-sft62-critical-path-nsys-20261019-v1/worker'


def compare(torch,parameters,names,validation,device):
    before=original.native(torch,parameters,names,True,1,device)
    after=validation(torch,parameters,names,True,1,device)
    assert before[0].hexdigest()==after[0].hexdigest() and torch.equal(before[1],after[1])
    assert before[3]==after[3] and before[2].keys()==after[2].keys()
    assert all(torch.equal(before[2][k],after[2][k]) for k in before[2])
    return dict(exact_hash_norm_count_and100snapshots=True,active_A=after[3],norm_squared=float(after[1]))


def timing(torch,function,parameters,names,device):
    values=[]
    for _ in range(15):
        torch.cuda.synchronize(device);start=time.perf_counter()
        result=function(torch,parameters,names,True,2,device)
        float(result[1].sqrt())
        torch.cuda.synchronize(device);values.append(time.perf_counter()-start)
    return dict(mean_seconds=statistics.mean(values),median_seconds=statistics.median(values),calls=15,seconds=values)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=list(UUIDS):raise ValueError('Exact queue-owned GPUs0–5 required')
    output=a.output;output.mkdir(parents=True,exist_ok=False)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    report=dict(passed=False,performance_gate_passed=False,devices=[],useful_SFT_FLOPs=0,
        scope='Retained actual100gradient validation, both GPU classes.15complete validation/hash/norm-read calls per bracket, all warmup/capture outside timing; no model/600 or training-quality claim.')
    for rank in (0,2):
        device=torch.device('cuda',rank);torch.cuda.set_device(device)
        data=load_file(str(FIXTURE/f'rank{rank}.gradients.safetensors'),device=str(device))
        metadata=json.loads((FIXTURE/f'rank{rank}.training-state.json').read_text())
        names=metadata['parameter_names'];parameters=[SimpleNamespace(grad=data[f'parameter_{i}']) for i in range(100)]
        assert len(names)==100
        for _ in range(3):
            warmed=original.native(torch,parameters,names,True,2,device)
            float(warmed[1].sqrt());torch.cuda.synchronize(device)
        before=timing(torch,original.native,parameters,names,device)
        validation=candidate.Validation()
        for repetition in range(3):validation(torch,parameters,names,True,repetition,device)
        actual=compare(torch,parameters,names,validation,device)
        current=timing(torch,validation,parameters,names,device)
        after=timing(torch,original.native,parameters,names,device)
        for name,p_ in zip(names,parameters):
            if 'lora_A' in name:p_.grad.fill_(.03125)
        active=compare(torch,parameters,names,validation,device)
        assert active['active_A']==sum('lora_A' in name for name in names)
        parameters[0].grad.view(-1)[0]=float('nan')
        rejected=[]
        for function in (original.native,validation):
            try:function(torch,parameters,names,True,2,device)
            except RuntimeError:rejected.append(True)
        assert len(rejected)==2
        for p_ in parameters:p_.grad.zero_()
        zero=compare(torch,parameters,names,validation,device)
        assert zero['norm_squared']==0 and zero['active_A']==0
        saving=min(before['mean_seconds'],after['mean_seconds'])-current['mean_seconds']
        drift=abs(before['mean_seconds']-after['mean_seconds'])
        row=dict(rank=rank,UUID=UUIDS[rank],before=before,candidate=current,after=after,
            saving_seconds=saving,control_drift_seconds=drift,performance_gate_passed=saving>max(.005,drift),
            exact_actual=actual,synthetic_dense_A=active,synthetic_allzero=zero,nonfinite_rejected=True,
            native_operations_captured=True,peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            fixture_sha256=hashlib.sha256((FIXTURE/f'rank{rank}.gradients.safetensors').read_bytes()).hexdigest())
        assert row['peak_reserved_bytes']<2*2**30
        report['devices'].append(row)
        validation.write(output,rank)
        (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        del validation,data,parameters
    report.update(passed=True,performance_gate_passed=all(v['performance_gate_passed'] for v in report['devices']),model_binaries_written=0)
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
