"""Bounded six-process CPU/Gloo BF16 gradient-routing byte proof.

Unequal physical stage sizes and noncontiguous layer ownership; all six source
documents retain their own BF16 bit patterns, including signed zero and NaN
payloads. This tests transport only. Native NCCL AVG/model gates are not run.
"""
import argparse
import json
import os
from pathlib import Path
import signal


def worker(rank,output):
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from safetensors.torch import save_file
    import large_sft_token_gradient_route as route
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    rows=[(f'layer{i}.lora_A',torch.nn.Parameter(torch.zeros((i+1,2),dtype=torch.bfloat16)),i) for i in range(8)]
    description=route.layout(rows,[i%6 for i in range(60)])
    send=torch.empty((6,description['elements_by_owner'][rank]),dtype=torch.bfloat16)
    def bits(document,owner,entry):
        value=(torch.arange(entry['elements'],dtype=torch.int32).reshape(entry['shape'])*17
            +document*509+owner*37+int(entry['name'].split('.')[0][5:])*11).to(torch.int16)
        value.flatten()[0]=-32768 if document%2 else 32767
        return value
    for document in range(6):
        slots=route.document_slots(send,description,rank,document)
        for entry in description['entries']:
            if entry['owner']==rank:slots[entry['name']].copy_(bits(document,rank,entry).view(torch.bfloat16))
    dist.init_process_group('gloo',init_method=(output/'rendezvous').as_uri(),rank=rank,world_size=6,timeout=timedelta(seconds=25))
    try:
        received=route.route(torch,dist,send,description);route.assign(rows,received,description)
        checks=[]
        for (name,p,_),entry in zip(rows,description['entries']):
            check=torch.equal(p.grad.view(torch.int16),bits(rank,entry['owner'],entry))
            checks.append(dict(name=name,all_BF16_gradient_bits=check));assert check
        save_file(dict(sent=send,received=received),str(output/f'rank{rank}.safetensors'))
        (output/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,passed=True,checks=checks,
            unequal_input_splits=[description['elements_by_owner'][rank]]*6,
            unequal_output_splits=description['elements_by_owner'],GPU_work=False,native_AVG_run=False,
            torch_version=torch.__version__,torch_git_version=torch.version.git_version),indent=2)+'\n')
    finally:dist.destroy_process_group()


def run(output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60second CPU routing bound')))
    signal.alarm(60);output.mkdir(parents=True,exist_ok=False)
    import torch.multiprocessing as mp
    mp.spawn(worker,args=(output,),nprocs=6,join=True)
    reports=[json.loads((output/f'rank{rank}.json').read_text()) for rank in range(6)]
    assert all(row['passed'] for row in reports)
    (output/'result.json').write_text(json.dumps(dict(schema='large_sft_token_gradient_route_CPU_v1',passed=True,
        complete=True,world_size=6,rank_checks=reports,scope=__doc__,GPU_work=False,
        MFU_qualified=False,training_quality_qualified=False),indent=2)+'\n')
    signal.alarm(0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.output.resolve())
