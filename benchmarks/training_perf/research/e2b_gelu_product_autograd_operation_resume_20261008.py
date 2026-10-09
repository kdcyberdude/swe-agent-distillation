"""Default-off full native/candidate local VJP bytes on retained BF16 operands."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = [('captured_narrow',7892,1),('retained_prefix_narrow',1024,1),('duplicated_prefix_wide',1024,2)]
UUIDS = ['GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''): h.update(data)
    return h.hexdigest()


def run(plan, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Autograd170s')))
    signal.setitimer(signal.ITIMER_REAL,170)
    assert plan['schema'] == 'e2b_gelu_product_autograd_operation_plan_v1' and plan['dispatch_admitted'] is True
    assert plan['cases'] == [list(c) for c in CASES]
    assert plan['budget'] == {'CPU_threads':1,'host_RAM_GiB':8,'GPU_NVML_added_GiB':4,
        'GPU_allocator_GiB':3.5,'worker_seconds':170,'external_seconds':180}
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == UUIDS and len(os.sched_getaffinity(0)) == 1
    for path,digest in plan['source_sha256'].items(): assert sha(path) == digest,path
    assert sha(plan['fixture']['path']) == plan['fixture']['sha256']
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((1,4))
    assert not output.exists(); output.mkdir(parents=True)
    (output/'executed-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    os.environ['TRITON_CACHE_DIR'] = str(output/'triton-cache')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import e2b_gelu_product_autograd_resume_20261008 as candidate
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    with safe_open(plan['fixture']['path'],framework='pt',device='cpu') as retained:
        inputs = {n:retained.get_tensor(n) for n in ('G','U','gZ','A','Z','gU')}
    assert all(t.dtype == torch.bfloat16 and list(t.shape) == [1,7892,6144] for t in inputs.values())
    stages = []
    for device,physical in enumerate((1,4)):
        torch.cuda.set_device(device)
        assert list(torch.cuda.get_device_capability(device)) == plan['capabilities'][str(physical)]
        assert str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-').lower() == UUIDS[device].removeprefix('GPU-').lower()
        torch.cuda.set_per_process_memory_fraction(3.5*2**30/torch.cuda.get_device_properties(device).total_memory,device)
        for case,tokens,repeat_width in CASES:
            logical = {n:t[:,:tokens].repeat(1,1,repeat_width).contiguous().to(device) for n,t in inputs.items()}
            torch.cuda.reset_peak_memory_stats(device)
            gate,up = logical['G'].detach().requires_grad_(True),logical['U'].detach().requires_grad_(True)
            activation = torch.nn.functional.gelu(gate,approximate='tanh'); native = activation*up
            native_grad = torch.autograd.grad(native,(gate,up),logical['gZ'],retain_graph=False,create_graph=False)
            output_value = candidate.product(gate,up)
            candidate_grad = torch.autograd.grad(output_value,(gate,up),logical['gZ'],retain_graph=False,create_graph=False)
            proof = {'native.A':activation.detach(),'native.Z':native.detach(),'candidate.Z':output_value.detach(),
                'native.gG':native_grad[0],'native.gU':native_grad[1],
                'candidate.gG':candidate_grad[0],'candidate.gU':candidate_grad[1],
                'represented.A':logical['A'],'represented.Z':logical['Z'],'represented.gU':logical['gU']}
            for n,tensor in proof.items(): assert bool(torch.isfinite(tensor).all()),n
            matches = {n:torch.equal(proof['native.'+n].view(torch.int16),proof['candidate.'+n].view(torch.int16)) for n in ('Z','gG','gU')}
            captured = {n:torch.equal(proof['native.'+n].view(torch.int16),proof['represented.'+n].view(torch.int16)) for n in ('A','Z','gU')}
            assert all(matches.values()) and all(captured.values())
            exported = {n:t.detach().cpu().contiguous() for n,t in proof.items()}
            path = output/f'GPU{physical}-{case}.safetensors'; save_file(exported,str(path))
            stages.append({'physical_GPU':physical,'UUID':UUIDS[device],'capability':plan['capabilities'][str(physical)],
                'case':case,'tokens':tokens,'repeat_width':repeat_width,'shape':[1,tokens,6144*repeat_width],
                'proof':str(path),'proof_sha256':sha(path),'full_byte_matches':matches,'captured_native_matches':captured,
                'tensor_hashes':{n:hashlib.sha256(memoryview(t.view(torch.uint8).numpy())).hexdigest() for n,t in exported.items()},
                'finite':True,'peak_allocator_reserved_bytes':torch.cuda.max_memory_reserved(device),
                'input_grad_buffers_unchanged':gate.grad is None and up.grad is None})
            del logical,gate,up,activation,native,native_grad,output_value,candidate_grad,proof,exported,tensor
            torch.cuda.synchronize(device);torch.cuda.empty_cache()
    result = {'schema':'e2b_gelu_product_autograd_operation_result_v1','status':'COMPLETED_FULL_LOCAL_VJP_BYTE_SCREEN',
        'stages':stages,'plan_sha256':sha(plan['admitted_plan_path']),'worker_sha256':sha(__file__),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'inherited_leases':leases,
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'higher_order_autograd_qualified':False,'actual_wide_model_inputs_captured':False,
        'native_backward_arithmetic_changed':False,'performance_qualified':False,
        'training_quality_qualified':False,'automatic_promotion':False}
    assert result['wall_seconds'] <= 170 and result['peak_RSS_bytes'] <= 8*2**30
    with (output/'autograd-operation.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({'status':result['status'],'seconds':result['wall_seconds']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--run',action='store_true');args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_admitted':False,'Torch_imported':'torch' in sys.modules,'GPU_calls':0}));return
    assert args.plan and args.output
    run(json.loads(args.plan.read_text()),args.output)


if __name__ == '__main__':main()
