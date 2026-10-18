"""Current actual-forward cache and full VJP at the 4090 source geometry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

from small_sft_forward_cache import ForwardCache,load
from small_sft_zero_reconstruction_binding import configure_math

HERE = Path(__file__).resolve().parent


def pipeline(torch,x,incoming,weights,chunk):
    cache = ForwardCache(torch,budgets={6144:4*2**30,12288:0},first_module_only=False)
    fast = load(HERE/'research/small_sft_util50_bf16_lean_epilogues.py','source_chunk_math')
    original_product,original_vjp = fast.product,fast.input_vjp
    calls,phase = [],['forward']

    def product(t,value,weight):
        calls.append(dict(phase=phase[0],rows=value.shape[1],pointer=weight.data_ptr(),shape=list(weight.shape),stride=list(weight.stride())))
        return original_product(t,value,weight)
    fast.product = product
    configure_math(fast,torch,cache)
    module = type('FrozenLayer',(),{})()
    module.gate_proj,module.up_proj,module.down_proj = [SimpleNamespace(weight=w) for w in weights]

    def original(_,part):
        gate,up = fast.product(torch,part,weights[0]),fast.product(torch,part,weights[1])
        cache.save_active(gate,up)
        return fast.product(torch,fast.gate.apply(torch,gate,up),weights[2])

    def execute():
        with torch.no_grad():
            phase[0] = 'forward'
            call = cache.begin_forward(module,x,chunk)
            outputs = []
            for index,part in enumerate(x.split(chunk,1)):
                with torch.enable_grad(),torch.autograd.graph.saved_tensors_hooks(lambda value:value.detach(),lambda value:value):
                    result = cache.produce(call,index,original,module,part)
                outputs.append(result.detach());del result
            y = torch.cat(outputs,1)
            phase[0] = 'backward'
            dx = cache.vjp_parts(torch,fast,module,x,incoming,chunk)
            cache.assert_drained()
        return y,dx

    def uninstrument():
        fast.product,fast.input_vjp = original_product,original_vjp
        configure_math(fast,torch,cache)
    return SimpleNamespace(run=execute,cache=cache,calls=calls,uninstrument=uninstrument)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import torch
    from safetensors.torch import load_file
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    metrics = load(HERE/'research/sft_mfu_20261013/attention_probe.py','source_chunk_metrics')
    metrics.POLICY.update(forward_relative_L2_max=.01,gradient_relative_L2_max=.02,
                          forward_max_error_over_reference_peak=.1,gradient_max_error_over_reference_peak=.2)
    metadata = json.loads((args.capture/'metadata.json').read_text())
    report = dict(GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],capability=list(torch.cuda.get_device_capability()),
        policy=metrics.POLICY,widths={},scope='Retained BF16 operands cropped to19924 source-owned rows. Current one real forward+INT8 narrow cache or wide zero replay+all3fullVJP products; no P2P/model/whole-job/MFU qualification.')
    for width in (6144,12288):
        path = args.capture/f'{width}.safetensors'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert metadata[str(width)]['completed'] and metadata[str(width)]['sha256']==digest
        cpu = load_file(str(path))
        x = cpu['inputs'][:,:19924].cuda().detach().requires_grad_(True)
        incoming = cpu['incoming'][:,:19924].cuda()
        weights = tuple(cpu[name].cuda() for name in ('gate_proj','up_proj','down_proj'))
        assert x.shape==(1,19924,1536) and weights[0].shape==(width,1536)
        ys,dxs = [],[]
        for part,dy in zip(x.split(2048,1),incoming.split(2048,1)):
            z = part.detach().float().requires_grad_(True)
            wg,wu,wd = [w.float() for w in weights]
            y = torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(z,wg),approximate='tanh')*torch.nn.functional.linear(z,wu),wd)
            ys.append(y.detach().cpu());dxs.append(torch.autograd.grad(y,z,dy.float())[0].cpu())
        oracle = dict(Y=torch.cat(ys,1).unsqueeze(2),dX=torch.cat(dxs,1).unsqueeze(1))
        del ys,dxs,z,y,wg,wu,wd
        result = dict(input_sha256=digest,active_incoming_rows=int(incoming.ne(0).any(-1).sum()),cases={})
        report['widths'][str(width)] = result
        control = 2048 if width==6144 else 8192
        for label,chunk in [('control_before',control),('large_source',16384),('control_after',control)]:
            try:
                operator = pipeline(torch,x,incoming,weights,chunk)
                y,dx = operator.run()
                comparisons = dict(Y=metrics.metrics(torch,y.cpu().unsqueeze(2),oracle['Y'],'Y'),
                                   dX=metrics.metrics(torch,dx.cpu().unsqueeze(1),oracle['dX'],'dX'))
                coverage = {}
                for name,weight in zip(('dX_gate','dX_up','dMiddle'),weights):
                    selected = [entry for entry in operator.calls if entry['phase']=='backward' and entry['pointer']==weight.data_ptr()
                                and entry['shape']==list(weight.T.shape) and entry['stride']==list(weight.T.stride())]
                    coverage[name] = sum(entry['rows'] for entry in selected)
                assert set(coverage.values())=={19924}
                row = dict(chunk=chunk,comparisons=comparisons,full_VJP_rows=coverage,cache=operator.cache.receipt())
                del y,dx
                operator.uninstrument()
                events,walls = [],[]
                if all(item['passed'] for item in comparisons.values()):
                    for _ in range(2):operator.run()
                    torch.cuda.synchronize()
                    for _ in range(7):
                        begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        started = time.perf_counter();begin.record();value = operator.run();end.record();end.synchronize()
                        walls.append(time.perf_counter()-started);events.append(begin.elapsed_time(end)/1000);del value
                row.update(event_seconds=events,wall_seconds=walls,peak_allocated_bytes=torch.cuda.max_memory_allocated())
                del operator
            except Exception as error:
                row = dict(failed=type(error).__name__+': '+str(error))
            result['cases'][label] = row
            (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            print(json.dumps(dict(width=width,case=label,**row)),flush=True)
        del x,incoming,weights,cpu,oracle
    assert torch.cuda.max_memory_allocated()<12*2**30
