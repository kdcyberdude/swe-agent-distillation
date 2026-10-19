"""Shortlist q5 tiling at31B geometry using a retained E2B-input proxy."""
import argparse
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run, sha, validate_device_identity


def represented_proxy(q, k, v, length, count):
    """Replicate four original KV groups; these are not31B activations."""
    import torch
    if not 1 <= count <= 5 or not count <= length <= len(k):
        raise ValueError('Require represented causal rows and at most five queries')
    if q.shape[1:] != (4096,) or k.shape != v.shape or k.shape[1:] != (512,):
        raise ValueError('Require the original8Q/1KV/512 input geometry')
    padding = (-length) % 32
    def pages(value):
        padded = torch.cat((value[:length],value.new_full((padding,512),float('nan'))))
        return padded.reshape(-1,32,1,512).repeat(1,1,4,1)
    query = q[length-count:length].reshape(count,8,512).repeat(1,4,1)
    return query,pages(k),pages(v)


def worker(capture, reference, output, *, candidate_builder=None, candidate_name='M32', exact_bytes=True):
    import torch
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_attention_numeric import reference as fp64_reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_decode_probe import graph_call,timings
    from inference_adk_qat_query5_tile import build
    from inference_adk_qat_numeric import error_metrics
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert visible.startswith('GPU-') and ',' not in visible
    prop = torch.cuda.get_device_properties(0)
    validate_device_identity(prop,visible)
    control = json.loads((reference/'audit.json').read_text())
    assert control['passed'] and sha(capture/'manifest.json') == control['original_capture_manifest_sha256']
    assert sha(capture/'projection_inputs.safetensors') == control['original_capture_tensor_sha256']
    manifest = json.loads((capture/'manifest.json').read_text())
    global_inputs = [(name,meta) for name,meta in manifest['attention'].items() if meta['sliding_window'][0] == -1]
    assert len(global_inputs) == 1
    name,meta = global_inputs[0]
    assert (meta['head_size'],meta['num_heads'],meta['num_kv_heads']) == (512,8,1)
    inputs = load_file(capture/'projection_inputs.safetensors')
    q,k,v = [inputs[name+'.'+part] for part in ('q','k','v')]
    output.mkdir(exist_ok=False)
    candidate = (candidate_builder or build)(unified_attention)
    flush = torch.empty(256*1024**2,dtype=torch.uint8,device='cuda')
    reports,saved = [],{}
    for length,count in ((257,1),(257,4),(257,5),(8193,5),(31485,5)):
        query,key,value = [x.cuda() for x in represented_proxy(q,k,v,length,count)]
        rows = torch.arange(length-count,length)
        exact = fp64_reference(q[:length],k[:length],v[:length],rows,meta).reshape(count,8,512).repeat(1,4,1).reshape(count,-1)
        cumulative = torch.tensor([0,count],dtype=torch.int32,device='cuda')
        lengths = torch.tensor([length],dtype=torch.int32,device='cuda')
        table = torch.arange(len(key),dtype=torch.int32,device='cuda')[None]
        eager = {}
        scratch = dict(seq_threshold_3D=128,num_par_softmax_segments=16,
            softmax_segm_output=torch.empty((count,32,16,512),dtype=torch.float32,device='cuda'),
            softmax_segm_max=torch.empty((count,32,16),dtype=torch.float32,device='cuda'),
            softmax_segm_expsum=torch.empty((count,32,16),dtype=torch.float32,device='cuda')) if candidate_builder else {}
        for backend,function in (('native',unified_attention),(candidate_name,candidate)):
            result = torch.empty_like(query)
            def call(function=function,result=result):
                function(q=query,k=key,v=value,out=result,cu_seqlens_q=cumulative,max_seqlen_q=count,
                    seqused_k=lengths,max_seqlen_k=length,softmax_scale=meta['scale'],causal=True,
                    window_size=(-1,-1),block_table=table,softcap=meta['logits_soft_cap'],
                    q_descale=None,k_descale=None,v_descale=None,**scratch)
                return result
            eager[backend] = call
        modes = dict(eager=eager,cuda_graph={name:graph_call(call) for name,call in eager.items()})
        errors,equal,differences = {},{},{}
        label = f'L{length}_q{count}'
        for mode,calls in modes.items():
            values = {name:call().reshape(count,-1).cpu() for name,call in calls.items()}
            errors[mode] = {name:metrics(exact,value) for name,value in values.items()}
            equal[mode] = torch.equal(values['native'],values[candidate_name])
            differences[mode] = error_metrics(values['native'].double(),values[candidate_name])
            saved.update({label+'.'+mode+'.'+name:value for name,value in values.items()})
        passed = all(e['passed'] for rows_ in errors.values() for e in rows_.values())
        passed &= all(equal.values()) if exact_bytes else all(d['normalized_RMS_error'] <= .015625 for d in differences.values())
        measured = {mode:timings(calls,flush) for mode,calls in modes.items()} if passed and count == 5 else {}
        medians = {mode:{backend:{state:statistics.median(x['GPU_ms'] for x in samples)
            for state,samples in states.items()} for backend,states in backends.items()}
            for mode,backends in measured.items()}
        row = dict(label=label,passed=passed,native_candidate_bytes_equal=equal,errors=errors,
            candidate_to_native=differences,timings=measured,median_GPU_ms=medians)
        reports.append(row)
        with (output/'cases.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
        save_file(saved,output/'sampled_outputs.safetensors')
        if not passed: raise RuntimeError('Prospective FP64 or exact native-byte gate failed')
        del modes,eager,query,key,value
    report = dict(passed=len(reports)==5 and all(r['passed'] for r in reports),GPU_UUID=visible,
        GPU_name=prop.name,capability=[prop.major,prop.minor],cases=reports,
        candidate=candidate_name,exact_output_bytes_required=exact_bytes,
        input_geometry=dict(contexts=1,heads=32,KV_heads=4,head_size=512,page=32),
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        original_capture_manifest_sha256=sha(capture/'manifest.json'),
        original_capture_tensor_sha256=sha(capture/'projection_inputs.safetensors'),
        sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors'),
        scope='Operation shortlist only. Four repeated KV groups of retained E2B post-norm/RoPE BF16 inputs, '
        'not actual31B activations. Singleton32Q/4KV/global512/page32 geometry follows31B. Native q1/q4 guards '
        'and q5 at257/8193/31485 positions, NaN unused page slots, declared native/candidate BF16 gate and '
        'paired same-represented-input CPU FP64 before timing. Existing2u RMS/16u excess-output budget. '
        'Ten alternating warm/256MiB-evicted eager/graph samples. No31B arithmetic qualification, '
        'model quality, serving gain, useful MFU or hardware-bandwidth claim.')
    (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true'); parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path); parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.worker: worker(args.capture,args.reference,args.output)
    else: run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
