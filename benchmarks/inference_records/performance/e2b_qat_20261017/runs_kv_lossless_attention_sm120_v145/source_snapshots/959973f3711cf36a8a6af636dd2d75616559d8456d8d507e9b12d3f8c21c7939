"""Bounded short-query split-KV numerical and operation-performance check."""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_short3d import build


def query_rows(lengths, counts):
    if len(lengths) != len(counts) or any(not 1 <= q <= min(5, n) for n, q in zip(lengths, counts)):
        raise ValueError('Require one to five actual query rows per valid context')
    return [row for n, q in zip(lengths, counts) for row in range(n-q, n)]


def calls(q, k, v, table, lengths, counts, metadata, native, candidate):
    import torch
    cu = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32, device=q.device)
    sizes = torch.tensor(lengths, dtype=torch.int32, device=q.device)
    scratch = dict(seq_threshold_3D=128, num_par_softmax_segments=16,
        softmax_segm_output=torch.empty((len(q),8,16,512),dtype=torch.float32,device=q.device),
        softmax_segm_max=torch.empty((len(q),8,16),dtype=torch.float32,device=q.device),
        softmax_segm_expsum=torch.empty((len(q),8,16),dtype=torch.float32,device=q.device))
    result = {}
    for name, function in (('native', native), ('short3d', candidate)):
        output = torch.empty_like(q)
        def call(function=function, output=output):
            function(q=q,k=k,v=v,out=output,cu_seqlens_q=cu,max_seqlen_q=max(counts),
                seqused_k=sizes,max_seqlen_k=max(lengths),softmax_scale=metadata['scale'],causal=True,
                window_size=(-1,-1),block_table=table,softcap=metadata['logits_soft_cap'],
                q_descale=None,k_descale=None,v_descale=None,**scratch)
            return output
        result[name] = call
    return result


def worker(capture, reference, output):
    import torch
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_attention_numeric import reference as fp64_reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_decode_probe import graph_call, timings
    from inference_adk_qat_numeric import error_metrics
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:
        raise ValueError('Require one admitted GPU UUID')
    prop = torch.cuda.get_device_properties(0); validate_device_identity(prop,visible)
    manifest = json.loads((capture/'manifest.json').read_text())
    control = json.loads((reference/'audit.json').read_text())
    if (not control['passed'] or sha(capture/'manifest.json') != control['original_capture_manifest_sha256']
            or sha(capture/'projection_inputs.safetensors') != control['original_capture_tensor_sha256']):
        raise ValueError('Original represented-input capture/control changed')
    inputs = load_file(capture/'projection_inputs.safetensors')
    globals_ = [(name, meta) for name, meta in manifest['attention'].items() if meta['sliding_window'][0] == -1]
    if len(globals_) != 1:
        raise ValueError('Require one original global attention capture')
    name, metadata = globals_[0]
    q0, k0, v0 = [inputs[name+'.'+part] for part in ('q','k','v')]
    n = len(k0)
    if n != 31485 or metadata['head_size'] != 512 or metadata['num_heads'] != 8 or metadata['num_kv_heads'] != 1:
        raise ValueError('Require the pinned complete original 31485-token 8Q/1KV capture')
    tail = torch.arange(n-64,n)
    exact = fp64_reference(q0,k0,v0,tail,metadata)
    output.mkdir(exist_ok=False)
    save_file({'rows':tail,'FP64':exact},output/'tail_FP64.safetensors')
    candidate = build(unified_attention,grouped=True)
    page_count = (n+15)//16
    def pages(value):
        value = torch.cat([value, value.new_zeros((page_count*16-n,512))])
        return value.reshape(page_count,16,1,512).repeat(128,1,1,1).cuda()
    k,v = pages(k0),pages(v0)
    table = torch.arange(128*page_count,dtype=torch.int32,device='cuda').reshape(128,page_count)
    flush = torch.empty(256*1024**2,dtype=torch.uint8,device='cuda')
    reports = []
    saved = {}
    def check(label, lengths, counts, query, key, value, blocks, expected, *, performance):
        eager = calls(query,key,value,blocks,lengths,counts,metadata,unified_attention,candidate)
        modes = dict(eager=eager,cuda_graph={backend:graph_call(call) for backend,call in eager.items()})
        errors, measured = {}, {}
        for mode, backends in modes.items():
            samples = {backend:call().reshape(len(query),-1).cpu() for backend,call in backends.items()}
            errors[mode] = {backend:metrics(expected,sample) for backend,sample in samples.items()}
            errors[mode]['candidate_to_native'] = error_metrics(samples['native'].double(),samples['short3d'])
            saved.update({label+'.'+mode+'.'+backend:sample for backend,sample in samples.items()})
            if performance:
                measured[mode] = timings(backends,flush)
        passed = all(errors[mode][backend]['passed'] for mode in modes for backend in eager)
        passed &= all(errors[mode]['candidate_to_native']['normalized_RMS_error'] <= .015625 for mode in modes)
        row = dict(label=label,passed=bool(passed),contexts=len(lengths),queries=len(query),
            min_context=min(lengths),max_context=max(lengths),query_counts=sorted(set(counts)),errors=errors,timings=measured,
            medians={mode:{backend:{state:statistics.median(x['GPU_ms'] for x in values)
                for state,values in states.items()} for backend,states in backends.items()} for mode,backends in measured.items()})
        reports.append(row)
        with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        if not passed:
            save_file(saved,output/'sampled_outputs.safetensors')
            raise RuntimeError('Unchanged prospective FP64/BF16 computation budget failed: '+label)
        del modes,eager
        gc.collect()
    for count in (1,2,3,5):
        lengths = [n-64+count+(i%(65-count)) for i in range(128)]
        counts = [count]*128
        rows = torch.tensor(query_rows(lengths,counts))
        query = q0[rows].reshape(-1,8,512).cuda()
        check('near32k_q'+str(count),lengths,counts,query,k,v,table,exact[rows-(n-64)],performance=True)
    # Ragged groups cross short KV segment/tile boundaries and odd q offsets.
    lengths = [17,18,31,32,33,255,256,257]
    counts = [2,5,3,2,5,3,2,5]
    rows = torch.tensor(query_rows(lengths,counts))
    expected = fp64_reference(q0,k0,v0,rows,metadata)
    check('ragged_boundaries',lengths,counts,q0[rows].reshape(-1,8,512).cuda(),k,v,table[:len(lengths)],expected,performance=False)
    # Exactly represented finite inputs; every valid score=-512, output=1.
    query = torch.full((5,8,512),-1.,dtype=torch.bfloat16,device='cuda')
    key = torch.ones((2,16,1,512),dtype=torch.bfloat16,device='cuda')
    blocks = torch.tensor([[0,1]],dtype=torch.int32,device='cuda')
    check('negative_logits_empty_segment',[18],[5],query,key,key,blocks,
          torch.ones((5,4096),dtype=torch.float64),performance=False)
    save_file(saved,output/'sampled_outputs.safetensors')
    result = dict(passed=all(row['passed'] for row in reports),cases=reports,operation='short_query_split_KV',
        GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],
        capture_manifest_sha256=sha(capture/'manifest.json'),tail_FP64_sha256=sha(output/'tail_FP64.safetensors'),
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        scope='Global forward operation only. Retained controlled-retrieval QAT post-norm/RoPE inputs; '
        '128 physically separate BF16 KV contexts, all near32K, real consecutive query positions. '
        'Native Triton2D for q2/3/5 versus native split-KV kernels with host guard relaxed to5, zero-mass maxima masked, '
        'BLOCK_M64 (eight queries/block) and eight warps for global q2..5. '
        'q1 native3D control. CPU FP64 of same represented inputs, unchanged V31 BF16 computation budget. '
        'Ragged causal boundaries and finite all-negative score control. Eager/CUDAgraph, 10 alternating warm/evicted timings. '
        'No whole-model, ADK, quality or MFU qualification; this capture is controlled retrieval, not an ADK actor.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path);parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
