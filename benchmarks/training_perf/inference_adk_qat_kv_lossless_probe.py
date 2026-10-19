"""Bounded lossless KV load/decode check before attention integration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run,sha,validate_device_identity


def extract_codes(payload):
    """CPU index witness for the GPU's overlapping16-bit word loads."""
    import numpy as np
    j=np.arange(64);word=j*12//16;shift=j*12%16
    low=payload[:,word].astype(np.uint32)
    high=payload[:,np.minimum(word+1,47)].astype(np.uint32)
    return ((low>>shift)|np.where(shift>4,high<<(16-shift),0))&4095


def cpu_controls():
    import numpy as np
    from inference_adk_qat_kv_lossless import encode,decode,controls
    controls()
    # Shuffle all patterns so wide-exponent and nonfinite fallback blocks are
    # interspersed with packable actual BF16 normals and signed zeros.
    patterns=np.arange(65536,dtype=np.uint16)
    shuffled=np.random.default_rng(20261018).permutation(patterns)
    normals=np.tile(np.array([0,32768,0x3f80,0xbf80,0x4001,0x3c7f],np.uint16),1024)
    for bits in (patterns,shuffled,normals):
        payload,metadata=encode(bits)
        codes=extract_codes(payload)
        offset=codes>>8
        exp=np.where(offset==15,0,metadata[:,None].astype(np.uint32)+offset)
        restored=((codes&127)|((codes&128)<<8)|(exp<<7)).astype(np.uint16)
        restored=np.where(metadata[:,None]!=0,restored,payload)
        if not np.array_equal(restored,decode(payload,metadata)):
            raise ValueError('GPU indexing differs from independent CPU codec')
    return dict(passed=True,all_BF16_patterns=65536,shuffled_fallback=True,signed_zero=True)


def worker(capture,reference,output):
    import numpy as np
    import torch
    from safetensors import safe_open
    from inference_adk_qat_kv_lossless import encode
    from inference_adk_qat_kv_lossless_kernels import checksum,decompress
    from inference_adk_qat_decode_probe import graph_call,timings
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:raise ValueError('Require one admitted GPU UUID')
    prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)
    control=json.loads((reference/'completion.json').read_text())
    manifest=json.loads((capture/'manifest.json').read_text())
    if (not control['feasibility_passed'] or not control['CPU_bit_controls_passed'] or
            control['original_capture_tensor_sha256']!=manifest['tensor_file_sha256'] or
            sha(capture/'projection_inputs.safetensors')!=manifest['tensor_file_sha256']):
        raise ValueError('Require passed exact CPU packing and original capture bytes')
    output.mkdir(exist_ok=False);cpu=cpu_controls();block=4096
    def check(bits):
        payload,metadata=encode(bits)
        original=torch.from_numpy(bits.reshape(-1).copy()).cuda()
        data=torch.from_numpy(payload.reshape(-1)).cuda();meta=torch.from_numpy(metadata).cuda()
        restored=torch.empty_like(original)
        decompress[((original.numel()+block-1)//block,)](data,meta,restored,original.numel(),block)
        if not torch.equal(original,restored):raise ValueError('GPU failed exact BF16 bit control')
    check(np.arange(65536,dtype=np.uint16))
    check(np.random.default_rng(20261018).permutation(np.arange(65536,dtype=np.uint16)))
    check(np.tile(np.array([0,32768,0x3f80,0xbf80,0x4001,0x3c7f],np.uint16),1024))
    flush=torch.empty(256*1024**2,dtype=torch.uint8,device='cuda');reports=[]
    name=next(name for name,meta in manifest['attention'].items() if meta['sliding_window'][0]==-1)
    with torch.inference_mode(),safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as file:
        for part in ('k','v'):
            bits=file.get_tensor(name+'.'+part).view(torch.uint16).numpy()
            row=next(r for r in control['cases'] if r['part']==part)
            if hashlib.sha256(bits.tobytes()).hexdigest()!=row['original_bits_sha256']:
                raise ValueError('Original represented BF16 input differs')
            with np.load(reference/(part+'_encoded.npz')) as encoded:
                payload=encoded['payload'];metadata=encoded['metadata']
            original=torch.from_numpy(bits.reshape(-1).copy()).cuda()
            data=torch.from_numpy(payload.reshape(-1)).cuda();meta=torch.from_numpy(metadata).cuda()
            restored=torch.empty_like(original)
            decompress[((original.numel()+block-1)//block,)](data,meta,restored,original.numel(),block)
            if not torch.equal(original,restored):raise ValueError('GPU failed full original KV bit equality')
            del restored
            # Disjoint physical copies exceed L2. This is a bandwidth proxy,
            # not128 newly observed contexts or credited model work.
            original=original.repeat(128);data=data.repeat(128);meta=meta.repeat(128)
            count=original.numel();grid=((count+block-1)//block,)
            outputs={backend:torch.empty(grid[0],dtype=torch.float32,device='cuda') for backend in ('native','packed')}
            eager={}
            for backend in outputs:
                def call(backend=backend):
                    checksum[grid](data if backend=='packed' else original,meta,outputs[backend],
                        count,backend=='packed',block)
                    return outputs[backend]
                eager[backend]=call
            modes=dict(eager=eager,cuda_graph={key:graph_call(call) for key,call in eager.items()})
            measured={};ratios={}
            for mode,calls in modes.items():
                a=calls['native']();b=calls['packed']()
                if not torch.equal(a,b):raise ValueError('Same-order fused FP32 checksum differs')
                measured[mode]=timings(calls,flush)
                ratios[mode]={state:statistics.median(r['GPU_ms'] for r in measured[mode]['native'][state])/
                    statistics.median(r['GPU_ms'] for r in measured[mode]['packed'][state])
                    for state in ('warm','evicted_256MiB')}
            report=dict(part=part,exact_original_bits=True,exact_checksum=True,values=count,
                physical_copies=128,original_loaded_bytes=count*2,
                packed_prospective_loaded_bytes=row['prospective_loaded_bytes']*128,
                allocated_packed_bytes=data.numel()*2+meta.numel(),timings=measured,
                median_native_over_packed_GPU_ratio=ratios)
            reports.append(report)
            with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(report)+'\n')
            del modes,eager,outputs,original,data,meta,a,b,call,calls
            torch.cuda.empty_cache()
    promising=all(ratio>=1.05 for r in reports for mode in r['median_native_over_packed_GPU_ratio'].values() for ratio in mode.values())
    result=dict(passed=len(reports)==2,CPU_controls=cpu,GPU_controls_all65536_patterns=True,
        GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],cases=reports,
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,load_proxy_promising=promising,
        scope='Exact BF16 decoder and fused load/FP32-checksum proxy only. '
        'Original global14 KV and128 physically disjoint copies to exceedL2; no useful model work credited. '
        'Original128-byte block stride retained plus metadata: no allocated VRAM saving. '
        '10 alternating warm/evicted timings in eager/graph; no attention integration, quality or MFU qualification.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--cpu-controls',action='store_true');parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path);parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.cpu_controls:print(json.dumps(cpu_controls()))
    elif args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
