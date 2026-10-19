"""Actual-input local ring-forward exactness, FP64 and paired cost screen.

Only local forward changes. Use current production range construction and KV
ring copies/gathers in both timed arms; no backward, model or SFT work occurs.
Six natural prefix lengths reuse retained represented QKV as geometry proxies.
"""
import argparse
import gc
import hashlib
import inspect
import os
from pathlib import Path
import resource
import signal
import statistics
import time

try:
    from . import large_sft_local_range_online_forward as candidate
    from . import large_sft_centered_dual_forward as reference
    from . import large_sft_local_KV_ring as ring
    from . import large_sft_run as base
    from .large_sft_attention_numerical_v2 import operation_errors
except ImportError:
    import large_sft_local_range_online_forward as candidate
    import large_sft_centered_dual_forward as reference
    import large_sft_local_KV_ring as ring
    import large_sft_run as base
    from large_sft_attention_numerical_v2 import operation_errors

LENGTHS=[32212,32140,32101,32142,32078,32157]


def native_forward(torch):
    core=ring.parent.current.create(torch,enabled=True)
    compute=inspect.getclosurevars(core.forward).nonlocals['compute']
    scope=dict(compute.__globals__)
    source=ring.forward_source()
    exec(compile(source,__file__+':current_production_ring_forward','exec'),scope)
    return scope['_compute'],hashlib.sha256(source.encode()).hexdigest()


def validate_plan(plan):
    assert plan['devices']==[3,0] and plan['lengths']==LENGTHS
    assert plan['worker_seconds']==180 and plan['GPU_cap_bytes']==8*2**30 and plan['host_bound_GiB']==8
    assert plan['timing_rotations']==7 and plan['updates']==0
    assert plan['early_two_primary_speedup']==.95
    if 'fresh_capture' in plan:
        assert 'retained_qualified_operation' not in plan
        try:from .large_sft_capture_oracle_probe import PREDECLARED_POLICY
        except ImportError:from large_sft_capture_oracle_probe import PREDECLARED_POLICY
        record=plan['fresh_capture'];assert base.sha(record['path'])==record['sha256']
        captured=base.read(record['path'])
        assert captured['schema']=='large_sft_local_range_fresh_capture_v1' and captured['complete'] and captured['methods_restored']
        assert captured['layer']==0 and captured['window']==1024 and captured['scale']==1. and captured['dropout']==0.
        assert captured['updates']==0 and not captured['model_exported'] and captured['source_sha256']==plan['source_sha256']
        assert plan['policy']==PREDECLARED_POLICY and plan['capture']==captured['tensors'] and set(plan['capture'])=={'Q','K','V'}
    else:
        old=base.read(plan['retained_qualified_operation']['path'])
        assert base.sha(plan['retained_qualified_operation']['path'])==plan['retained_qualified_operation']['sha256']
        assert old['layer']==0 and old['candidate_selected_screen_pass'] and old['semantics']['candidate']['passed']
        assert not old['candidate_outlier_review_required'] and plan['policy']==old['predeclared_policy']
        assert old['capture_manifest']['window']==1024 and old['capture_manifest']['scale']==1. and old['capture_manifest']['dropout']==0.
        assert plan['capture']==old['capture_manifest']['tensors'] and set(plan['capture'])=={'Q','K','V','gO'}
        assert old['candidate_source_identities']['files'][reference.__file__]==base.sha(reference.__file__)
        assert old['candidate_source_identities']['files'][reference.parent.__file__]==base.sha(reference.parent.__file__)
    source=candidate.source()
    for before,after in reversed(candidate.RANGES):source=source.replace(after,before,1)
    assert source==reference.source(),'Exact same centered full-document arithmetic'
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def traverse(torch,frame,q,k,v,total,*,output=None,expected=None,events=None):
    frame.forward_cursor=ring.parent.Cursor(total);frame.tags=ring.Tags(total)
    packets=0
    for start in range(0,total,1024):
        end=min(start+1024,total)
        if events is not None:events[packets].record()
        value=frame.forward(q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],start)
        if output is not None:output[:,start:end].copy_(value)
        if expected is not None:assert torch.equal(value.view(torch.int16),expected[:,start:end].view(torch.int16)),('Centered full/range word mismatch',start)
        del value;packets+=1
    frame.forward_cursor.finish()
    assert frame.versions==(frame.k._version,frame.v._version) and packets==32
    if events is not None:events[-1].record()
    return packets


def selected_Y(torch,q,k,v,total):
    positions=sorted({p for p in (0,1,255,256,511,512,1023,1024,total//2,total-2,total-1) if 0<=p<total})
    pieces=[]
    for head in range(32):
        rows=[]
        for position in positions:
            first=max(0,position-1023);last=position+1
            logits=q[0,head,position].double()@k[0,head//2,first:last].double().T
            rows.append(logits.softmax(-1)@v[0,head//2,first:last].double())
        pieces.append(torch.stack(rows))
    return positions,torch.cat(pieces)


def variants(torch):
    cache=candidate.kernel().device_caches[torch.cuda.current_device()][0]
    return len(cache),sum(k.module is not None and k.function is not None for k in cache.values())


def run(plan,output):
    validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8';os.environ['MAX_JOBS']='2'
    import torch
    from safetensors.torch import load_file
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s local range forward proof')));signal.alarm(180)
    report=dict(schema='large_sft_local_range_online_operation_v1',devices=[],complete=False,passed=False,scope=__doc__,
        source_sha256=plan['source_sha256'],policy=plan['policy'],actual_SFT_FLOPs_credited=0,backward_changed=False,
        model_admitted=False,MFU_qualified=False,training_quality_qualified=False,Torch_version=torch.__version__)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_CPU_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            peak_GPU_reserved_bytes={str(card):torch.cuda.max_memory_reserved(card) for card in plan['devices']})
        assert report['peak_CPU_RSS_bytes']<=8*2**30 and all(x<=8*2**30 for x in report['peak_GPU_reserved_bytes'].values())
        base.write(output/'result.json',report)
    try:
        for card in plan['devices']:
            torch.cuda.set_device(card);device=torch.device('cuda',card);props=torch.cuda.get_device_properties(card)
            assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
            torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,card)
            tensors=[]
            for name in ('Q','K','V'):
                meta=plan['capture'][name];assert base.sha(meta['path'])==meta['sha256']
                cpu=load_file(meta['path'])[name]
                assert list(cpu.shape)==meta['shape'] and cpu.dtype==torch.bfloat16
                value=torch.empty_strided(meta['shape'],meta['stride'],device=device,dtype=torch.bfloat16);value.copy_(cpu)
                assert bool(torch.isfinite(value).all());tensors.append(value);del cpu,value
            q,k,v=tensors;del tensors
            native,source_hash=native_forward(torch);full=reference.create(torch,enabled=True)
            row=dict(physical_gpu=card,runtime_uuid=str(props.uuid),native_forward_source_sha256=source_hash,cases=[],complete=False)
            report['devices'].append(row)
            for total in plan['lengths']:
                query,keys,values=(x[:,:,:total] for x in (q,k,v))
                frames={name:ring.Frame(torch,total,device,operation) for name,operation in (('native',native),('candidate',candidate.forward))}
                expected=full.forward(query,keys,values,1024)
                traverse(torch,frames['candidate'],query,keys,values,total,expected=expected)
                native_output=torch.empty_like(expected)
                traverse(torch,frames['native'],query,keys,values,total,output=native_output)
                torch.cuda.synchronize(card)
                entry=dict(total_tokens=total,packets=32,all_centered_full_vs_range_BF16_words_exact=True,geometry_prefix_of_retained_actual_QKV=True)
                row['cases'].append(entry)
                if total==32212:
                    positions,oracle=selected_Y(torch,query,keys,values,total)
                    checks={name:operation_errors(torch,torch.cat([out[0,positions,h] for h in range(32)]),oracle,'Y')
                        for name,out in (('candidate',expected),('native',native_output))}
                    entry['FP64_all32_heads']=dict(positions=positions,query_heads=list(range(32)),all_legal_keys=True,checks=checks)
                    assert all(c['passed'] and c['original_policy_passed'] and not c['significant_outlier_count'] and not c['exact_zero_row_leakage_count'] for c in checks.values()),'Original fixed FP64/finite/excess/outlier gate'
                    singleton=expected[0,0];first_values=values[0,:,0].repeat_interleave(2,dim=0)
                    assert torch.equal(singleton.view(torch.int16),first_values.view(torch.int16));entry['first_query_single_valid_key_exact']=True
                    zero_cases=[]
                    for start in (0,1024,31744):
                        end=min(start+1024,total);base_key=max(0,start-1024)
                        result=candidate.forward(torch,query[:,:,start:end],keys[:,:,base_key:end].contiguous(),
                            torch.zeros_like(values[:,:,base_key:end].contiguous()),1024,_start=start,_end=end,_total=total,_base=base_key)
                        assert not bool(result.count_nonzero());zero_cases.append(start);del result
                    entry['zero_V_exact_query_starts']=zero_cases
                    del oracle,checks,singleton,first_values
                del expected,native_output
                # All first/interior/natural-tail specializations are already
                # loaded by the exactness traversal before these paired samples.
                before=variants(torch);events=[torch.cuda.Event(enable_timing=True) for _ in range(33)]
                for event in events:event.record()
                events[-1].synchronize();timings=[]
                for rotation in range(7):
                    for name in (('native','candidate') if rotation%2==0 else ('candidate','native')):
                        begin=time.monotonic();traverse(torch,frames[name],query,keys,values,total,events=events);events[-1].synchronize()
                        wall=time.monotonic()-begin
                        timings.append(dict(rotation=rotation,provider=name,wall_seconds=wall,
                            CUDA_seconds=events[0].elapsed_time(events[-1])/1000,
                            packet_seconds=[a.elapsed_time(b)/1000 for a,b in zip(events,events[1:])]))
                after=variants(torch);assert before==after and before[0]==before[1],'No compile or lazy kernel-load work during timing'
                entry.update(timings=timings,compiled_loaded_variants_before=before,compiled_loaded_variants_after=after,
                    median_seconds={field:{name:statistics.median(t[field] for t in timings if t['provider']==name) for name in frames}
                        for field in ('wall_seconds','CUDA_seconds')},
                    median_packet_seconds={name:[statistics.median(t['packet_seconds'][i] for t in timings if t['provider']==name) for i in range(32)] for name in frames})
                for frame in frames.values():frame.forward_cursor.finish()
                entry['all_ring_forward_visits_closed']=True
                torch.cuda.synchronize(card);del frames,frame,events,event,query,keys,values;gc.collect();publish()
                if len(row['cases'])==2 and all(c['median_seconds']['wall_seconds']['native']/c['median_seconds']['wall_seconds']['candidate']<.95 for c in row['cases']):
                    report.update(early_cost_rejected=True,decision='Both primary complete ring visits regress by more than5percent; stop before further shapes/devices.')
                    publish();return
            del q,k,v,native,full;gc.collect();torch.cuda.empty_cache();row['complete']=True;publish()
        report.update(complete=True,passed=True);validate_plan(plan);publish()
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:signal.alarm(0);publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
