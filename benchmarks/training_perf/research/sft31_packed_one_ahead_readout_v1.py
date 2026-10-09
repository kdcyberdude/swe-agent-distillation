"""Independent CPU-only readout of the bounded one-ahead packed ABBA screen."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import time


def require(condition,message):
    if not condition:raise ValueError(message)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(path.read_text())


def geometry(case,rank,plan):
    if not case:return plan['protocol']['per_rank_tokens']['warmup'][rank],103+rank
    block=(case-1)//4
    target='T1024' if block%2==0 else 'T2047'
    origin=rank if block%2==0 else (0,1,3,2,4,5)[rank]
    return plan['protocol']['per_rank_tokens'][target][rank],203+origin


def block_summary(rows):
    require([r['arm'] for r in rows]==['control','candidate','candidate','control'],'Incomplete ABBA order')
    a=statistics.median(r['common_max_rank_wall_seconds'] for r in rows if r['arm']=='control')
    b=statistics.median(r['common_max_rank_wall_seconds'] for r in rows if r['arm']=='candidate')
    require(a>0 and b>0 and math.isfinite(a+b),'Invalid timing')
    return {'control_median_seconds':a,'candidate_median_seconds':b,'candidate_time_ratio':b/a,
        'candidate_time_change_pct':100*(b/a-1),'candidate_speed_change_pct':100*(a/b-1),
        'control_shots_seconds':[r['common_max_rank_wall_seconds'] for r in rows if r['arm']=='control'],
        'candidate_shots_seconds':[r['common_max_rank_wall_seconds'] for r in rows if r['arm']=='candidate'],
        'early_stop_not_faster':b>=a}


def header(path):
    with path.open('rb') as stream:
        size=int.from_bytes(stream.read(8),'little')
        require(0<size<=8*1024**2,'Unsafe safetensors header')
        data=json.loads(stream.read(size))
    data.pop('__metadata__',None)
    for name,row in data.items():
        require(row['dtype'] in ('BF16','F32'),'Unexpected diagnostic tensor dtype')
        start,end=row['data_offsets'];item=2 if row['dtype']=='BF16' else 4
        require(end-start==math.prod(row['shape'])*item and 0<=start<=end<=path.stat().st_size-size-8,
                'Invalid retained array extent: '+name)
    return size+8,data


def tensor_blocks(path,offset,row,np):
    dtype='<u2' if row['dtype']=='BF16' else '<f4'
    value=np.memmap(path,mode='r',dtype=dtype,offset=offset+row['data_offsets'][0],shape=(math.prod(row['shape']),))
    try:
        for first in range(0,len(value),1<<19):
            block=value[first:first+(1<<19)]
            yield block
    finally:value._mmap.close()


def finite_array_file(path,np):
    offset,rows=header(path);report={}
    for name,row in rows.items():
        nonfinite,nonzero=0,0
        for block in tensor_blocks(path,offset,row,np):
            if row['dtype']=='BF16':
                nonfinite+=int(((block & 0x7f80)==0x7f80).sum())
                nonzero+=int(((block & 0x7fff)!=0).sum())
            else:
                nonfinite+=int((~np.isfinite(block)).sum());nonzero+=int(np.count_nonzero(block))
        require(nonfinite==0 and nonzero>0,'Nonfinite/allzero retained result: '+name)
        require(name in ('output','input_vjp') or 'lora_' in name,'Unexpected named gradient boundary')
        report[name]={'shape':row['shape'],'dtype':row['dtype'],'nonfinite':nonfinite,'nonzero':nonzero}
    require({'output','input_vjp'}<=rows.keys(),'Missing retained forward/input VJP')
    return report


def pair_arrays(a,b,np,tolerances):
    oa,ha=header(a);ob,hb=header(b)
    require(ha.keys()==hb.keys(),'Missing/extra paired diagnostic tensor')
    metrics={}
    for name,row in ha.items():
        require(row['shape']==hb[name]['shape'] and row['dtype']==hb[name]['dtype'],'Paired tensor contract changed')
        blocksA=tensor_blocks(a,oa,row,np);blocksB=tensor_blocks(b,ob,hb[name],np)
        count=different=0;sumA2=sumB2=sumD2=dot=0.;maxabs=0.
        try:
            for xraw,yraw in zip(blocksA,blocksB,strict=True):
                different+=int(np.count_nonzero(xraw!=yraw));count+=len(xraw)
                if row['dtype']=='BF16':
                    x=(xraw.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
                    y=(yraw.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
                else:x=xraw.astype(np.float64);y=yraw.astype(np.float64)
                d=y-x
                sumA2+=float(np.dot(x,x));sumB2+=float(np.dot(y,y));sumD2+=float(np.dot(d,d));dot+=float(np.dot(x,y))
                maxabs=max(maxabs,float(np.max(np.abs(d))))
        finally:blocksA.close();blocksB.close()
        rms=math.sqrt(sumA2/count);relative=math.sqrt(sumD2/max(sumA2,1e-300))
        cosine=dot/math.sqrt(max(sumA2*sumB2,1e-300))
        kind='output' if name=='output' else 'gradient'
        maximum=maxabs/max(rms,1e-300)
        old_limit=tolerances['output_relative_l2' if kind=='output' else 'gradient_relative_l2']
        metrics[name]={'shape':row['shape'],'dtype':row['dtype'],'elements':count,'different_elements':different,
            'byte_exact':different==0,'reference_rms':rms,'absolute_max_error':maxabs,'relative_l2':relative,
            'cosine':cosine,'max_error_over_reference_rms':maximum,
            'retained_old_numerical_diagnostic_pass':relative<=old_limit and cosine>=tolerances['cosine_min']
                and maximum<=tolerances['max_error_over_reference_rms_max']}
    return metrics


def main(args):
    started=time.monotonic()
    job=args.job.resolve();receipt=read(job/'receipt.json');launch=read(job/'launch.json')
    evidence={str(job/p):digest(job/p) for p in ('receipt.json','launch.json')}
    for source,h in launch['source_sha256'].items():
        archive=job/'sources'/h
        require(archive.is_file() and digest(archive)==h,'Missing/changed archived source: '+source)
        evidence[str(archive)]=h
    if receipt['exit_code'] or receipt['timed_out']:
        report={'schema':'sft31_packed_one_ahead_screen_v1_independent_readout','status':'ACTUAL_REJECTED_CAPTURE',
            'receipt':receipt,'job':str(job),'timing':None,'numerical':None,'evidence_sha256':evidence,
            'decision':'Preserve failure; inspect first source/runtime cause before any successor. No performance claim.'}
        for log in job.glob('worker/screen/log.txt'):
            evidence[str(log)]=digest(log);report['retained_log_tail']=log.read_text(errors='replace')[-12000:]
    else:
        plan=read(job/'worker/plan.json');raw=read(job/'worker/comparison.json')
        evidence.update({str(job/p):digest(job/p) for p in ('worker/plan.json','worker/comparison.json')})
        require(receipt['gpus']==list(range(6)) and launch['uuids']==plan['UUIDs'],'Wrong GPU allocation')
        require(len(launch['cores'])==16,'Wrong CPU resource allocation')
        require(raw['peak_summed_native_rss_bytes']<=32*1024**3 and
                all(value<=6400 for value in raw['peak_board_increment_mib'].values()),'Actual resource gate failed')
        screens=[];results=[];array_reports=[]
        import numpy as np
        for rank in range(6):
            p=job/'worker/screen'/f'rank{rank}.screen.json';q=job/'worker/screen'/f'rank{rank}.result.json'
            x,y=read(p),read(q);screens.append(x);results.append(y)
            evidence[str(p)]=digest(p);evidence[str(q)]=digest(q)
            require(x['profiled'] is False and x['full_weight_D2H_hashes']==13,'Observer/profiler scope changed')
            require(x['common_environment']['NCCL_LAUNCH_ORDER_IMPLICIT']=='1' and
                    x['common_environment']['NCCL_LAUNCH_RACE_FATAL']=='1' and
                    x['common_environment']['TORCH_NCCL_BLOCKING_WAIT'] in (None,'0'),'Unsafe shared environment')
            transport=x['transport'];prefetch=transport['prefetch'];rows=x['ROI_records'];cases=y['cases']
            require(transport['released'] and transport['live_resident_python_aliases_after_close']==0
                    and prefetch['pending_packets_after_close']==0 and prefetch['decoded_dense_layers_ahead']==0,'Layer/packet aliases retained')
            require(prefetch['maximum_pending_compressed_bytes']==269426304<=300386016,'Pending packet bound changed')
            require(transport['resident_local_bytes']==94968720,'Resident packed bytes changed')
            require(len(rows)==len(cases) and rows[-1]['case'] in (4,8,12,16),'Incomplete ABBA block')
            require([r['case'] for r in rows]==list(range(len(rows))),'Missing case')
            require([r['full_weight_D2H_hashes'] for r in rows]==[13]+[0]*(len(rows)-1),'Timed full-weight D2H observer')
            require(len(transport['gathers'])==2*len(rows) and
                    [g['layer'] for g in transport['gathers']]==[5,4]*len(rows),'Original two layer entries changed')
            require([len(g['represented_weight_sha256']) for g in transport['gathers']]==[6,7]+[0]*(2*len(rows)-2),'Represented-W observer ledger changed')
            hashes={key:value for g in transport['gathers'][:2] for key,value in g['represented_weight_sha256'].items()}
            require(hashes==plan['represented_weight_sha256'],'Actual warmup represented W mismatch')
            for case,(r,c) in enumerate(zip(rows,cases,strict=True)):
                tokens,seed=geometry(case,rank,plan)
                require(c['case']==r['case']==case and c['tokens']==r['tokens']==tokens and c['input_requires_grad'],'Actual common fixture differs')
                require(c['token_chunks']==math.ceil(tokens/1024) and c['allocator_peak_bytes']<=6*1024**3,'Chunk/allocator contract changed')
                require(r['arm']==('warmup' if not case else ('control','candidate','candidate','control')[(case-1)%4]),'Actual ABBA arm differs')
                require(r['local_wall_seconds']>0 and r['common_max_rank_wall_seconds']>=r['local_wall_seconds'],'Invalid local/common timing')
                events=c['events'];acquires=[e for e in events if e['event']=='owner_acquire']
                require([e['layer'] for e in acquires]==[5,4],'Owner entries reordered')
                posts=[e['layer'] for e in events if e['event']=='packed_prefetch_post_fsdp_pre_backward']
                require(posts==[5,4],'Original FSDP callback boundaries not retained')
                asynchronous=case==0 or r['arm']=='candidate'
                issued=[e for e in events if e['event']=='packed_prefetch_issue'];consumed=[e for e in events if e['event']=='packed_prefetch_consume']
                require(len(issued)==len(consumed)==int(asynchronous),'Missing/duplicate prefetch issue/consume')
                if asynchronous:
                    post=next(i for i,e in enumerate(events) if e['event']=='packed_prefetch_post_fsdp_pre_backward' and e['layer']==5)
                    issue=next(i for i,e in enumerate(events) if e['event']=='packed_prefetch_issue')
                    acquire4=next(i for i,e in enumerate(events) if e['event']=='owner_acquire' and e['layer']==4)
                    consume=next(i for i,e in enumerate(events) if e['event']=='packed_prefetch_consume')
                    require(post<issue<acquire4<consume and issued[0]['bytes']==consumed[0]['bytes']==269426304,'Readiness lifetime/order changed')
                path=job/'worker/screen'/f'rank{rank}.case{case}.safetensors'
                finite=finite_array_file(path,np);evidence[str(path)]=digest(path)
                array_reports.append({'rank':rank,'case':case,'tokens':tokens,'source_contract_generator_seed':seed,
                    'retained_named_array_count':len(finite),'all_finite_nonzero':True})
                require(time.monotonic()-started<110 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<2*1024**3,'CPU readout budget exceeded')
            expected=[(layer,case==0 or rows[case]['arm']=='candidate' if layer==4 else False)
                      for case in range(len(rows)) for layer in (5,4)]
            require([(e['layer'],e['asynchronous']) for e in prefetch['issue_ledger']]==expected,'Packed issue count/async order differs')
            cache=y['native_cache']
            require(cache['CPU_prepared_bytes']==cache['CPU_peak_prepared_bytes']==0 and
                    cache['CPU_input_peak_layout_bytes']<=306561024,'Default GPU-only/cache semantics changed')
        n=len(screens[0]['ROI_records'])
        require(all(len(s['ROI_records'])==n for s in screens),'All-rank schedule differs')
        signatures=[[{k:v for k,v in e.items() if k!='thread'} for e in s['collective_issue_ledger']] for s in screens]
        require(all(x==signatures[0] for x in signatures),'Actual all-rank collective issue order differs')
        for case in range(n):
            maximum=max(s['ROI_records'][case]['local_wall_seconds'] for s in screens)
            require(all(s['ROI_records'][case]['common_max_rank_wall_seconds']==maximum for s in screens),'MAX rank timing not recomputed correctly')
        blocks=[]
        for first in range(1,n,4):
            r=screens[2]['ROI_records'][first:first+4];block=block_summary(r);block.update(block=(first-1)//4,tokens_on_GPU2=r[0]['tokens'])
            declared=r[-1]['block_decision']
            for key in ('control_median_seconds','candidate_median_seconds','candidate_time_ratio','early_stop_not_faster'):
                require(block[key]==declared[key],'Retained paired timing/stop formula differs')
            blocks.append(block)
        require(not any(b['early_stop_not_faster'] for b in blocks[:-1]),'Continued after non-faster block')
        stop=blocks[-1]['early_stop_not_faster']
        require(all(s['early_stopped_not_faster']==stop for s in screens) and raw['early_stopped_not_faster']==stop,'All-rank stop differs')
        pairs=[]
        for a,b in ((1,2),(5,6)):
            if b>=n:continue
            for rank in range(6):
                require(results[rank]['cases'][a]['initial_adapter_sha256']==results[rank]['cases'][b]['initial_adapter_sha256'],'Common initial adapters differ')
                metrics=pair_arrays(job/'worker/screen'/f'rank{rank}.case{a}.safetensors',job/'worker/screen'/f'rank{rank}.case{b}.safetensors',np,
                    raw['tolerances_predeclared_diagnostic_only'])
                pairs.append({'rank':rank,'control_case':a,'candidate_case':b,'metrics':metrics,
                    'forward_byte_exact':metrics['output']['byte_exact'],'input_VJP_byte_exact':metrics['input_vjp']['byte_exact'],
                    'named_gradient_changed_count':sum(not m['byte_exact'] for name,m in metrics.items() if name not in ('output','input_vjp'))})
        operations=Counter((r['operation'],r['group']) for r in signatures[0])
        decision='Park: a completed ABBA block was not faster; no full60/quality reload.' if stop else 'Provisional operation-level gain only; inspect consistency/magnitude before any full60 admission.'
        report={'schema':'sft31_packed_one_ahead_screen_v1_independent_readout','status':'ACTUAL_BOUNDED_SCREEN_READ','job':str(job),'receipt':receipt,
            'blocks':blocks,'early_stopped_not_faster':stop,'decision':decision,'paired_numerical_diagnostics':pairs,
            'finite_retained_arrays':array_reports,'warmup_represented_W_checks_all_ranks':78,'ROI_full_weight_D2H_hashes':0,
            'all_rank_collective_issue_order_verified':True,'perrank_collective_counts':[{ 'operation':k[0],'group':k[1],'count':v} for k,v in operations.items()],
            'max_pending_compressed_bytes':269426304,'decoded_layers_ahead':0,'all_resident_aliases_released':True,
            'peak_summed_native_rss_bytes':raw['peak_summed_native_rss_bytes'],'peak_added_NVML_mib':raw['peak_board_increment_mib'],
            'scope':'One six-rank, two actual layer4/5 packed-owner policy; unprofiled ABBA synthetic-VJP operation timings only. No SFT optimizer/objective or full60 speed point.',
            'limitations':['NCCL implicit launch ordering=1 is shared by both arms and differs from the old profiled diagnostic; do not compare these timings to that prior cohort.',
                'Equal launch metadata verifies observed host order, not a complete GPU event DAG or proof of future full60 scheduling.',
                'Raw inputs/upstream are constructed by the source-pinned identical generator contract, not saved input arrays; exact operator/named-array diagnostics are separately retained.',
                'Floating differences and old numerical limits are diagnostics, not training-quality rejection/promotion. No new FP64 or heldout measurement.',
                'The earlier~0.66s/~1.6% full60 ceiling is a conditional local overlap budget, not measured training gain.'],
            'training_quality':'unmeasured','whole_training_dram_gb_s':None,'PCIe_wire_GB_s':None,'evidence_sha256':evidence}
    report.update(reader_source_sha256=digest(Path(__file__)),CPU_affinity=sorted(os.sched_getaffinity(0)),
        CPU_elapsed_seconds=time.monotonic()-started,CPU_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    with args.output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'output':str(args.output.resolve()),'decision':report['decision']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
