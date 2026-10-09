"""Bounded CPU source and full-output-byte audit; no saved F64 ref reread."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from e2b_global_triangular_qk_operation_resume_20261008_v2 import N,require,sha,read,write


def pin(link):require(sha(link['path'])==link['sha256'],'Actual evidence changed:'+link['path']);return read(link['path'])


def array(path,shape):
    with Path(path).open('rb') as stream:
        require(stream.read(8)==b'\x93NUMPY\x01\x00','Saved NPY v1 required');n=int.from_bytes(stream.read(2),'little');require(0<n<=65536,'Bounded NPY header required')
        header=ast.literal_eval(stream.read(n).decode());offset=stream.tell()
    require(header==dict(descr='<u2',fortran_order=False,shape=tuple(shape)) and Path(path).stat().st_size==offset+math.prod(shape)*2,'Complete represented BF16 output required')
    return offset


def assess(plan):
    audit=pin(plan['qualified_QK_audit']);require(audit['status']=='ACTUAL_ALL8_ACTIVE_QK_AND_SOURCE_PASS','Earned unchanged all8 QK references required')
    cases=[]
    for b in plan['operations']:
        prep,actual,mf=[pin(b[k]) for k in ('preparation','admitted_plan','manifest')];job=Path(b['job'])
        launch,receipt=[read(job/n) for n in ('launch.json','receipt.json')];index=prep['resource']['physical_GPU']
        require(read(job/'job.json')==mf and sha(job/'job.json')==launch['job_sha256']==b['manifest']['sha256'] and job.name==receipt['label']==mf['label'],'Exact actual queue binding differs')
        require(actual['default_off'] is False and actual['dispatch_allowed'] is True and actual['qualified_QK_audit']==plan['qualified_QK_audit'],'Actual source/QK audit authority differs')
        for k,v in prep.items():
            if k not in ('default_off','dispatch_allowed','hold_reason','source_sha256'):require(actual[k]==v,'Protected VJP contract changed:'+k)
        require(mf['source_sha256']==launch['source_sha256']=={**actual['source_sha256'],b['admitted_plan']['path']:b['admitted_plan']['sha256']},'Exact actual source archive differs')
        for digest in set(mf['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Archived executable source changed')
        command=[str(Path(prep['worker']).parents[3]/'benchmarks/.venv/bin/python'),prep['worker'],'--run','--plan',b['admitted_plan']['path'],'--output','{output}']
        require(mf['command']==command and launch['command']==receipt['command']==[x.replace('{output}',str(job/'worker')) for x in command],'Actual complete-frame argv differs')
        require(mf['gpus']==launch['gpus']==receipt['gpus']==[index] and launch['uuids']==[prep['resource']['UUID']] and len(launch['cores'])==mf['cpu_threads']==mf['worker_threads']==1
            and mf['max_ram_gib']==16 and mf['max_gpu_memory_mib']=={str(index):12288} and mf['timeout_seconds']==210 and mf['environment']=={},'Actual declared VJP resource envelope differs')
        require(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=210,'Actual VJP failed')
        require(read(job/'worker/executed-plan.json')==actual,'Actual executed plan changed');r=pin(b['result']);fixture=read(job/'worker/fixture-qualification.json')
        require(fixture['sha256']==audit['fixture']['sha256']==prep['fixture_sha256'] and fixture['historical_training_source_owner_gap_retained'] is True,'Same represented operation fixture required')
        require(r['completed'] is True and r['error'] is None and r['worker_sha256']==actual['worker_sha256'] and r['plan_sha256']==b['admitted_plan']['sha256']
            and r['CPU_affinity']==launch['cores'] and r['physical_GPU']==index and r['UUID']==prep['resource']['UUID'] and r['capability']==prep['resource']['capability']
            and r['torch_threads']==r['torch_interop_threads']==1 and r['precision_flags_restored'] is True and r['native_forward_library_selector_restored'] is True
            and r['peak_reserved_bytes']<=12*2**30 and r['peak_RSS_bytes']<=16*2**30 and 0<r['worker_seconds']<=180
            and r['native_forward_graph_retained_for_numerical_diagnostic'] is False and r['full_attention_VJP_qualified'] is False
            and r['new_F64_QK_GEMMs']==0 and r['attention_backward_native'] is True,'Actual source/precision/native-frame scope differs')
        ledger_link=r['retained_call_ledger'];ledger=pin(ledger_link)
        require(Path(ledger_link['path']).parent==job/'worker' and Path(ledger_link['path']).stat().st_size==ledger_link['bytes']
            and ledger['actual_ATen_call_ledger']==r['actual_ATen_call_ledger']
            and ledger['QK_backward_native_candidate_call_metadata']==r['QK_backward_native_candidate_call_metadata'], 'Actual retained call ledger differs')
        pairs={}
        for arm in ('native','candidate'):
            calls=[{k:v for k,v in row.items() if k not in ('arm','phase')} for row in ledger['actual_ATen_call_ledger']
                   if row['arm']==arm and row['phase']=='backward' and row['op']=='aten.bmm.default' and row.get('actual_dScore_operand')]
            require(len(calls)==2 and {row['actual_dScore_operand'] for row in calls}=={'A','B'}
                and calls==r['QK_backward_native_candidate_call_metadata'][arm], 'Exactly two actual incoming-gradient contraction roles required')
            pairs[arm]={('dQ' if row['actual_dScore_operand']=='A' else 'dK_transposed'):row for row in calls}
        counts={arm:sum(row['arm']==arm and row['phase']=='forward' and row['op']=='aten.bmm.default' for row in ledger['actual_ATen_call_ledger']) for arm in ('native','candidate')}
        require(pairs==r['QK_backward_metadata_paired_by_actual_dScore_role'] and pairs['native']==pairs['candidate']
            and counts==r['forward_BMM_counts']=={'native':2,'candidate':1}, 'Exact role-paired native backward and eliminated native forward QK required')
        timings=r['whole_attention_FW_plus_VJP_timing']
        for arm in ('native','candidate'):
            entry=timings[arm];samples=entry['samples_ms']
            require(len(samples)==3 and all(math.isfinite(x) and x>0 for x in samples) and entry['median_ms']==sorted(samples)[1]
                and entry['all_output_and_gradient_allocation_included'] is True and entry['dispatch_ledger_disabled'] is True, 'Actual allocation-inclusive timing contract differs')
        require(r['ratio_to_native']==timings['candidate']['median_ms']/timings['native']['median_ms']
            and r['full_F64_VJP_status']=='NOT_REQUIRED_FOR_EARNED_BYTE_PRESERVING_NATIVE_FRAME', 'Original same-represented-byte reference reuse differs')
        for name,link in r['actual_owned_sources'].items():require(actual['source_sha256'].get(link['path'])==link['sha256'],'Unpinned actual imported source:'+name)
        require([c['head'] for c in r['QK_metrics']]==list(range(8)) and all(c['metrics']['candidate']['coordinate_and_each_row_gates_pass'] for c in r['QK_metrics']), 'Prespecified reused all8 QK strict gate differs')
        require(set(r['compiled_kernel']['artifacts'])=={'ptx','cubin'},'Actual compiled artifact pair required')
        for kind,link in r['compiled_kernel']['artifacts'].items():require(kind in ('ptx','cubin') and sha(link['path'])==link['sha256'] and Path(link['path']).stat().st_size==link['bytes'],'Actual compiled binary changed')
        links={x['role']:x for x in r['retained_arrays']};names=('Y','gQ','gK','gV');require(set(links)=={a+'.'+n for a in ('native','candidate') for n in names},'Complete whole-frame output coverage required')
        exact={}
        for name in names:
            shape=[1,N,8,512] if name=='Y' else [1,8,N,512] if name=='gQ' else [1,1,N,512]
            offsets={}
            for arm in ('native','candidate'):
                link=links[arm+'.'+name];require(Path(link['path']).parent==job/'worker' and sha(link['path'])==link['sha256'] and Path(link['path']).stat().st_size==link['bytes'],'Saved actual whole-frame output changed')
                offsets[arm]=array(link['path'],shape)
            same=True
            with Path(links['native.'+name]['path']).open('rb') as a,Path(links['candidate.'+name]['path']).open('rb') as bstream:
                a.seek(offsets['native']);bstream.seek(offsets['candidate'])
                while True:
                    left,right=a.read(2**20),bstream.read(2**20)
                    if left!=right:same=False
                    if not left:break
            exact[name]=same
        require(sum(x['bytes'] for x in links.values())<=512*2**20,'Declared512MiB retained output envelope exceeded')
        cases.append(dict(physical_GPU=index,actual_GPU_receipt=receipt,operation=b,outputs_byte_exact=exact,
            independently_full_saved_Y_gQ_shared_gK_gV_verified=all(exact.values()),
            incoming_dScore_and_active_score_equality_source_bound_GPU_reports=dict(dScore=r['full_incoming_dScore_bytes_exact_diagnostic'],active_score=r['active_score_bytes_exact_diagnostic']),
            native_forward_graph_retained_for_diagnostic=False,operation_fixture_VJP_bytes_verified=all(exact.values()),actual_native_backward_role_contract=pairs,whole_attention_FW_plus_VJP_timing=timings,ratio_to_native=r['ratio_to_native'],full_attention_VJP_qualified=False,compiled_kernel=r['compiled_kernel']))
    passed=all(c['independently_full_saved_Y_gQ_shared_gK_gV_verified'] for c in cases)
    return dict(status='ACTUAL_REAL_NATIVE_BACKWARD_SOURCE_AND_ALL_OUTPUT_BYTES_PASS' if passed else 'ACTUAL_REAL_NATIVE_BACKWARD_OUTPUT_DIFFERENCE_RETAINED',cases=cases,
        qualified_QK_audit=plan['qualified_QK_audit'],saved_F64_reference_arrays_rehashed_or_recomputed=False,
        historical_training_owner_fixture_gap_retained=True,real_candidate_backward_implementation_qualified=passed,operation_fixture_native_equivalent_full_VJP_qualified=passed,current_training_source_qualified=False,full_attention_VJP_qualified=False,training_quality_qualified=False,automatic_promotion=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"GPU_framework_calls":0}')
    else:
        require(args.plan and args.output and not args.output.exists() and len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Fresh emptyCUDA/oneCPU actual readout required')
        plan=read(args.plan);require(plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['reader_sha256']==sha(__file__),'Explicit CPU source admission required')
        for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'CPU source changed:'+path)
        resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('VJP CPU120s')));signal.setitimer(signal.ITIMER_REAL,120)
        result=assess(plan);result['CPU']=dict(seconds=time.monotonic()-began,affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_framework_calls=0)
        require(result['CPU']['seconds']<=120 and result['CPU']['peak_RSS_bytes']<=300*2**20,'CPU bounded300MiB/120s envelope exceeded');write(args.output,result)
