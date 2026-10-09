"""Strict current two-update source/cache/state audit; timing stays diagnostic."""
import argparse
import ast
import copy
from datetime import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
import e2b_sft_critical_path_av_cache_readout_resume_20261008 as previous
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require,sha,read,write
from e2b_sft_critical_path_av_cache_resume_20261008 import plan_contract
import e2b_global_triangular_qk_current_sft_entry_resume_20261008_v1 as entry
stats,joint=previous.stats,previous.joint
DERIVATIONS={}


def derive(function,changes):
    before=inspect.getsource(function);after=before
    for old,new in changes:require(after.count(old)==1,'Unique original CPU count seam required:'+old);after=after.replace(old,new)
    recovered=after
    for old,new in reversed(changes):recovered=recovered.replace(new,old)
    require(recovered==before,'Whole original numerical/objective/ownership source inverse differs')
    namespace={**function.__globals__};exec(compile(after,__file__+':'+function.__name__,'exec'),namespace)
    DERIVATIONS[function.__name__]=dict(original_source_sha256=hashlib.sha256(before.encode()).hexdigest(),changes=changes,inverse_exact=True)
    return namespace[function.__name__]


def prepare_helpers():
    verify=derive(joint.verify_training,[("argument(original, 'repeats') == '6'","argument(original, 'repeats') == '2'"),("len(result['aggregate']) == 6","len(result['aggregate']) == 2"),("scope['measured_batch_indices'] == list(range(6))","scope['measured_batch_indices'] == list(range(2))"),("len(rank_rows) == 7","len(rank_rows) == 3"),("loop['updates'] == 6","loop['updates'] == 2"),("loop['input_tokens'] == 274440","loop['input_tokens'] == 92166"),("loop['target_tokens'] == 4679","loop['target_tokens'] == 1043"),("274440 / seconds","92166 / seconds"),("4679 / seconds","1043 / seconds"),("seconds / 6","seconds / 2"),("2530043430322176","849737705766912")])
    joint.verify_compact=derive(joint.verify_compact,[('layers * 7','layers * 3')])
    states=derive(joint.verify_states,[('value == 6.0','value == 2.0'),("'Adam_step': 6","'Adam_step': 2")])
    trajectory=derive(previous.exact.exact_trajectory,[("len(old_rank['rows']) == len(new_rank['rows']) == 7","len(old_rank['rows']) == len(new_rank['rows']) == 3")])
    previous.ENTRY=str(entry.__file__);previous.ENTRY_SHA=sha(entry.__file__)
    cache=derive(previous.cache_witnesses,[("v['UUID']==plan['uuids'][rank]","'GPU-'+v['UUID']==plan['uuids'][rank]"),("v['wall_seconds']<=90","v['wall_seconds']<=240"),('len(records)==245','len(records)==105')])
    softmax=derive(previous.previous.softmax_witnesses,[('35*7','35*3'),('35*14','35*6')])
    before=inspect.getsource(previous.previous.selected.inherited.admit);source=before
    for old,new in [('239 * 7','239 * 3'),('layers * 14','layers * 6'),('layers * 7','layers * 3')]:require(source.count(old)==1,'Original selected runtime count seam required');source=source.replace(old,new)
    body=ast.parse(source).body[0].body;start=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='runtime' for t in n.targets));tail=copy.deepcopy(body[start:])
    require(isinstance(tail[1],ast.Expr) and tail[1].value.func.id=='mul_witnesses','Original selected runtime extraction seam required');tail.pop(1);tail[0].value.generators[0].iter.elts.pop(0);tail[-1]=ast.Return(value=ast.Name(id='runtime',ctx=ast.Load()))
    fn=ast.FunctionDef(name='selected',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg=n) for n in ('item','plan','digest','rows','layers','original')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=tail,decorator_list=[])
    scope=dict(vars(previous.previous.selected.inherited));exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),__file__+':original-selected-runtime3','exec'),scope)
    return verify,states,trajectory,cache,softmax,scope['selected']


def pin(link):require(sha(link['path'])==link['sha256'],'Actual evidence changed:'+link['path']);return read(link['path'])


def assess(plan):
    verify,states,trajectory,cache,softmax,selected=prepare_helpers();items={};runtimes={};plans={}
    for arm,b in plan['operations'].items():
        require(arm in ('native','triangle'),'Prespecified two arms required');prep,actual,mf=[pin(b[k]) for k in ('preparation','admitted_plan','manifest')];item=stats.load_job(Path(b['job']));items[arm]=item;plans[arm]=actual
        require(item['job']==mf and item['path'].name==mf['label']==item['receipt']['label'],'Exact actual six-GPU job binding required');receipt=item['receipt'];launch=item['launch']
        require(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=240,'Actual pilot failure retained')
        require(launch['source_sha256']==mf['source_sha256']=={**actual['source_sha256'],b['admitted_plan']['path']:b['admitted_plan']['sha256']} and sha(item['path']/'job.json')==launch['job_sha256']==b['manifest']['sha256'],'Exact actual archive closure differs')
        for digest in set(mf['source_sha256'].values()):require(sha(item['path']/'sources'/digest)==digest,'Archived source changed')
        plan_contract(prep,actual);require(actual['qk_arm']==arm and actual['cache_arm']=='av','Fixed current QK and selected AV arm required')
        wanted=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(Path(entry.__file__)),'--run','--plan',b['admitted_plan']['path'],'--qk-arm',arm,'--output','{output}']
        require(mf['command']==wanted and launch['command']==receipt['command']==[x.replace('{output}',str(item['path']/'worker')) for x in wanted],'Actual complete pilot argv differs')
        require(mf['kind']=='diagnostic' and mf['diagnostic_timing'] is True and mf['gpus']==launch['gpus']==receipt['gpus']==list(range(6)) and launch['uuids']==actual['uuids'] and mf['environment']=={}
            and all(mf[k]==v for k,v in actual['resources'].items()) and len(launch['cores'])==len(set(launch['cores']))==26,'Original six-GPU/CPU/RAM/per-card envelope differs')
        expected,rows,layers=verify(item,actual);runtime=selected(item,actual,b['admitted_plan']['sha256'],rows,layers,joint.original_arguments(item,actual))
        values=[read(item['path']/f'worker/softmax-forward-runtime-rank{r}.json') for r in range(6)];softmax(values,'forward_interleave',actual,b['admitted_plan']['sha256']);runtime['softmax']=values
        config,_=joint.archived(item,str(ROOT/'models/gemma-4-E2B-it/config.json'));av=[read(item['path']/f'worker/attention-av-cache-runtime-rank{r}.json') for r in range(6)];runtime['AV']=cache(item,'av',actual,b['admitted_plan']['sha256'],av,config)
        witnesses=[]
        for rank in range(6):
            w=read(item['path']/f'worker/global-QK-current-runtime-rank{rank}.json')
            require(w['schema']=='current_original_SFT_raw_QK_diagnostic_v1' and w['rank']==rank and w['qk_arm']==arm and w['completed'] is True and w['plan_sha256']==b['admitted_plan']['sha256'] and w['entry_sha256']==actual['source_sha256'][str(Path(entry.__file__))]
                and w['original_attention_restored'] is True and w['source_inverse_exact'] is True and w['current_training_provenance'] is True and w['oracle_and_domain_guards_in_timed_loop'] is True and w['whole_training_speed_qualified'] is False and w['automatic_promotion'] is False
                and w['state']['first_difference'] is None and w['state']['backward_calls']==(21 if arm=='triangle' else 0),'Actual current QK execution/restore/provenance differs')
            require(len(w['records'])==42 and [r['ordinal'] for r in w['records']]==list(range(42)),'All original warmup+2 update FW/replay global calls required')
            for repetition in range(3):
                records=w['records'][repetition*14:(repetition+1)*14];n=rows[rank][repetition]['input_tokens']
                require(all(r['tokens']==n and r['head_active_bytes_exact_and_future_positive_zero']==[True]*8 and r['finite_bounded_QK'] is True and r['mask_canonical'] is True and r['oracle_outside_autograd'] is True and r['scale']==1. and r['recompute'] is True
                    and r['query']==dict(shape=[1,8,n,512],stride=[n*4096,512,4096,1],dtype='torch.bfloat16') and r['key']['shape']==[1,8,n,512] and r['key']['stride'][1:]==[0,512,1] and r['key']['dtype']=='torch.bfloat16' for r in records),'Current same-pass true all8 input geometry/domain/exact score oracle differs')
            for name,link in w['actual_owned_sources'].items():require(actual['source_sha256'].get(link['path'])==link['sha256'],'Actual imported helper missing:'+name)
            require(set(w['compiled_kernel'])=={str(r['input_tokens']) for r in rows[rank]},'Actual current compiled token geometry coverage required')
            for c in w['compiled_kernel'].values():
                require(set(c['artifacts'])=={'ptx','cubin'},'Compiled actual PTX/cubin required')
                for link in c['artifacts'].values():require(Path(link['path']).parent==item['path']/'worker' and Path(link['path']).stat().st_size==link['bytes'] and sha(link['path'])==link['sha256'],'Actual current compiled binary changed')
            witnesses.append(w)
        runtime['current_QK']=witnesses;runtimes[arm]=runtime
    require(set(items)=={'native','triangle'},'Both original current arms required')
    a,b=items['native'],items['triangle'];joint.compare_identity(a,b)
    require(datetime.fromisoformat(a['receipt']['finished_utc'])<=datetime.fromisoformat(b['launch']['started_utc']) and sum(i['receipt']['wall_seconds'] for i in items.values())<=480,'Exclusive pair timing/cost barrier differs')
    for key in ('boot_id','loaded_driver','uuids','environment','cores'):require(a['launch'][key]==b['launch'][key],'Matched pair environment differs:'+key)
    trajectory(a,b,'native');expected,_,_=verify(a,plans['native']);state=states(a,b,expected)
    exact=state['full_adapters']['bytes_equal'] and all(r['training_state']['bytes_equal'] and r['final_gradients']['bytes_equal'] and r['Adam_step']==2 for r in state['ranks'])
    return dict(status='CURRENT_ALL6_QK_TWO_UPDATE_SOURCE_AND_EXACT_NATIVE_STATE_PASS' if exact else 'CURRENT_TWO_UPDATE_STATE_DIFFERENCE_HELD',states=state,runtimes=runtimes,
        all18_loss_full100_gradient_hash_rows_exact=True,current_all8_QK_source_and_byte_oracle_qualified=True,current_two_update_native_equivalent_state_qualified=exact,
        source_derivations=DERIVATIONS,new_F64_GEMMs=0,current_input_F64_accuracy_assessed=False,native_current_input_mathematical_accuracy='UNASSESSED_IN_THIS_BYTE_PRESERVATION_DIAGNOSTIC',new_quality_calls=0,original48_training_quality_reused=False,whole_training_speed_qualified=False,performance_scope='Both timed loops include native/triangle diagnostic oracle and domain checks; oracle-free48 pair required.',
        diagnostic_loops={arm:item['result']['measured_loop'] for arm,item in items.items()},automatic_promotion=False,physical_limit_proven=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);args=p.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_calls":0}');return
    plan=read(args.plan);require(plan['default_off'] is False and plan['dispatch_admitted'] is True and plan['reader_sha256']==sha(__file__) and not args.output.exists() and len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Root fresh bounded CPU admission required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Actual CPU source changed:'+path)
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Current QK CPU120s')));signal.alarm(120);start=time.monotonic()
    result=assess(plan);result['CPU']=dict(seconds=time.monotonic()-start,affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    require(result['CPU']['seconds']<=120 and result['CPU']['peak_RSS_bytes']<=2*2**30 and not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Bounded no-framework CPU audit required');write(args.output,result)


if __name__=='__main__':main()
