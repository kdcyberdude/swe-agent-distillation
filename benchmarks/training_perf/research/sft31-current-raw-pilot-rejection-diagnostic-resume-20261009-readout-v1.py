"""Default-off retained local-versus-reduced diagnostics; no qualification."""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pathlib
import signal
import struct
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-raw-pilot-rejection-diagnostic-resume-20261009-'
PREP=HERE/(PREFIX+'readout-preparation-v1.json')
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_raw_local_and_native_attention_update1_capture_resume_20261009_v1'
B_BYTES=49807360;DATA_LIMIT=2**30;DATA_READ=0;PINS={};STATE_SCOPED={}


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    path=Path(path);require(path.stat().st_size<=8*2**20,'Metadata/source cap; no unbudgeted arrays')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    path=Path(path);require(path.suffix=='.json','JSON metadata only')
    PINS[str(path)]=sha(path)
    return json.loads(path.read_text())


def pinned(item):
    value=read(item['path']);require(PINS[item['path']]==item['sha256'],'Pinned metadata/source join')
    return value


def header(raw,size):
    require(len(raw)>=8,'Safetensors eight-byte length')
    length=int.from_bytes(raw[:8],'little');require(0<length<=2*2**20 and len(raw)>=8+length,'Bounded complete safetensors header')
    data=json.loads(raw[8:8+length]);items={k:v for k,v in data.items() if k!='__metadata__'};end=8+length
    spans=[]
    for name,item in items.items():
        require(item['dtype'] in ('BF16','F32') and all(type(x) is int and x>=0 for x in item['shape']),'Known represented dtype/shape')
        lo,hi=item['data_offsets'];bytes_=math.prod(item['shape'])*(2 if item['dtype']=='BF16' else 4)
        require(type(lo) is int and type(hi) is int and hi-lo==bytes_ and 0<=lo<=hi<=size-end,'Exact represented tensor interval')
        spans.append((lo,hi,name))
    cursor=0
    for lo,hi,_ in sorted(spans):require(lo==cursor,'No overlapping/gapped tensor payload');cursor=hi
    require(end+cursor==size,'Exact safetensors coverage/file size')
    return items,end


def whole(path,expected=None):
    global DATA_READ
    path=Path(path);before=path.stat();require(before.st_size<=64*2**20,'Per-rank retained gradient64MiB cap')
    DATA_READ+=before.st_size;require(DATA_READ<=DATA_LIMIT,'At most1GiB logical header+onepass values')
    raw=path.read_bytes();after=path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'Readonly gradient file stable')
    digest=hashlib.sha256(raw).hexdigest()
    if expected:require(digest==expected,'Independent onepass capture SHA')
    PINS[str(path)]=digest
    items,start=header(raw,len(raw));return raw,items,start


def steps(path,metadata):
    global DATA_READ
    path=Path(path)
    before=path.stat()
    with path.open('rb') as stream:
        lead=stream.read(8);require(len(lead)==8,'Adamstate length');length=int.from_bytes(lead,'little')
        require(0<length<=2*2**20,'Adamstate bounded header');body=stream.read(length);DATA_READ+=8+length
        items,start=header(lead+body,path.stat().st_size)
        require(set(items)==set(metadata['tensors']),'Complete exact Adam/adapters header keys')
        for name,item in metadata['tensors'].items():
            require(item['dtype'] in ('torch.bfloat16','torch.float32'),'Original represented state dtype')
            require(name in items and items[name]['shape']==item['local_shape'] and items[name]['dtype']==('BF16' if item['dtype']=='torch.bfloat16' else 'F32'),'Retained Adam/adapters header geometry')
            if item.get('optimizer_key')=='step':
                require(items[name]['dtype']=='F32' and items[name]['shape']==[],'OriginalF32 Adamstep scalar')
                stream.seek(start+items[name]['data_offsets'][0]);value=stream.read(4);DATA_READ+=len(value)
                require(len(value)==4 and struct.unpack('<f',value)[0]==1.,'Actual normal Adamstep1')
        require(len(items)==880 and sum(x.get('optimizer_key')=='step' for x in metadata['tensors'].values())==220,'Complete220/880 Adamstate contract')
    after=path.stat();require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'Readonly state file stable')
    STATE_SCOPED[str(path)]={'header_sha256':hashlib.sha256(lead+body).hexdigest(),'header_bytes':8+length,'step_scalar_bytes':880,'full_payload_sha256':None,'moment_values_read':False}
    require(DATA_READ<=DATA_LIMIT,'Bounded header/step value reads')


def values(np,raw,start,item,offset,count):
    require(item['dtype']=='BF16','Original BF16 gradient')
    bits=np.frombuffer(raw,dtype='<u2',count=count,offset=start+item['data_offsets'][0]+offset*2)
    return bits,(bits.astype(np.uint32)<<16).view(np.float32)


def compare(np,left,right,shape,rank,stage,name):
    size=math.prod(shape);totals={k:[] for k in ('native_square','candidate_square','difference_square','dot')}
    result={'elements':size,'different_bits':0,'different_values':0,'max_abs_error':0.,'nonfinite':0,'outliers':[]}
    for offset in range(0,size,262144):
        count=min(262144,size-offset);ab,a=values(np,*left,offset,count);bb,b=values(np,*right,offset,count)
        require(bool(np.isfinite(a).all()) and bool(np.isfinite(b).all()),'Finite paired represented gradient values')
        difference=b-a;absolute=np.abs(difference)
        result['different_bits']+=int(np.count_nonzero(ab!=bb));result['different_values']+=int(np.count_nonzero(a!=b))
        result['max_abs_error']=max(result['max_abs_error'],float(absolute.max(initial=0)))
        for key,array in (('native_square',a*a),('candidate_square',b*b),('difference_square',difference*difference),('dot',a*b)):
            totals[key].append(float(np.sum(array,dtype=np.float32)))
        if bool(np.any(absolute)):
            indices=np.argpartition(absolute,-min(4,count))[-min(4,count):]
            result['outliers'].extend({'rank':rank,'stage':stage,'name':name,'flat_index':offset+int(i),'native':float(a[i]),'candidate':float(b[i]),'abs_error':float(absolute[i])} for i in indices if absolute[i]>0)
    sums={key:math.fsum(items) for key,items in totals.items()};result['F32_vector_statistic_sums']=sums
    require(all(math.isfinite(x) for x in sums.values()),'Represented diagnostic F32 statistics finite')
    result['relative_L2']=math.sqrt(sums['difference_square']/sums['native_square']) if sums['native_square'] else None
    result['native_RMS']=math.sqrt(sums['native_square']/size) if size else None
    result['cosine']=sums['dot']/math.sqrt(sums['native_square']*sums['candidate_square']) if sums['native_square'] and sums['candidate_square'] else None
    result['outliers']=sorted(result['outliers'],key=lambda x:x['abs_error'],reverse=True)[:8]
    return result


def aggregate(items):
    sums={key:math.fsum(item['F32_vector_statistic_sums'][key] for item in items) for key in items[0]['F32_vector_statistic_sums']}
    size=sum(item['elements'] for item in items)
    return {'elements':size,'different_bits':sum(x['different_bits'] for x in items),'different_values':sum(x['different_values'] for x in items),
            'max_abs_error':max(x['max_abs_error'] for x in items),'relative_L2':math.sqrt(sums['difference_square']/sums['native_square']) if sums['native_square'] else None,
            'native_RMS':math.sqrt(sums['native_square']/size) if size else None,
            'cosine':sums['dot']/math.sqrt(sums['native_square']*sums['candidate_square']) if sums['native_square'] and sums['candidate_square'] else None,
            'F32_vector_statistic_sums':sums,'outliers':sorted([o for x in items for o in x['outliers']],key=lambda x:x['abs_error'],reverse=True)[:8]}


def closed_operation(op,arm,prep):
    job_path=Path(op['job']);plan=pinned(op['AP']);manifest=pinned(op['MF']);admission=pinned(op['actual_admission'])
    require(admission['status']==op['actual_admission_success_status'] and admission['AP']==op['AP'] and admission['MF']==op['MF'] and admission['entry']==op['entry'],'Actual combined worker-admission function record')
    job,launch,receipt=[read(job_path/name) for name in ('job.json','launch.json','receipt.json')]
    require(job==manifest and sha(job_path/'job.json')==op['MF']['sha256']==launch['job_sha256']
            and job['label']==receipt['label']==plan['job_label']==job_path.name,'Exact closed job/MF/AP')
    require(job['source_sha256']==launch['source_sha256']=={**plan['source_sha256'],op['AP']['path']:op['AP']['sha256']}
            and launch['command']==receipt['command']==[x.replace('{output}',str(job_path/'worker')) for x in job['command']], 'Actual complete immutable command/source closure')
    require(job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)) and launch['uuids']==plan['GPU_UUIDs']
            and job['cpu_threads']==24 and job['worker_threads']==4 and job['max_ram_gib']==208 and job['kind']=='performance'
            and job['diagnostic_timing'] is True and launch['started_utc']<receipt['finished_utc'],'Original allocation and closed diagnostic scope')
    require(not receipt.get('timed_out') and not receipt.get('resource_violation'),'No unresolved outer resource failure')
    if receipt['exit_code']!=0:
        require(arm=='candidate' and job_path==JOB and op.get('reuse_C0_child_with_retained_C1_outer') is True,'Explicit retained V1 C1 outer/C0 candidate reuse only')
    else:require(receipt['reason']=='completed','Actual completed outer')
    require(job['command'][1]==op['controller']['path'] and job['max_artifact_bytes']<=3*2**30,'Actual controller/resource namespace')
    require(plan['endpoint_updates'][arm]==1,'Original productive firstupdate')
    for item in (op['AP'],op['entry'],op['controller'],plan['local_gradient_capture'],plan['native_attention_capture']):
        require(item['sha256']==sha(item['path'])==sha(job_path/'sources'/item['sha256']),'Selected captured executable/plugin archive')
    return job_path,plan,launch,receipt


def analyze(root,prep):
    require(root['actual_payload_reads_admitted'] is True and set(root['actual_GPU_operations'])=={'control','candidate'},'Separate two-child CPUarray admission')
    operations=root['actual_GPU_operations']
    require(all(operations['candidate'][key]==value for key,value in prep['retained_candidate_operation'].items()),'Exact earned V1 candidate reuse namespace')
    closed={arm:closed_operation(op,arm,prep) for arm,op in operations.items()}
    plans={arm:data[1] for arm,data in closed.items()};paths={arm:data[0]/'worker'/arm for arm,data in closed.items()}
    require(plans['control']['worker_arguments_by_arm']['control']==plans['candidate']['worker_arguments_by_arm']['candidate']
            and plans['control']['checkpoint_identity']==plans['candidate']['checkpoint_identity'] and plans['control']['GPU_UUIDs']==plans['candidate']['GPU_UUIDs'], 'Across-job same original objective/checkpoint/arguments/allocation')
    require(all(plans['control'][key]==plans['candidate'][key] for key in ('selected_worker_sha256','earned_initializer_state_proof','raw_resident','grouped_forward_reuse','local_gradient_capture')),'Same native/raw implementations and original initializer contract across jobs')
    source=Path(prep['original_readout_source']['path']).read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='validate_witness')
    arms={};captures={};states={};postpaths={};fixture=pinned(prep['fixture']);batch=fixture['batches'][0]
    require(batch['global_target_tokens']==417 and len(batch['examples'])==6
            and hashlib.sha256(json.dumps(batch,sort_keys=True,separators=(',',':')).encode()).hexdigest()==prep['batch_sha256'],'Exact original firstbatch IDs/masks/denominator')
    for arm in ('control','candidate'):
        op=operations[arm];job_path,plan,launch,outer_receipt=closed[arm];path=paths[arm]
        scope={'ROOT':ROOT,'JOB':job_path,'MF_SHA':op['MF']['sha256'],'pathlib':pathlib,'require':require}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<unchanged_actual_ancestor_witness_contract>','exec'),scope)
        witness=scope['validate_witness'];inner,child,result,config=[read(path/name) for name in ('launch.json','receipt.json','result.json','config.json')]
        command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',op['entry']['path'],'--run','--plan',op['AP']['path'],'--mode',arm,'--output',str(path)]
        require(inner['command']==child['command']==command and child['exit_code']==0 and inner['controller_pid']==launch['pid'] and inner['uuids']==result['uuids']==plan['GPU_UUIDs']
                and inner['outer_plan_sha256']==child['plan_SHA256']==op['AP']['sha256'] and config['outer_job']==str(job_path)
                and config['outer_plan_sha256']==op['AP']['sha256'] and 0<child['whole_child_wall_seconds']<=180
                and config['mode']==arm and result['world_size']==6 and result['trajectory'] and len(result['aggregate'])==1
                and result['measured_loop']['updates']==1 and result['measured_loop']['target_tokens']==417,
                'Both complete original warmup/reset/update1 children')
        require(result['aggregate'][0]['batch_sha256']==prep['batch_sha256'] and result['aggregate'][0]['batch_index']==0,'Actual firstupdate mask/source join')
        arms[arm]=result;captures[arm]=[];states[arm]=[];postpaths[arm]=[]
        for rank in range(6):
            runtime=read(path/f'packed-retention-rank{rank}.json');boot=read(path/f'rank{rank}.boot.json');local=read(path/f'first-local-B-rank{rank}.json');state=read(path/f'rank{rank}.training-state.json')
            require(runtime['rank']==boot['rank']==local['rank']==state['rank']==rank and runtime['mode']==local['arm']==arm
                    and runtime['completed'] and runtime['endpoint_updates']==1 and runtime['plan_sha256']==op['AP']['sha256']
                    and runtime['entry_sha256']==op['entry']['sha256'] and runtime['source_sha256']==plan['source_sha256']
                    and runtime['original_native_methods_restored'] and runtime['actual_UUID'].removeprefix('GPU-')==plan['GPU_UUIDs'][rank].removeprefix('GPU-')
                    and runtime['final_flags']==[False]*5 and runtime['Torch_threads']==4 and boot['token']==config['token'],'Actual all6 arm/source/UUID/math/restoration')
            witness(runtime['queue_ancestor_lease_witness'],boot,inner,launch,plan,PINS)
            cap=(plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20
            require(runtime['allocator_cap_bytes']==cap and 0<runtime['peak_allocated_bytes']<=runtime['peak_reserved_bytes']<=cap and runtime['peak_RSS_bytes']<=208*2**30,'Actual allocation caps')
            cleanup=read(path/f'diagnostic-hook-cleanup-rank{rank}.json')
            require(cleanup['rank']==rank and cleanup['mode']==arm and cleanup['completed_original_update_export'] and cleanup['all_observers_restored'] and not cleanup['cleanup_errors']
                    and {x['plugin'] for x in cleanup['observers']}=={'local_gradient_capture','native_attention_capture'} and all(x['observer_restored'] for x in cleanup['observers']),'Actual two observer identities restored')
            attention=next(x['finish_result'] for x in cleanup['observers'] if x['plugin']=='native_attention_capture')
            require(attention['attention_capture_disabled'] if arm=='candidate' else attention['fixtures_completed'] and attention['fixture_layers']==([1,5] if rank==1 else []),'Native-only attention completion')
            cache=runtime['original_native_final_cache']
            require(cache['GPU_current_layer_bytes']==cache['CPU_input_layout_bytes']==cache['GPU_projection_entries']==0 and cache['GPU_peak_layer_bytes']<=306561024,'Original preparation cache cleanup')
            if arm=='candidate':
                route=read(path/f'raw-resident-route-rank{rank}.json');stats=route['stats']
                require(route['completed'] and stats['native_removed']==410 and stats['FSDP_native_weights']==0 and stats['trainable_parameter_objects']==220
                        and stats['owned_raw_released'] and stats['methods_restored'] and stats['raw_identity_guard_calls']>0 and stats['remaining_sentinel_calls']>0,'Actual raw ownership cleanup')
            require(local['schema']=='first_local_before_FSDP_foreach_reduce_v1' and local['step']['repetition']==1
                    and local['step']['batch_index']==0 and local['step']['batch_sha256']==prep['batch_sha256'] and local['step']['global_target_tokens']==417
                    and local['B_count']==110 and local['B_payload_bytes']==B_BYTES and local['arguments_and_tensors_modified'] is False
                    and local['original_foreach_reduce_called_once_per_observed_call'] is True,'Actual local source/firststep/capture ledger')
            names=[name for group in local['groups'] for name in group['original_parameter_order']]
            require(len(names)==len(set(names))==220 and set(names)==set(state['parameter_names']) and len(state['parameter_names'])==220
                    and len(local['A_finite_zero'])==110 and all(x['finite'] and x['exact_zero'] for x in local['A_finite_zero'])
                    and all(group['orig_dtype']=='torch.bfloat16' and group['reduce_dtype'] is None and group['reduce_scatter_group_world_size']==6 for group in local['groups']),
                    'Complete220 source names,firstAzero and unchangedactualdtype/collective scope')
            require(local['payload']['path']==str(path/f'first-local-B-rank{rank}.safetensors'),'Exact owned local payload path')
            params={key:value for key,value in state['tensors'].items() if key.startswith('parameter_')}
            require(len(params)==220 and [params[f'parameter_{i}']['parameter_name'] for i in range(220)]==state['parameter_names'],'Exact original exported220 names/order')
            captures[arm].append(local);states[arm].append(state);postpaths[arm].append(path/f'rank{rank}.gradients.safetensors')
    require(all(states['control'][rank]['parameter_names']==states['candidate'][rank]['parameter_names']
                and {k:v for k,v in states['control'][rank]['tensors'].items() if k.startswith('parameter_')}=={k:v for k,v in states['candidate'][rank]['tensors'].items() if k.startswith('parameter_')} for rank in range(6)), 'Initial local digest comparison has matching220 names/geometry; changed geometry leaves equivalence unknown')
    require([x['initial_adapter_sha256'] for x in arms['control']['per_rank']]==[x['initial_adapter_sha256'] for x in arms['candidate']['per_rank']], 'Actual matching prewarmup initial220 local adapters')
    require(all(captures[arm][rank]['step']['preupdate_adapter_sha256']==arms[arm]['per_rank'][rank]['initial_adapter_sha256'] for arm in arms for rank in range(6)), 'Common reset state at actuallocal capture')
    attention_metadata=[]
    for kind,layer,dimension,heads,window in (('local',1,256,16,1024),('global',5,512,4,None)):
        item=read(paths['control']/'native-attention-fixtures'/(kind+'.json'))
        require(item['mode']=='control' and item['rank']==1 and item['layer']==layer and item['kind']==kind and item['source_repetition']==1 and item['source_batch_index']==0
                and item['batch_sha256']==prep['batch_sha256'] and item['initial_adapter_sha256']==arms['control']['per_rank'][1]['initial_adapter_sha256'] and item['global_target_tokens']==417
                and item['backend']=='gemma_tiled_efficient_training_v8' and item['query_chunk']==1024 and item['backward_query_head_chunk']==4
                and item['window']==window and item['mask_length']==1924 and item['mask_window']==window and item['groups']==32//heads and item['module_is_causal']
                and item['scaling']==1. and item['dropout']==0.,'Native attention actual fixture/source/objective metadata')
        require(set(item['tensors'])=={'Q','K','V','Y','gO','gQ','gK','gV'} and all(t['dtype']=='torch.bfloat16' and len(t['represented_sha256'])==64 for t in item['tensors'].values())
                and item['tensors']['Q']['shape']==[1,32,1924,dimension] and item['tensors']['K']['shape']==item['tensors']['V']['shape']==[1,heads,1924,dimension]
                and plans['control']['source_sha256'][item['source']]==item['source_sha256'],'Eight native BF16 attention boundaries and pinned implementation')
        attention_metadata.append(item)
    # All source/lease/workload evidence must pass before a retained value is read.
    import numpy as np
    named={};local_metrics=[];reduced_metrics=[];post_A_zero=True
    for rank in range(6):
        full={};reduced={}
        for arm in ('control','candidate'):
            record=captures[arm][rank];full[arm]=whole(record['payload']['path'],record['payload']['sha256'])
            require(set(full[arm][1])=={name for name in states[arm][rank]['parameter_names'] if name.endswith('lora_B.weight')},'Exact110 full logicalB header keys')
            reduced[arm]=whole(postpaths[arm][rank]);require(set(reduced[arm][1])=={f'parameter_{i}' for i in range(220)},'Complete retained postreduce A/B keys')
            steps(paths[arm]/f'rank{rank}.training-state.safetensors',states[arm][rank])
            for i,name in enumerate(states[arm][rank]['parameter_names']):
                desc_=states[arm][rank]['tensors'][f'parameter_{i}'];item=reduced[arm][1][f'parameter_{i}']
                require(item['shape']==desc_['local_shape'] and item['dtype']=='BF16' and desc_['dtype']=='torch.bfloat16'
                        and desc_['distributed'] is True and desc_['placements']==['S(0)'] and desc_['mesh_ranks']==list(range(6)),'Actual postreduce DTensor shard/header geometry')
                if name.endswith('lora_A.weight'):
                    size=math.prod(item['shape'])
                    for offset in range(0,size,262144):
                        _,value=values(np,reduced[arm][0],reduced[arm][2],item,offset,min(262144,size-offset))
                        require(bool(np.isfinite(value).all()) and not bool(np.any(value)),'Independent retained postreduce firstA finite/exactzero')
        require(states['control'][rank]['parameter_names']==states['candidate'][rank]['parameter_names'],'Same actual220 export ordering')
        for i,name in enumerate(states['control'][rank]['parameter_names']):
            if not name.endswith('lora_B.weight'):continue
            a=states['control'][rank]['tensors'][f'parameter_{i}'];b=states['candidate'][rank]['tensors'][f'parameter_{i}']
            require(a==b and full['control'][1][name]['shape']==full['candidate'][1][name]['shape']==a['global_shape'],'Comparable named full/local B geometry')
            shape=a['global_shape'];chunk=(shape[0]+5)//6;begin=min(shape[0],rank*chunk);end=min(shape[0],begin+chunk)
            require(a['local_shape']==[end-begin,*shape[1:]] and a['mesh_coordinate']==[rank],'Full local gradient to postreduce shard row placement')
            local=compare(np,(full['control'][0],full['control'][2],full['control'][1][name]),(full['candidate'][0],full['candidate'][2],full['candidate'][1][name]),shape,rank,'before_collective',name)
            post=compare(np,(reduced['control'][0],reduced['control'][2],reduced['control'][1][f'parameter_{i}']),
                         (reduced['candidate'][0],reduced['candidate'][2],reduced['candidate'][1][f'parameter_{i}']),a['local_shape'],rank,'after_collective',name)
            for outlier in post['outliers']:outlier['global_row']=begin+outlier['flat_index']//shape[1]
            local_metrics.append({'rank':rank,'name':name,**local});reduced_metrics.append({'rank':rank,'name':name,'shard_row_range':[begin,end],**post})
            bucket=named.setdefault(name,{'local':[],'postreduce':[],'global_shape':shape});bucket['local'].append(local);bucket['postreduce'].append(post)
        del full,reduced
    summaries={name:{'global_shape':value['global_shape'],'local_sixrank_diagnostics':aggregate(value['local']),
                     'assembled_postreduce_diagnostics':aggregate(value['postreduce'])} for name,value in named.items()}
    local_exact=all(x['local_sixrank_diagnostics']['different_bits']==0 for x in summaries.values())
    post_exact=all(x['assembled_postreduce_diagnostics']['different_bits']==0 for x in summaries.values())
    classification='BEFORE_COLLECTIVE_LOCAL_DIFFERENCE_OBSERVED' if not local_exact else 'COLLECTIVE_BOUNDARY_DIFFERENCE_WITH_EXACT_LOCAL_INPUTS' if not post_exact else 'NO_DIFFERENCE_REPRODUCED_IN_THIS_CAPTURE'
    return {'status':'CLOSED_FIRST_LOCAL_AND_POSTREDUCE_DIAGNOSTICS_COMPLETE','first_local_class':classification,
            'all_same_rank_named_local_B_bits_exact':local_exact,'all_assembled_postreduce_B_bits_exact':post_exact,
            'firstA_finite_zero_metadata_and_retained_postreduce_passed':post_A_zero,'local_B_tensor_pairs':660,'postreduce_B_tensor_pairs':660,
            'named_summaries':summaries,'perrank_local_diagnostics':local_metrics,'perrank_reduced_diagnostics':reduced_metrics,
            'native_attention_fixture_metadata':attention_metadata,'attention_payload_values_read':False,
            'closed_outer_receipts':{arm:data[3] for arm,data in closed.items()},'whole_outer_pair_success_claimed':False,
            'actual_FSDP_group_order_and_divide_metadata':{arm:[record['groups'] for record in captures[arm]] for arm in captures},
            'mathematical_average':'Not emulated; actual collective reduction/divide ordering is not inferred from a sum/average. All-rank differences do not prove independent rank failures.',
            'operator_cause':'Unknown. This is a local/reduction boundary diagnosis; exact represented X/gO/W and first affected operator need a separate bounded localization.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(a.output==HERE/(PREFIX+'readout-result-v1.json') and not a.output.exists(),'New exact diagnostic result')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole retainedCPU120s')));signal.alarm(120);began=time.monotonic()
    result={'schema':'first_local_before_and_after_FSDP_diagnostic_v1','numerical_qualified':False,'fresh_pilot_training_quality_qualified':False,
            'performance_qualified':False,'broader_quality_qualified':False,'implementation_repeatability_qualified':False,'automatic_promotion':False,
            'GPU_calls':0,'model_framework_imports':0,'FP64_contractions':0,'time_to_equivalent_quality':None,'physics_limit':False}
    try:
        prep=read(PREP);root=read(a.plan)
        require(set(root)==set(prep)|{'root_admitted','actual_GPU_operations','actual_payload_reads_admitted'}
                and root['root_admitted'] is True and root['default_off'] is False and root['dispatch_allowed'] is True
                and all(root[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),'Exact separate rootCPU array admission')
        require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES','')==''
                and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')),'CPU43/math1/no GPU allocation')
        for path,digest in prep['source_sha256'].items():require(sha(path)==digest,'Pinned source/policy unchanged')
        result.update(analyze(root,prep))
    except BaseException as error:
        result.update(status='UNQUALIFIED_SOURCE_RESOURCE_OR_CAPTURE_READOUT_FAILURE',error=type(error).__name__+': '+str(error),first_local_class='unknown')
        raise
    finally:
        result.update(refresh_utc=datetime.now(timezone.utc).isoformat(),CPU_seconds=time.monotonic()-began,logical_header_and_value_bytes_read=DATA_READ,
                      evidence_SHA256=PINS,state_header_and_step_scoped_evidence=STATE_SCOPED,statistics_scope='BF16 represented values converted to F32 for elementwise/F32 vector statistics; Python scalar math.fsum/ratios only. No FP64 model/GEMM/reference contraction or absolute numerical tolerance.',
                      limits='Single diagnostic capture perturbs scheduling; finite/different hashes/relative errors alone do not qualify operation correctness, training quality, speed, repeatability or hardware bounds.')
        with a.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
        signal.alarm(0)


if __name__=='__main__':main()
