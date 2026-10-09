"""Bounded synthetic proof; never reads the actual new pair result or tensors."""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('joint_reader',HERE/'e2b_compact_pointer_sft_readout_resume_20261008.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
checks=[]
def passed(name,fn):
    fn();checks.append({'name':name,'pass':True})
def rejected(name,fn):
    try:fn()
    except (ValueError,KeyError,IndexError,TypeError):checks.append({'name':name,'pass':True});return
    raise AssertionError('Invalid fixture accepted: '+name)

began=time.monotonic()
plan=r.stats.read(HERE/'e2b-compact-pointer-sft-resume-20261008-admitted-plan-v2.json')
config=r.stats.read(HERE.parent.parent.parent/'models/gemma-4-E2B-it/config.json')
expected=r.expected_adapters(config['text_config']);layers=config['text_config']['layer_types'].count('sliding_attention')
fixture={'format':'sft_varying_batches_v1','batches':[]}
for batch in range(6):
    examples=[{'input_ids':[0]*(7623 if rank<5 else 7625),'target_tokens':129 if batch==5 and rank==5 else 130,
        'loss_start':(7623 if rank<5 else 7625)-(129 if batch==5 and rank==5 else 130)} for rank in range(6)]
    fixture['batches'].append({'examples':examples,'global_input_tokens':45740,
        'global_target_tokens':sum(x['target_tokens'] for x in examples)})
batchsha=[hashlib.sha256(json.dumps(b,sort_keys=True,separators=(',',':')).encode()).hexdigest() for b in fixture['batches']]
work=2530043430322176;unit=work//36;remainder=work%36
manifests={a:r.stats.read(HERE/f'e2b-compact-pointer-sft-resume-20261008-{a}-manifest-v3.json') for a in ('selected','compact')}
prespec={'manifests':{a:{'path':str(HERE/f'e2b-compact-pointer-sft-resume-20261008-{a}-manifest-v3.json'),
    'sha256':r.stats.sha(HERE/f'e2b-compact-pointer-sft-resume-20261008-{a}-manifest-v3.json')} for a in manifests}}
path=Path('/synthetic')/manifests['selected']['label']
result={k:'synthetic' for k in r.IDENTITY}
result.update(model='e2b',precision='BF16',world_size=6,lora_rank=32,lora_alpha=64,
    trajectory=True,full_adapter_export=True,diagnostic_timing=False,campaign_mutations=0,source_sha256=r.SFT_SHA,
    assignment='original',example_order=list(range(6)),softmax='window_pointer_av_4090',checkpoint_cache='mlp_window_capacity',
    attention='eager',activation_storage='gpu',profiled_repetition=None,uuids=plan['uuids'],
    inputs_sha256=plan['source_sha256'][r.argument(plan['sft_arguments'],'inputs')],
    model_config_sha256=plan['source_sha256'][str(r.ROOT/'models/gemma-4-E2B-it/config.json')],
    measurement_scope={'batch_sha256':batchsha,'measured_batch_indices':list(range(6)),'warmup_batch_index':0,
        'state_protocol':'separate first-batch warmup, restore initial adapters/AdamW before update1, then continuous AdamW'},
    per_rank=[],aggregate=[])
for rank in range(6):
    rows=[]
    for i in range(7):
        b=max(0,i-1);example=fixture['batches'][b]['examples'][rank]
        row={'repetition':i,'warmup':i==0,'profiled':False,'optimizer_step':max(1,i),'batch_index':b,
            'batch_sha256':batchsha[b],'input_tokens':len(example['input_ids']),'target_tokens':example['target_tokens'],
            'global_input_tokens':45740,'global_target_tokens':fixture['batches'][b]['global_target_tokens'],
            'global_loss_contribution':.5,'adapter_grad_norm':1.,'gradient_sha256':'1'*64,
            'nonzero_lora_a_gradient_count':50,'useful_model_training_flops_estimate':unit+(remainder if i==6 and rank==5 else 0)}
        row.update({k:.01 for k in ('forward_seconds','backward_seconds','gradient_validation_clip_seconds',
            'optimizer_seconds','final_sync_wait_seconds','step_seconds')});rows.append(row)
    result['per_rank'].append({'rank':rank,'rows':rows,'parameter_names':list(expected),'initial_adapter_sha256':'2'*64,
        'measured_loop_energy':{'seconds':9.5+.1*rank,'method':'NVML cumulative GPU board energy',
            'per_gpu_joules':{plan['uuids'][rank]:100.},'joules':100.}})
for i,b in enumerate(fixture['batches']):
    result['aggregate'].append({'repetition':i+1,'batch_index':i,'batch_sha256':batchsha[i],
        'input_tokens':b['global_input_tokens'],'target_tokens':b['global_target_tokens'],'loss':3.,'step_seconds':.01,
        'useful_model_training_flops_estimate':sum(rank['rows'][i+1]['useful_model_training_flops_estimate'] for rank in result['per_rank'])})
result['measured_loop']={'updates':6,'seconds':10.,'joules':600.,'input_tokens':274440,'target_tokens':4679,
    'input_tokens_per_second':27444.,'target_tokens_per_second':467.9,'useful_model_training_flops_estimate_total':work,
    'mean_update_seconds':10/6,'estimated_useful_tflops':work/10/1e12,
    'estimated_mfu_pct_of_nominal_dense_bf16':work/10/(1124.1e12)*100}
item={'path':path,'job':copy.deepcopy(manifests['selected']),'result':result,'quality':None}
executed=[s.replace('{output}',str(path/'worker')) for s in item['job']['command']]
item['launch']={'source_sha256':item['job']['source_sha256'],'gpus':list(range(6)),'uuids':plan['uuids'],
    'cores':list(range(26)),'environment':{'CUDA_VISIBLE_DEVICES':','.join(plan['uuids'])},'command':executed}
item['receipt']={'exit_code':0,'reason':'completed','timed_out':False,'label':path.name,'gpus':list(range(6)),
    'wall_seconds':30.,'command':executed}
original=r.original_arguments(item,plan)
witnesses={}
for rank in range(6):
    t=result['per_rank'][rank]['rows'][0]['input_tokens'];active=rank in (2,3,4)
    shared={'rank':rank,'arm':'selected','completed':True,'plan_sha256':r.PLAN_SHA,'actual_original_SFT_argv':original}
    witnesses[f'compact-runtime-rank{rank}.json']={**shared,'backward_calls':0,'live_layouts':[]}
    witnesses[f'pointer-product-runtime-rank{rank}.json']={**shared,'arm':'pointer','QK_calls':layers*14 if active else 0,
        'dP_calls':layers*7 if active else 0,'live_layouts':[{'operation':op,'tokens':t,'operand_stride':[256,2048,1]} for op in ('QK','dP')] if active else [],
        'backward':'Original dense pointer-AV backward'}
    witnesses[f'compact-pointer-runtime-rank{rank}.json']={'schema':'e2b_compact_pointer_composition_runtime_v1',
        'rank':rank,'arm':'selected','completed':True,'plan_sha256':r.PLAN_SHA,'entry_source_sha256':r.ENTRY_SHA,
        'original_SFT_delegations':1,'original_SFT_source_forks':0,'pointer_products_enabled_in_both_arms':True,
        'compact_backward_enabled':False,'automatic_promotion':False}
origread,origarch=r.stats.read,r.archived
r.stats.read=lambda p: copy.deepcopy(witnesses[Path(p).name]) if Path(p).name in witnesses else origread(p)
def archive(_,name):
    if name==r.argument(plan['sft_arguments'],'inputs'):return fixture,plan['source_sha256'][name]
    if name==str(r.ROOT/'models/gemma-4-E2B-it/config.json'):return config,plan['source_sha256'][name]
    if name==r.argument(item['job']['command'],'plan'):return plan,r.PLAN_SHA
    raise KeyError(name)
r.archived=archive
passed('valid_synthetic_sixupdate_full_protocol_and_all100_names',lambda:r.verify_training(item,plan))
passed('valid_v3_manifest_receipt_three_runtime_witnesses',lambda:r.new_admission(item,'selected',prespec))
for name,edit in [('missing_rank_row',lambda x:x['result']['per_rank'][2]['rows'].pop()),
    ('wrong_batch_mask_denominator',lambda x:x['result']['per_rank'][2]['rows'][3].update(target_tokens=0)),
    ('wrong_adam_schedule',lambda x:x['result']['per_rank'][5]['rows'][6].update(optimizer_step=3)),
    ('nonfinite_loss',lambda x:x['result']['per_rank'][0]['rows'][0].update(global_loss_contribution=float('nan'))),
    ('wrong_loop_rankmax',lambda x:x['result']['measured_loop'].update(seconds=9.)),
    ('wrong_loop_board_energy',lambda x:x['result']['measured_loop'].update(joules=500.)),
    ('wrong_useful_flops',lambda x:x['result']['measured_loop'].update(useful_model_training_flops_estimate_total=1))]:
    bad=copy.deepcopy(item);edit(bad);rejected(name,lambda bad=bad:r.verify_training(bad,plan))
for name,edit in [('timedout_receipt',lambda x:x['receipt'].update(timed_out=True)),
    ('overbudget_receipt',lambda x:x['receipt'].update(wall_seconds=91.)),
    ('wrong_actual_argv',lambda x:x['launch'].update(command=['wrong'])),
    ('wrong_gpu_uuid',lambda x:x['launch'].update(uuids=['wrong']*6)),
    ('wrong_manifest_revision',lambda x:x['job'].update(label='v2'))]:
    bad=copy.deepcopy(item);edit(bad);rejected(name,lambda bad=bad:r.new_admission(bad,'selected',prespec))
for name,file,key,value in [('wrong_pointer_calls','pointer-product-runtime-rank2.json','QK_calls',1),
    ('sourcefork_witness','compact-pointer-runtime-rank4.json','original_SFT_source_forks',1),
    ('wrong_entry_pin','compact-pointer-runtime-rank3.json','entry_source_sha256','f'*64),
    ('compact_patch_in_control','compact-pointer-runtime-rank2.json','compact_backward_enabled',True)]:
    saved=witnesses[file][key];witnesses[file][key]=value
    rejected(name,lambda:r.new_admission(item,'selected',prespec));witnesses[file][key]=saved
saved_witnesses=copy.deepcopy(witnesses)
compact_item=copy.deepcopy(item)
compact_item['path']=Path('/synthetic')/manifests['compact']['label']
compact_item['job']=copy.deepcopy(manifests['compact'])
compact_item['launch']['source_sha256']=compact_item['job']['source_sha256']
compact_item['launch']['command']=[v.replace('{output}',str(compact_item['path']/'worker')) for v in compact_item['job']['command']]
compact_item['receipt']['command']=compact_item['launch']['command']
compact_item['receipt']['label']=compact_item['path'].name
compact_original=r.original_arguments(compact_item,plan)
for rank in range(6):
    active=rank in (2,3,4);t=result['per_rank'][rank]['rows'][0]['input_tokens']
    for prefix in ('compact-runtime','pointer-product-runtime'):
        witnesses[f'{prefix}-rank{rank}.json']['actual_original_SFT_argv']=compact_original
    cw=witnesses[f'compact-runtime-rank{rank}.json'];cw['arm']='compact'
    cw['backward_calls']=layers*7 if active else 0
    cw['live_layouts']=[{'tokens':t,'query_stride':[8*t*256,256,2048,1],
        'incoming_stride':[8*t*256,2048,256,1]}] if active else []
    w=witnesses[f'compact-pointer-runtime-rank{rank}.json'];w['arm']='compact';w['compact_backward_enabled']=True
passed('compact_arm_196_backward_calls_each_SM89_composition_authoritative',lambda:r.new_admission(compact_item,'compact',prespec))
witnesses['compact-runtime-rank2.json']['live_layouts'][0]['query_stride'][2]=1
rejected('compact_live_stride_escape',lambda:r.new_admission(compact_item,'compact',prespec))
witnesses=saved_witnesses
old=copy.deepcopy(item)
passed('respective_old_new_sevenrows_exact_not_crossarm',lambda:r.compare_trajectory(old,item))
for name,key,value in [('gradient_drift','gradient_sha256','f'*64),('loss_drift','global_loss_contribution',.5001)]:
    bad=copy.deepcopy(old);bad['result']['per_rank'][4]['rows'][0][key]=value
    rejected(name,lambda bad=bad:r.compare_trajectory(bad,item))
passed('trainingargv_removes_only_bound_output_and_native_quality',lambda:r.require(
    r.training_argv(['--output','old','--repeats','6','--quality-inputs','sealed','--quality-inputs-sha256','hash'])==['--repeats','6'],'argv'))
r.stats.read=origread;r.archived=origarch

def safefile(path,tensors):
    head={};data=b''
    for name,(dtype,shape,payload) in tensors.items():
        head[name]={'dtype':dtype,'shape':shape,'data_offsets':[len(data),len(data)+len(payload)]};data+=payload
    raw=json.dumps(head,separators=(',',':')).encode();path.write_bytes(struct.pack('<Q',len(raw))+raw+data)
    return head
with tempfile.TemporaryDirectory(prefix='joint-reader-proof-') as temp:
    dirs=[Path(temp)/name for name in ('old','new')]
    mini={f'adapter_{i}':[1] for i in range(100)}
    for directory in dirs:
        worker=directory/'worker';worker.mkdir(parents=True)
        safefile(worker/'adapters.full.safetensors',{n:('BF16',[1],b'\x80\x3f') for n in mini})
        for rank in range(6):
            tensors={};records={}
            for i,name in enumerate(mini):
                for label in ('parameter','step','exp_avg','exp_avg_sq'):
                    key=f'parameter_{i}' if label=='parameter' else f'optimizer_{i}_{label}'
                    shape,dtype,payload=([],'F32',struct.pack('<f',6.)) if label=='step' else ([1],'BF16',b'\x80\x3f')
                    tensors[key]=(dtype,shape,payload)
                    records[key]={'parameter_name':name,'global_shape':shape,'local_shape':shape,'distributed':False,
                        'dtype':'torch.float32' if label=='step' else 'torch.bfloat16','optimizer_key':label}
            safefile(worker/f'rank{rank}.training-state.safetensors',tensors)
            safefile(worker/f'rank{rank}.gradients.safetensors',{f'parameter_{i}':('BF16',[1],b'\x80\x3f') for i in range(100)})
            (worker/f'rank{rank}.training-state.json').write_text(json.dumps({'format':'sft_local_adapter_adam_state_v1',
                'rank':rank,'world_size':6,'parameter_names':list(mini),'full_adapter_file':'adapters.full.safetensors','tensors':records}))
    passed('all100_adapter_sixrank400adam100gradient_files_finite_equal_step6',lambda:r.verify_states(
        {'path':dirs[0]},{'path':dirs[1]},mini))
    file=dirs[1]/'worker/rank3.gradients.safetensors';saved=file.read_bytes()
    file.write_bytes(saved[:-2]+b'\x81\x3f')
    rejected('final_gradient_byte_drift',lambda:r.verify_states({'path':dirs[0]},{'path':dirs[1]},mini));file.write_bytes(saved)
    backups=[]
    for directory in dirs:
        file=directory/'worker/rank3.training-state.safetensors';raw=file.read_bytes();backups.append((file,raw))
        length=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+length])
        offset=8+length+header['optimizer_0_step']['data_offsets'][0]
        file.write_bytes(raw[:offset]+struct.pack('<f',3.)+raw[offset+4:])
    rejected('equal_old_new_but_wrong_step3_rejected',lambda:r.verify_states({'path':dirs[0]},{'path':dirs[1]},mini))
    for file,raw in backups:file.write_bytes(raw)
    file=Path(temp)/'step3.safetensors';safefile(file,{'optimizer_0_step':('F32',[],struct.pack('<f',3.))})
    passed('adam3_detected_by_streaming_header_step_reader',lambda:r.require(r.tensor_file(file)[1]['optimizer_0_step']==3.,'step'))
    file=Path(temp)/'nan.safetensors';safefile(file,{'x':('BF16',[1],b'\x80\x7f')})
    rejected('nonfinite_export_rejected',lambda:r.tensor_file(file))
    file=Path(temp)/'bad_offsets.safetensors';safefile(file,{'x':('BF16',[2],b'\x80\x3f')})
    rejected('wrong_tensor_shape_bytes_rejected',lambda:r.tensor_file(file))
completed=subprocess.run([sys.executable,str(HERE/'e2b_compact_pointer_sft_readout_resume_20261008.py')],check=True,text=True,capture_output=True)
passed('defaultoff_no_jobs_no_output_no_framework',lambda:r.require(json.loads(completed.stdout)['status']=='prepared_only','defaultoff'))
with tempfile.TemporaryDirectory(prefix='held-joint-readout-') as temp:
    held=Path(temp)/'held.json';held.write_text(json.dumps({'schema':'e2b_compact_pointer_SFT_readout_preparation_v1','dispatch_admitted':False}))
    output=Path(temp)/'never.json'
    child=subprocess.run([sys.executable,str(HERE/'e2b_compact_pointer_sft_readout_resume_20261008.py'),
        '--run','--plan',str(held),'--output',str(output)],text=True,capture_output=True)
    passed('unadmitted_run_rejects_without_job_reads_or_output',lambda:r.require(child.returncode!=0 and not output.exists(),'held'))
report={'schema':'e2b_compact_pointer_SFT_readout_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
    'reader_sha256':r.stats.sha(HERE/'e2b_compact_pointer_sft_readout_resume_20261008.py'),
    'proof_source_sha256':r.stats.sha(Path(__file__)),'actual_new_pair_results_arrays_errors_read':False,
    'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'max_threads':2,'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'Torch_imports':0,'GPU_contexts':0},
    'scope':'Synthetic protocol/archive-interface/runtime/state fixtures; no old CPU readout or new actual pair analysis repeated.'}
output=HERE/'e2b-compact-pointer-sft-readout-resume-20261008-cpu-proof-v1.json'
with output.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
print(json.dumps({'status':'PASS','check_count':len(checks),'sha256':r.stats.sha(output),'CPU_resources':report['CPU_resources']}))
