"""Tiny independent arithmetic-reader checks; no Torch, GPU or pilot payload."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

import e2b_gelu_product_backward_sft_readout_resume_20261008 as reader


def admission_checks(check,reject):
    builder=reader.HERE/'e2b-compact-pointer-sft-readout-resume-20261008-cpu-proof-v1.py'
    tree=ast.parse(builder.read_text());boundary=next(i for i,n in enumerate(tree.body)
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='passed')
    ns={'__file__':str(builder)};exec(compile(ast.Module(body=tree.body[:boundary],type_ignores=[]),'frozen-tiny-protocol-builder','exec'),ns)
    ns['r'].stats.read=ns['origread'];ns['r'].archived=ns['origarch']
    reference=copy.deepcopy(ns['item'])
    for rank in reference['result']['per_rank']:
        for row in rank['rows']:
            row['useful_linear_head_lora_ple_flops']=10**12
            row['algorithmic_attention_forward_and_backward_flops_estimate']=row['useful_model_training_flops_estimate']-10**12
    spec={k:{} for k in ('jobs','manifests','preparations','admitted_plans','admitted_plan_sha256','admitted_metadata','admitted_hold_reason')}
    plans={};items={};runtime={};contracts={};archives={}
    oldread,oldarchive,oldpinned=reader.stats.read,reader.joint.archived,reader.quality.pinned
    for arm in ('native','fused'):
        prefix=reader.HERE/f'e2b-gelu-product-backward-sft-resume-20261008-{arm}'
        pp=Path(str(prefix)+'-preparation-v1.json');ap=Path(str(prefix)+'-admitted-plan-v2.json');mp=Path(str(prefix)+'-manifest-v2.json')
        prep=oldread(pp);plan=oldread(ap);manifest=oldread(mp);digest=reader.stats.sha(ap);plans[arm]=plan
        contracts[str(mp)]=(manifest,reader.stats.sha(mp));contracts[str(pp)]=(prep,reader.stats.sha(pp))
        spec['preparations'][arm]={'path':str(pp),'sha256':contracts[str(pp)][1]}
        spec['manifests'][arm]={'path':str(mp),'sha256':contracts[str(mp)][1]}
        spec['admitted_plans'][arm]=str(ap);spec['admitted_plan_sha256'][arm]=digest
        spec['admitted_metadata'][arm]={k:copy.deepcopy(plan[k]) for k in set(plan)-set(prep)}
        spec['admitted_hold_reason'][arm]=plan['hold_reason']
        for field in ('backward_numerical_admissions','backward_operation_plans'):spec[field]=plan[field]
        path=Path('/synthetic')/manifest['label'];item=copy.deepcopy(reference);item.update(path=path,job=copy.deepcopy(manifest),quality=None)
        command=[x.replace('{output}',str(path/'worker')) for x in manifest['command']]
        item['launch']={'gpus':list(range(6)),'source_sha256':manifest['source_sha256'],'command':command,'cores':list(range(26)),
            'environment':{'CUDA_VISIBLE_DEVICES':','.join(plan['uuids'])},'uuids':plan['uuids']}
        item['receipt']={'exit_code':0,'reason':'completed','timed_out':False,'label':manifest['label'],'gpus':list(range(6)),
            'wall_seconds':30.,'command':command};items[arm]=item;spec['jobs'][arm]=str(path)
        archives[(arm,str(ap))]=(plan,digest);archives[(arm,reader.argument(plan['sft_arguments'],'inputs'))]=(ns['fixture'],plan['source_sha256'][reader.argument(plan['sft_arguments'],'inputs')])
        config=str(reader.ROOT/'models/gemma-4-E2B-it/config.json');archives[(arm,config)]=(ns['config'],plan['source_sha256'][config])
        argv=reader.joint.original_arguments(item,plan)
        for rank in range(6):
            active=rank in (2,3,4);tokens={row['input_tokens'] for row in item['result']['per_rank'][rank]['rows']}
            runtime[str(path/f'worker/gelu-product-runtime-rank{rank}.json')]={'schema':'e2b_gelu_product_SFT_runtime_v1','rank':rank,
                'gelu_arm':arm,'completed':True,'candidate_active':arm=='fused','plan_sha256':digest,'entry_sha256':reader.ENTRY_SHA,
                'kernel_sha256':plan['source_sha256'][plan['gelu_kernel']],'original_MLP_method_restored':True,
                'original_selected_norm_delegations':1,'original_SFT_source_forks':0,'backward_arithmetic_native':arm=='native',
                'activation_projection_order_preserved':True,'automatic_promotion':False,
                'calls':{'forward_6144':210,'forward_12288':140} if arm=='fused' else {}}
            runtime[str(path/f'worker/fused-norm-runtime-rank{rank}.json')]={'schema':'e2b_fused_norm_SFT_runtime_v1','rank':rank,
                'completed':True,'norm_arm':'fused','plan_sha256':digest,'entry_sha256':reader.norm.ENTRY_SHA,
                'kernel_sha256':plan['source_sha256'][plan['norm_kernel']],'candidate_active':True,'original_norm_method_restored':True,
                'original_composition_delegations':1,'original_SFT_source_forks':0,'heldout_no_grad_uses_original_norm':True,
                'unscaled512_uses_original_norm':True,'automatic_promotion':False,'calls':{'native_unsupported':1,
                    **{'forward_'+kind:1 for kind in ('1536_scale1','256_scale1','512_scale1','256_scale0')},
                    'backward_1536_scale1':1232,'backward_512_scale1':70,'backward_256_scale1':287,'backward_256_scale0':84}}
            runtime[str(path/f'worker/pointer-product-runtime-rank{rank}.json')]={'rank':rank,'arm':'pointer','completed':True,
                'plan_sha256':digest,'actual_original_SFT_argv':argv,'QK_calls':28*14 if active else 0,'dP_calls':28*7 if active else 0,
                'live_layouts':[{'operation':op,'tokens':t,'operand_stride':[256,2048,1]} for op in ('QK','dP') for t in tokens] if active else []}
            runtime[str(path/f'worker/compact-runtime-rank{rank}.json')]={'rank':rank,'arm':'compact','completed':True,
                'plan_sha256':digest,'actual_original_SFT_argv':argv,'backward_calls':28*7 if active else 0,
                'live_layouts':[{'tokens':t,'query_stride':[8*t*256,256,2048,1],'incoming_stride':[8*t*256,2048,256,1]} for t in tokens] if active else []}
            runtime[str(path/f'worker/compact-pointer-runtime-rank{rank}.json')]={'schema':'e2b_compact_pointer_composition_runtime_v1',
                'rank':rank,'arm':'compact','completed':True,'plan_sha256':digest,'entry_source_sha256':reader.joint.ENTRY_SHA,
                'original_SFT_delegations':1,'original_SFT_source_forks':0,'pointer_products_enabled_in_both_arms':True,
                'compact_backward_enabled':True,'automatic_promotion':False}
    spec['operation_target_contracts']={};spec['operation_identity_fields']={};evidences={}
    for arch,gpu,cap in (('sm89',2,[8,9]),('sm120',1,[12,0])):
        p=spec['backward_operation_plans'][arch];a=spec['backward_numerical_admissions'][arch];op=oldread(Path(p['path']))
        spec['operation_target_contracts'][arch]={'physical_GPU':gpu,'GPU_capability':cap}
        spec['operation_identity_fields'][arch]={k:copy.deepcopy(op[k]) for k in ('schema','UUID','budget')}
        evidence={'schema':'e2b_gelu_product_backward_FP64_readout_v1','status':'FULL_ARRAY_FP64_LOCAL_BACKWARD_ASSESSED',
            'candidate_numerically_qualified_on_retained_cases':True,'all_coordinates_and_rows_assessed':True,
            'operation_plan_sha256':p['sha256'],'GPU_receipt':{'gpus':[gpu]},'native_numerically_qualified_on_retained_cases':False,
            'policy':{'BF16_ULP_multiplier':1.5,'global_RMS_allowance':1e-6,'row_RMSE_multiplier':.0045},'automatic_promotion':False,
            'training_quality_qualified':False,'performance_qualified':False,'cases':[{'case':label,'tokens':t,'width':w,
                'metrics':{'candidate_'+o:{'coordinate_and_row_gates_pass':True} for o in ('gG','gU')}}
                for label,t,w in (('captured_narrow',7892,6144),('duplicated_prefix_wide',1024,12288))]}
        evidences[arch]=evidence
        for arm in ('native','fused'):archives[(arm,p['path'])]=(op,p['sha256']);archives[(arm,a['path'])]=(evidence,a['sha256'])
    reader.stats.read=lambda path:copy.deepcopy(runtime[str(path)]) if str(path) in runtime else oldread(path)
    reader.joint.archived=lambda item,path:archives[('fused' if item['path']==items['fused']['path'] else 'native',path)]
    def pinned(path,digest):
        if path not in contracts:return oldpinned(path,digest)
        value,wanted=contracts[path];reader.require(digest==wanted,'Synthetic prospective file pin changed');return copy.deepcopy(value)
    reader.quality.pinned=pinned
    try:
        admit=reader.prepared_admit()
        for arm in ('native','fused'):admit(items[arm],arm,spec);check('Complete actualv2 '+arm+' plan/manifest metadata and synthetic runtime admitted',True)
        check('Original native numerical failure does not veto separately qualified candidate',evidences['sm89']['native_numerically_qualified_on_retained_cases'] is False)
        for key,bad in (('dispatch_admitted',False),('default_off',True),('hold_reason','undeclared')):
            old=plans['fused'][key];plans['fused'][key]=bad;reject('Actualv2 '+key+' admission rejects',lambda:admit(items['fused'],'fused',spec));plans['fused'][key]=old
        plans['fused']['undeclared_root_key']=True;reject('Undeclared actual root metadata rejects',lambda:admit(items['fused'],'fused',spec));del plans['fused']['undeclared_root_key']
        old=evidences['sm89']['candidate_numerically_qualified_on_retained_cases'];evidences['sm89']['candidate_numerically_qualified_on_retained_cases']=False
        reject('Missing independent SM89 numerical admission rejects',lambda:admit(items['fused'],'fused',spec));evidences['sm89']['candidate_numerically_qualified_on_retained_cases']=old
        evidences['sm120']['policy']['row_RMSE_multiplier']=.005;reject('Prospective original accuracy tolerance remains fixed',lambda:admit(items['fused'],'fused',spec));evidences['sm120']['policy']['row_RMSE_multiplier']=.0045
        exact=reader.trajectory_exact(items['native'],items['fused']);states={'all_saved_states_and_update1_gradients_bytes_exact':True}
        check('All42 exact trajectories and six aggregate rows permit state-exact quality reuse',reader.quality_reuse_eligible(states,exact))
        for label,group,key,value in (('later gradient SHA','row','gradient_sha256','f'*64),('later loss','row','global_loss_contribution',.5001),
            ('later gradient norm','row','adapter_grad_norm',1.01),('aggregate loss','aggregate','loss',3.01)):
            bad=copy.deepcopy(items['fused']);target=bad['result']['per_rank'][5]['rows'][6] if group=='row' else bad['result']['aggregate'][5]
            target[key]=value;diagnostic=reader.trajectory_exact(items['native'],bad)
            check('State-exact but '+label+' differs forbids quality reuse without arithmetic failure',not reader.quality_reuse_eligible(states,diagnostic))
        check('Exact trajectory but changed saved states forbids quality reuse',not reader.quality_reuse_eligible({'all_saved_states_and_update1_gradients_bytes_exact':False},exact))
    finally:reader.stats.read,reader.joint.archived,reader.quality.pinned=oldread,oldarchive,oldpinned


def main():
    start=time.monotonic();assert sorted(os.sched_getaffinity(0))==[46,47];checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def reject(name,callback):
        try:callback()
        except ValueError:checks.append(name);return
        raise AssertionError(name+' accepted')
    entry=Path(reader.__file__)
    result=subprocess.run([sys.executable,str(entry)],text=True,capture_output=True,check=True)
    check('Actual default-off before any payload or Torch',json.loads(result.stdout)=={'dispatch_allowed':False,'Torch_imported':False,'payload_reads':0,'GPU_calls':0})
    check('Reused original admission prepares without real frameworks',callable(reader.prepared_admit()) and 'torch' not in sys.modules)
    def tensor_file(path,entries):
        header={};payload=b''
        for name,(dtype,shape,bits) in sorted(entries.items()):
            block=struct.pack('<'+('H' if dtype=='BF16' else 'f')*len(bits),*bits)
            header[name]={'dtype':dtype,'shape':shape,'data_offsets':[len(payload),len(payload)+len(block)]};payload+=block
        h=json.dumps(header,sort_keys=True,separators=(',',':')).encode();path.write_bytes(struct.pack('<Q',len(h))+h+payload)
    admission_checks(check,reject)
    with tempfile.TemporaryDirectory() as directory:
        d=Path(directory);a=d/'a.safetensors';b=d/'b.safetensors'
        source=d/'sources';source.mkdir();payload=b'executed source';digest=hashlib.sha256(payload).hexdigest();(source/digest).write_bytes(payload)
        item={'path':d,'job':{'source_sha256':{'one':digest,'same_bytes_second_path':digest}}}
        check('Actually archived source hashes deduplicated and validated',reader.archive_integrity(item)['unique_archived_sources']==1)
        (source/digest).write_bytes(b'changed source');reject('Actually archived byte corruption rejects before metric admission',lambda:reader.archive_integrity(item))
        entries={'parameter_0':('BF16',[1,2],[0x3f80,0xbf80]),'optimizer_0_step':('F32',[],[6.])}
        tensor_file(a,entries);tensor_file(b,entries)
        same=reader.array_comparison(a,b)
        check('All actual tiny tensors finite and exact',same['file_bytes_exact'] and same['all_tensor_payloads_bytes_exact'])
        check('Exact values still reported at worst coordinate',same['tensors']['parameter_0']['reference_at_worst']==1.)
        changed={**entries,'parameter_0':('BF16',[1,2],[0x3f81,0xbf80])};tensor_file(b,changed)
        difference=reader.array_comparison(a,b)
        check('Arithmetic byte differences allowed with full descriptive errors',not difference['file_bytes_exact']
            and difference['tensors']['parameter_0']['unequal_elements']==1 and difference['tensors']['parameter_0']['max_abs_error']==.0078125
            and difference['tensors']['parameter_0']['relative_L2']>0)
        check('Adam F32 scalar still exact/finite',difference['tensors']['optimizer_0_step']['unequal_elements']==0)
        check('Comparison fully JSON serializable',bool(json.dumps(difference,allow_nan=False)))
        tensor_file(b,{**entries,'parameter_0':('BF16',[1,2],[0x7f80,0])});reject('BF16 nonfinite rejected before arithmetic report',lambda:reader.array_comparison(a,b))
        tensor_file(b,{**entries,'optimizer_0_step':('F32',[],[float('inf')])});reject('F32 nonfinite rejected',lambda:reader.array_comparison(a,b))
        tensor_file(b,{'parameter_0':('BF16',[2,1],[0x3f80,0xbf80]),'optimizer_0_step':('F32',[],[6.])});reject('Shape coverage differs',lambda:reader.array_comparison(a,b))
        tensor_file(b,entries);b.write_bytes(b.read_bytes()[:-1]);reject('Truncated payload rejects',lambda:reader.array_comparison(a,b))
        expected={f'module.tiny{i}.lora_A.weight':[1,2] for i in range(100)}
        names=list(expected)
        paths={}
        for arm in ('native','candidate'):
            worker=d/arm/'worker';worker.mkdir(parents=True);paths[arm]={'path':d/arm}
            tensor_file(worker/'adapters.full.safetensors',{name:('BF16',[1,2],[0x3f80+(arm=='candidate' and i==0),0]) for i,name in enumerate(names)})
            for rank in range(6):
                records={};state={};gradient={}
                for i,name in enumerate(names):
                    for label in ('parameter','step','exp_avg','exp_avg_sq'):
                        key=f'parameter_{i}' if label=='parameter' else f'optimizer_{i}_{label}'
                        dtype,shape=('F32',[]) if label=='step' else ('BF16',[1,2])
                        value=[6.] if label=='step' else [0x3f80+(arm=='candidate' and i==0 and label=='parameter'),0]
                        state[key]=(dtype,shape,value)
                        records[key]={'parameter_name':name,'global_shape':shape,'local_shape':shape,'distributed':False,
                            'dtype':'torch.float32' if label=='step' else 'torch.bfloat16'}
                        if label!='parameter':records[key]['optimizer_key']=label
                    gradient[f'parameter_{i}']=('BF16',[1,2],[0x3f80+(arm=='candidate' and i==0),0])
                tensor_file(worker/f'rank{rank}.training-state.safetensors',state)
                tensor_file(worker/f'rank{rank}.gradients.safetensors',gradient)
                (worker/f'rank{rank}.training-state.json').write_text(json.dumps({'format':'sft_local_adapter_adam_state_v1','rank':rank,'world_size':6,
                    'parameter_names':names,'full_adapter_file':'adapters.full.safetensors','tensors':records}))
        states=reader.candidate_state_comparisons(paths['native'],paths['candidate'],expected)
        check('Actual old finite state helper validates all100/400/sixranks despite arithmetic differences',len(states['independent_finite_coverage_validation']['ranks'])==6
            and not states['all_saved_states_and_update1_gradients_bytes_exact'] and not states['arithmetic_differences_alone_fail'])
        check('Candidate no exact-state quality reuse',states['numeric_comparisons']['adapters']['tensors'][names[0]]['unequal_elements']==1)
        require_steps=reader.joint.verify_states
        same=reader.candidate_state_comparisons(paths['native'],paths['native'],expected)
        check('Quality reuse possible only actual all saved file equality',same['all_saved_states_and_update1_gradients_bytes_exact'])
        path=paths['candidate']['path']/'worker/rank0.training-state.safetensors';header,base=reader.safetensors_header(path)
        data=bytearray(path.read_bytes());start_offset=base+header['optimizer_0_step']['data_offsets'][0];data[start_offset:start_offset+4]=struct.pack('<f',7.);path.write_bytes(data)
        reject('Actual Adam step7 fails independent state coverage',lambda:require_steps(paths['candidate'],paths['candidate'],expected))
    values=[];plan={'source_sha256':{'kernel':'hash'},'gelu_kernel':'kernel'}
    for rank in range(6):values.append({'rank':rank,'schema':'e2b_gelu_product_SFT_runtime_v1','gelu_arm':'fused','completed':True,'candidate_active':True,
        'plan_sha256':'digest','entry_sha256':reader.ENTRY_SHA,'kernel_sha256':'hash','original_MLP_method_restored':True,
        'original_selected_norm_delegations':1,'original_SFT_source_forks':0,'backward_arithmetic_native':False,
        'activation_projection_order_preserved':True,'automatic_promotion':False,'calls':{'forward_6144':105,'forward_12288':140}})
    reader.gelu_witnesses(values,'fused',plan,'digest');check('Honest arithmetic changing fused witness accepted',True)
    for field,bad in (('backward_arithmetic_native',True),('activation_projection_order_preserved',False),('original_MLP_method_restored',False),('original_SFT_source_forks',1),('completed',False)):
        original=values[0][field];values[0][field]=bad;reject(field+' invalid witness rejects',lambda:reader.gelu_witnesses(values,'fused',plan,'digest'));values[0][field]=original
    values[0]['calls']['forward_6144']=104;reject('Missing narrow update/recompute coverage rejects',lambda:reader.gelu_witnesses(values,'fused',plan,'digest'));values[0]['calls']['forward_6144']=105
    values[0]['calls']['backward_6144']=105;reject('Invented backward counter field rejects',lambda:reader.gelu_witnesses(values,'fused',plan,'digest'));values[0]['calls'].pop('backward_6144')
    require=lambda n:reader.require(n,'negative guard')
    require(True);reject('Admission boolean failure rejects',lambda:require(False))
    check('No real GPU framework or future payload',all(n not in sys.modules for n in ('torch','triton')))
    report={'schema':'e2b_stable_GELU_BW_SFT_readout_CPU_proof_v2','status':'PASS','checks':checks,'check_count':len(checks),
        'reader_sha256':reader.stats.sha(entry),'proof_source_sha256':reader.stats.sha(Path(__file__)),
        'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-start,
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'Torch_imported':False,'GPU_calls':0,'actual_future_pilot_payload_reads':0},
        'scope':'Tiny actual safetensor/metadata parsing and numerical descriptive comparison; original finite/fullstate helper retains exact Adam100/400/rank6 requirements. Runtime/defaultoff negatives. No numerical GPU/SAC/quality/pilot outcome reads.'}
    assert report['CPU_resources']['wall_seconds']<=120 and report['CPU_resources']['peak_RSS_bytes']<=2*2**30
    path=reader.HERE/'e2b-gelu-product-backward-sft-resume-20261008-readout-CPU-proof-v2.json'
    with path.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'resources':report['CPU_resources'],'sha256':reader.stats.sha(path)}))


if __name__=='__main__':main()
