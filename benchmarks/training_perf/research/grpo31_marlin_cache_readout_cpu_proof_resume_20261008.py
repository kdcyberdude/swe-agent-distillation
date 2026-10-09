"""Tiny stdlib scalar stages and full synthetic archive admission proof."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import grpo31_marlin_cache_readout_resume_20261008 as r

HERE=Path(__file__).resolve().parent


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')


def make_cases(plan):
    cases=[]; controls={}
    for kind,n in (('qkv',20480),('gate_up',43008)):
        size=n*5376*9//16;key='5.'+kind;controls[key]={'output_sha256':('a'if kind=='qkv'else'b')*64,'prepared':['c'*64,'d'*64]}
        for arm in r.ARMS:
            for i,stage in enumerate(r.STAGES):
                after={'native_forward_calls':i+1,'native_repack_calls':(1,1,2,4)[i],'GPU_current_layer_bytes':size,
                    'GPU_peak_layer_bytes':size,'GPU_projection_entries':1,'GPU_active_layers':{'0':5},
                    'GPU_layer_transitions':(0,0,0,2)[i],'CPU_limit_bytes':306561024,'GPU_layer_limit_bytes':306561024,
                    'CPU_cache_scope':'one_current_layer','CPU_input_layout_scope':'one_current_layer',
                    'CPU_prepared_mirror_enabled':arm=='mirror','CPU_input_layout_cache_enabled':arm=='gpu_only_host_input',
                    'CPU_prepared_bytes':size if arm=='mirror'else 0,'CPU_peak_prepared_bytes':size if arm=='mirror'else 0,
                    'CPU_projection_entries':1 if arm=='mirror'else 0,'CPU_layer_evictions':(0,0,1,3)[i]if arm=='mirror'else 0,
                    'CPU_input_layout_bytes':size if arm=='gpu_only_host_input'else 0,
                    'CPU_input_peak_layout_bytes':size if arm=='gpu_only_host_input'else 0,
                    'CPU_input_layout_entries':1 if arm=='gpu_only_host_input'else 0,
                    'CPU_input_layout_layer':5 if arm=='gpu_only_host_input'else None,
                    'CPU_input_layout_hits':(0,0,1,1)[i]if arm=='gpu_only_host_input'else 0,
                    'CPU_input_layout_misses':(1,1,1,3)[i]if arm=='gpu_only_host_input'else 0,
                    'CPU_input_layer_evictions':(0,0,0,2)[i]if arm=='gpu_only_host_input'else 0,
                    'no_CPU_mirror_device_index':None if arm=='mirror'else 0}
                before=copy.deepcopy(after);before['native_forward_calls']=i
                if i==2:before['GPU_current_layer_bytes']=0
                if i==3:before.update(GPU_active_layers={'0':0},native_repack_calls=3)
                stems=['model.language_model.layers.5.'+x for x in (('self_attn.q_proj','self_attn.k_proj','self_attn.k_proj')if kind=='qkv'else('mlp.gate_proj','mlp.up_proj'))]
                subafter=copy.deepcopy(after);subafter['native_forward_calls']=i
                cases.append({'kind':kind,'arm':arm,'stage':stage,'input_shape':[1,1024,5376],'input_stride':[5505024,5376,1],
                    'group_shape':[n,5376],'group_stems':stems,'full_output_shape':[1,1024,n],
                    'input_sha256':'e'*64,'full_output_sha256':controls[key]['output_sha256'],
                    'full_output_bytes_exact_to_default_cold':True,'prepared_q_scales_sha256':controls[key]['prepared'],
                    'cache_before':before,'cache_after':after,'complete_forward':{'synchronized_wall_ms':2.,'CUDA_event_ms':1.5},
                    'transition_complete':{'synchronized_wall_ms':1.,'CUDA_event_ms':.5}if i==3 else None,
                    'preparation_subcalls':[{'layer':5,'group_shape':[n,5376],'before':before,'after':subafter,
                        'synchronized_wall_ms':.5,'CUDA_event_ms':.25}]})
    return cases,controls


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});checks=[]
    def passed(name,action):action();checks.append({'name':name,'pass':True})
    def rejected(name,action):
        try:action()
        except(ValueError,KeyError):checks.append({'name':name,'pass':True});return
        raise AssertionError('Invalid synthetic contract accepted:'+name)
    preparation=r.read(HERE/'grpo31-marlin-cache-diagnostic-resume-20261008-preparation-v1.json')
    cases,controls=make_cases(preparation)
    passed('all24scalar_geometry_native_and_cache_stage_contracts',lambda:[r.case_contract(c,i,preparation,controls)for i,c in enumerate(cases)])
    for name,index,mutation in (
        ('GPUevict_mirror_must_repack_current_source',2,lambda c:c['cache_after'].update(native_repack_calls=1)),
        ('hostinput_GPUevict_hit_missing',10,lambda c:c['cache_after'].update(CPU_input_layout_hits=0)),
        ('changed_output',0,lambda c:c.update(full_output_sha256='f'*64)),
        ('changed_prepared_weights',0,lambda c:c.update(prepared_q_scales_sha256=['e'*64,'d'*64])),
        ('clone_geometry_M1',0,lambda c:c.update(input_shape=[1,1,5376])),
        ('shared_globalKV_mapping_changed',0,lambda c:c['group_stems'].__setitem__(2,'model.language_model.layers.5.self_attn.v_proj')),
        ('other_layer_transition_missing',3,lambda c:c['cache_before'].update(GPU_active_layers={'0':5})),
        ('negative_wall',0,lambda c:c['complete_forward'].update(synchronized_wall_ms=-1)),
        ('inclusive_interval_shorter_than_subcall',0,lambda c:c['complete_forward'].update(synchronized_wall_ms=.1))):
        bad=copy.deepcopy(cases[index]);mutation(bad);rejected(name,lambda bad=bad,index=index:r.case_contract(bad,index,preparation,controls))
    # Execute only unchanged cache dictionary routines selected from source AST;
    # no import of the native Torch module or tensor values.
    tree=ast.parse(Path(preparation['native_source']).read_text());names={'_current_layer','clear_native_marlin_gpu_cache'}
    nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef)and node.name in names]
    ns={'_GPU_CACHE':{0:{'layer':5,'items':{},'bytes':0}},'_CPU_CACHE':{'same_projection':'represented_prepared'},
        '_CPU_INPUT_LAYOUT_CACHE':{'same_projection':'represented_original_input_layout'},
        '_METRICS':{'CPU_prepared_bytes':130056192,'CPU_layer_evictions':0,'GPU_layer_transitions':0,'GPU_current_layer_bytes':0}}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'pinned-native-cache-dictionaries-only','exec'),ns)
    ns['_current_layer'](0,5);passed('currentGPUhit_retains_CPUmirror',lambda:r.require(bool(ns['_CPU_CACHE']),'CPUmirror cleared on existing hit'))
    ns['clear_native_marlin_gpu_cache']();ns['_current_layer'](0,5)
    passed('current_GPUevict_clears_mirror_but_not_input_layout',lambda:r.require(not ns['_CPU_CACHE']
        and ns['_METRICS']['CPU_layer_evictions']==1 and bool(ns['_CPU_INPUT_LAYOUT_CACHE']),'Current source cache lifetime differs'))
    with tempfile.TemporaryDirectory(prefix='grpo31-readout-proof-')as directory:
        temp=Path(directory);jobpath=temp/'grpo31_marlin_cache_diagnostic_resume_20261008_gpu5_v2';jobpath.mkdir()
        plan=copy.deepcopy(preparation);prep=copy.deepcopy(preparation);worker=Path(prep['worker']);native=Path(prep['native_source'])
        prep['source_sha256']={str(path):r.sha(path)for path in(worker,native)}
        prep_path=temp/'preparation.json';write(prep_path,prep)
        peer_path=temp/'root-peer.json';write(peer_path,{'status':'SOURCE_PASS','GPU_calls':0})
        peer={'path':str(peer_path),'sha256':r.sha(peer_path)}
        plan.update(dispatch_admitted=True,default_off=False,root_source_admission=peer)
        plan['source_sha256']={**prep['source_sha256'],str(peer_path):peer['sha256'],str(prep_path):r.sha(prep_path)}
        plan_path=temp/'admitted-plan-v2.json';write(plan_path,plan);plan_sha=r.sha(plan_path)
        manifest=r.read(HERE/'grpo31-marlin-cache-diagnostic-resume-20261008-manifest-v2.json')
        manifest['command']=[str(r.ROOT/'benchmarks/.venv/bin/python'),str(worker),'--run','--plan',str(plan_path),'--output','{output}']
        manifest['source_sha256']={**plan['source_sha256'],str(plan_path):plan_sha}
        manifest_path=temp/'manifest-v2.json';write(manifest_path,manifest)
        for source,digest in manifest['source_sha256'].items():
            path=jobpath/'sources'/digest;path.parent.mkdir(exist_ok=True);path.write_bytes(Path(source).read_bytes())
        actual=[value.replace('{output}',str(jobpath/'worker'))for value in manifest['command']]
        launch={'command':actual,'gpus':[5],'source_sha256':manifest['source_sha256'],'uuids':[r.UUID],
            'cores':[46,47],'environment':{'CUDA_VISIBLE_DEVICES':r.UUID}}
        receipt={'exit_code':0,'reason':'completed','timed_out':False,'wall_seconds':5.,'label':manifest['label'],'gpus':[5],'command':actual}
        proofpath=jobpath/'worker/native-control.safetensors';proofpath.parent.mkdir();proofpath.write_bytes(b'tiny-finite-parser-provider-stub')
        result={'schema':'grpo31_current_marlin_cache_diagnostic_v1','status':'CURRENT_SOURCE_CACHE_DIAGNOSTIC_COMPLETED',
            'plan_sha256':plan_sha,'worker_sha256':plan['worker_sha256'],'physical_GPU':5,'UUID':r.UUID,'GPU_capability':[12,0],
            'source_sha256':plan['source_sha256'],'diagnostic_timing':True,'all24_full_output_and_prepared_bytes_exact':True,'cases':cases,
            **{key:False for key in('full_model_loaded','policy_density_qualified','whole_cycle_measured','training_quality_qualified',
                'performance_comparison_admitted','automatic_promotion','hardware_limit_proven')},'optimizer_steps':0,'new_rollouts':0,
            'resources':{'CPU_affinity':[46,47],'torch_threads':2,'wall_seconds':4.,'peak_RSS_bytes':1000000,
                'peak_allocated_GPU_bytes':1000000,'peak_reserved_GPU_bytes':2000000},
            'control_proof':{'path':str(proofpath),'sha256':r.sha(proofpath),'tensors':controls}}
        for name,value in(('job.json',manifest),('launch.json',launch),('receipt.json',receipt),('worker/result.json',result),('worker/executed-plan.json',plan)):
            write(jobpath/name,value)
        prespec={'job':str(jobpath),'manifest':{'path':str(manifest_path),'sha256':r.sha(manifest_path)},
            'preparation':{'path':str(prep_path),'sha256':r.sha(prep_path)},'admitted_plan':{'path':str(plan_path),'sha256':plan_sha},'root_source_admission':peer}
        old_tensor,old_payload=r.retained.joint.tensor_file,r.retained.tensor_payload_hashes
        try:
            r.retained.joint.tensor_file=lambda path:({'5.qkv':{'dtype':'BF16','shape':[1,1024,20480]},'5.gate_up':{'dtype':'BF16','shape':[1,1024,43008]}},{})
            r.retained.tensor_payload_hashes=lambda path,header:{key:value['output_sha256']for key,value in controls.items()}
            passed('complete_actual_v2_fieldnames_synthetic_archive_admission',lambda:r.analyze(prespec))
            for name,mutation in(
                ('over180cost',lambda:receipt.update(wall_seconds=181.)),
                ('GPU6allocation',lambda:launch.update(gpus=[6])),
                ('changed_executed_sourceclosure',lambda:launch.update(source_sha256={})),
                ('diagnostic_promoted_to_training',lambda:result.update(training_quality_qualified=True)),
                ('missing24case',lambda:result['cases'].pop())):
                old_receipt,old_launch,old_result=copy.deepcopy(receipt),copy.deepcopy(launch),copy.deepcopy(result);mutation()
                write(jobpath/'receipt.json',receipt);write(jobpath/'launch.json',launch);write(jobpath/'worker/result.json',result)
                rejected(name,lambda:r.analyze(prespec));receipt,launch,result=old_receipt,old_launch,old_result
                write(jobpath/'receipt.json',receipt);write(jobpath/'launch.json',launch);write(jobpath/'worker/result.json',result)
        finally:r.retained.joint.tensor_file,r.retained.tensor_payload_hashes=old_tensor,old_payload
        destination=temp/'never'
        child=subprocess.run([sys.executable,r.__file__,'--plan','/missing','--output',str(destination)],capture_output=True,text=True,check=True,timeout=10)
        passed('defaultoff_no_payload_framework_GPU_output',lambda:r.require(json.loads(child.stdout)['payload_reads']==0 and not destination.exists(),'Defaultoff failed'))
    passed('stdlib_no_framework',lambda:r.require('torch'not in sys.modules and'numpy'not in sys.modules,'Framework imported'))
    resources={'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'framework_imports':[]}
    report={'schema':'grpo31_marlin_cache_readout_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'reader_sha256':r.sha(Path(r.__file__)),'proof_source_sha256':r.sha(Path(__file__)),'CPU_resources':resources,
        'actual_new_diagnostic_outputs_tensors_metrics_read':False,
        'limits':'Full scalar/source/receipt/archive admission uses physical tiny JSON+source snapshots. Large tensor header/finite/payload provider only is stubbed; unchanged retained streaming parser proofs reused. No tensor arrays/framework/GPU or future job read.'}
    output=HERE/'grpo31-marlin-cache-readout-resume-20261008-cpu-proof-v1.json'
    with output.open('x')as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'sha256':r.sha(output),'resources':resources}))


if __name__=='__main__':main()
