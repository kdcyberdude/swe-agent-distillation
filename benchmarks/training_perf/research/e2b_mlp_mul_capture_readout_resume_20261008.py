"""Default-off CPU admission of passive native MLP multiply fixtures.

Verify the original six-rank trajectory/source/runtime and all seven finite
BF16 arrays. No multiplication, model, candidate accuracy or timing is run.
"""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

from e2b_norm_capture_readout_resume_20261008 import fixture_bytes,repeated_rows,ROW_KEYS,IDENTITY
from e2b_pointer_profile_readout_v2_resume_20261008 import argument,read,require,sha

HERE=Path(__file__).resolve().parent
ARRAYS={'G','A','U','Z','gZ','gA','gU'}


def original_fork(source,patch,expected):
    require(source.count(patch['old'])==1,'Passive SFT observer seam is not unique')
    fork=source.replace(patch['old'],patch['new'],1)
    require(hashlib.sha256(fork.encode()).hexdigest()==expected,'Executed passive source fork differs')
    tree=ast.parse(fork);removed=0
    for node in ast.walk(tree):
        for field,value in ast.iter_fields(node):
            if isinstance(value,list):
                retained=[]
                for child in value:
                    if isinstance(child,ast.Expr) and isinstance(child.value,ast.Call) and isinstance(child.value.func,ast.Name) and child.value.func.id=='_e2b_mlp_mul_capture_begin':
                        removed+=1
                    else:retained.append(child)
                setattr(node,field,retained)
    require(removed==1 and ast.dump(tree,include_attributes=False)==ast.dump(ast.parse(source),include_attributes=False),
            'Original SFT AST differs beyond one passive observer statement')


def original_mlp(source):
    classes=[node for node in ast.parse(source).body if isinstance(node,ast.ClassDef) and node.name=='Gemma4TextMLP']
    require(len(classes)==1,'Original MLP class is ambiguous')
    methods=[node for node in classes[0].body if isinstance(node,ast.FunctionDef) and node.name=='forward']
    expected=ast.parse('def forward(self, x):\n    down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))\n    return down_proj\n').body[0]
    require(len(methods)==1 and ast.dump(methods[0],include_attributes=False)==ast.dump(expected,include_attributes=False),
            'Original MLP no longer has the sole unscaled A/U product consumer')


def capture_record(record,case):
    require(record['module']==case['module'] and record['shape']==case['shape']
            and record['forward_method_changed'] is False
            and record['forward_replacements']==record['gradient_replacements']==0,
            'Native MLP module or observer replacement scope differs')
    require(record['gradient_observations']=={'gZ':1,'gA':1,'gU':1},'Missing/repeated original product incoming or partial gradient')
    calls=record['module_forward_observations']
    require(set(calls)=={'activation','up','down'} and all(type(value) is int and 1<=value<=2 for value in calls.values()),
            'Initial or single checkpoint replay module coverage differs')
    product=record['product']
    require(product['grad_fn']=='MulBackward0' and product['next_functions']==['GeluBackward0','UnsafeViewBackward0']
            and product['source_single_consumer_required'] is True and product['implicit_multiply_scale']==1.,
            'Original product producer types/scaling differ')
    tensors=record['tensors']
    require(set(tensors)==ARRAYS,'Original seven tensor witnesses incomplete')
    for name,value in tensors.items():
        shape=case['shape'];stride=value['stride']
        require(value['shape']==shape and value['dtype']=='torch.bfloat16' and value['device']=='cuda:2'
                and value['requires_grad'] is (name in {'G','A','U','Z'})
                and len(stride)==len(shape) and all(type(x) is int and x>=0 for x in stride),
                'Actual represented tensor shape/dtype/gradient/stride differs: '+name)
        if name in {'G','A','U','Z'}:
            require(all(size==1 or step==math.prod(shape[index+1:]) for index,(size,step) in enumerate(zip(shape,stride))),
                    'Original projection/activation/product is not contiguous: '+name)
    return {name:(case['shape'],{'BF16'}) for name in ARRAYS}


def runtime_witnesses(path,plan,digest,job,argv):
    witnesses=[];entry=plan['capture_entry']
    for rank in range(6):
        native=read(path/f'worker/mlp-mul-capture-runtime-rank{rank}.json')
        pointer=read(path/f'worker/pointer-product-runtime-rank{rank}.json')
        compact=read(path/f'worker/compact-runtime-rank{rank}.json')
        composition=read(path/f'worker/compact-pointer-runtime-rank{rank}.json')
        require(native['schema']=='e2b_native_mlp_mul_capture_runtime_v1' and native['rank']==rank
                and native['completed'] is True and native['plan_sha256']==digest
                and native['entry_source_sha256']==job['source_sha256'][entry]
                and native['executed_source_fork_sha256']==plan['executed_source_fork_sha256']
                and native['original_MLP_forward_unchanged'] is True and native['original_norm_forward_unchanged'] is True
                and native['observer_replacements']==native['gradient_replacements']==0
                and native['hooks_removed'] is True and native['composition_loader_restored'] is True
                and native['pointer_loader_bindings']==1 and native['canonical_sft_file_preserved'] is True
                and native['diagnostic_only'] is True and native['automatic_promotion'] is False,
                'Passive native MLP runtime/source/cleanup differs')
        require(bool(native['capture']) if rank==2 else native['capture']=={} and 'fixture' not in native,
                'Native capture escaped rank2')
        require(pointer['rank']==rank and pointer['arm']=='pointer' and pointer['completed'] is True
                and pointer['plan_sha256']==digest
                and pointer['actual_original_SFT_argv']==argv
                and (pointer['QK_calls']>0 and pointer['dP_calls']>0 if rank in (2,3,4) else pointer['QK_calls']==pointer['dP_calls']==0),
                'Qualified pointer product coverage/argv/source differs')
        require(compact['rank']==rank and compact['arm']=='compact' and compact['completed'] is True
                and compact['plan_sha256']==digest
                and compact['actual_original_SFT_argv']==argv
                and (compact['backward_calls']>0 if rank in (2,3,4) else compact['backward_calls']==0),
                'Original compact backward coverage/source differs')
        require(composition['schema']=='e2b_compact_pointer_composition_runtime_v1' and composition['rank']==rank
                and composition['arm']=='compact' and composition['completed'] is True and composition['plan_sha256']==digest
                and composition['entry_source_sha256']==job['source_sha256'][plan['composition_entry']]
                and composition['original_SFT_delegations']==1
                and composition['pointer_products_enabled_in_both_arms'] is True and composition['compact_backward_enabled'] is True,
                'Canonical compact/pointer composition differs')
        witnesses.append({'native':native,'pointer':pointer,'compact':compact,'composition':composition})
    return witnesses


def analyze(path,reader_plan):
    path=Path(path).resolve()
    require(str(path)==reader_plan['capture_job'],'Wrong future native MLP capture job')
    require(reader_plan['reader_sha256']==sha(__file__),'Reader differs from prespecification')
    for name,digest in reader_plan['source_sha256'].items():require(sha(name)==digest,'Pinned CPU helper/source differs')
    for key in ('capture_preparation','capture_admitted_plan','capture_manifest','qualification_anchor'):
        require(sha(reader_plan[key])==reader_plan[key+'_sha256'],'Pinned capture/reference contract differs: '+key)
    preparation=read(reader_plan['capture_preparation']);manifest=read(reader_plan['capture_manifest'])
    job,launch,receipt=[read(path/name) for name in ('job.json','launch.json','receipt.json')]
    require(all(job[key]==value for key,value in manifest.items()) and sha(path/'job.json')==launch['job_sha256']
            and job['source_sha256']==launch['source_sha256'],'Archived manifest/job/launch differs')
    for name,digest in job['source_sha256'].items():require(sha(path/'sources'/digest)==digest,'Archived native capture source differs: '+name)
    command=job['command'];plan_path=reader_plan['capture_admitted_plan'];digest=reader_plan['capture_admitted_plan_sha256']
    require(argument(command,'nproc-per-node')=='6' and argument(command,'plan')==plan_path
            and argument(command,'output')=='{output}' and command.count('--run')==1
            and job['source_sha256'][plan_path]==digest,'Actual capture launcher/plan differs')
    actual=[item.replace('{output}',str(path/'worker')) for item in command]
    require(actual==launch['command']==receipt['command'],'Actual native capture argv differs')
    require(job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)),'Exclusive six-board capture required')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=90,'Capture failed resource/completion bound')
    plan=read(path/'sources'/digest)
    require(plan['dispatch_admitted'] is True and launch['uuids']==plan['uuids'],'Capture/device order unadmitted')
    for key,value in preparation.items():
        if key not in ('dispatch_admitted','source_sha256','hold_reason'):
            require(plan[key]==value,'Frozen native capture preparation differs: '+key)
    require(all(plan['source_sha256'].get(name)==value for name,value in preparation['source_sha256'].items())
            and job['source_sha256']==dict(plan['source_sha256'],**{plan_path:digest}),'Capture source closure differs')
    for key,value in preparation['resources'].items():require(job[key]==value,'Capture resource contract differs: '+key)
    original=(path/'sources'/plan['source_sha256'][plan['sft_worker']]).read_text()
    original_fork(original,plan['observer_patch'],plan['executed_source_fork_sha256'])
    original_mlp((path/'sources'/plan['source_sha256'][reader_plan['original_model_source']]).read_text())
    reference_path=Path(reader_plan['reference_job']);anchor=read(reader_plan['qualification_anchor'])
    exact=anchor['exact_state_evidence']['compact']
    require(exact['new_job']==str(reference_path) and exact['all42_rank_rows_loss_gradient_exact'] is True
            and exact['full100adapters_and_all6_rank400Adam_and100gradient_tensors_bytes_exact'] is True,
            'Reference lacks retained exact-trajectory/state qualification')
    require(plan['repeatability_reference_job']==str(reference_path)
            and sha(reference_path/'worker/result.json')==reader_plan['reference_result_sha256']
            and sha(reference_path/'receipt.json')==reader_plan['reference_receipt_sha256'],'Original reference binding differs')
    old_receipt=read(reference_path/'receipt.json')
    require(old_receipt['exit_code']==0 and old_receipt['reason']=='completed' and not old_receipt['timed_out']
            and not old_receipt.get('resource_violation'),'Retained reference incomplete')
    reference,result=read(reference_path/'worker/result.json'),read(path/'worker/result.json')
    repeated=repeated_rows(result,reference)
    for rank,record in enumerate(result['per_rank']):
        require(len(record['parameter_names'])==100,'Original all100 trainable parameter coverage differs')
        for repetition,row in enumerate(record['rows']):
            require(row['warmup'] is (repetition==0) and row['optimizer_step']==1
                    and row['batch_index']==0 and row['global_input_tokens']==46184 and row['global_target_tokens']==672,
                    'Original one-update/warmup objective differs')
    require(all(sum(record['rows'][repetition]['input_tokens'] for record in result['per_rank'])==46184
                and sum(record['rows'][repetition]['target_tokens'] for record in result['per_rank'])==672
                for repetition in (0,1)), 'Actual all6 token counts differ from the original capture cohort')
    argv=[str(path/'worker') if value=='{output}' else value for value in plan['sft_arguments']]
    expected={'model':'e2b','attention':'eager','softmax':'window_pointer_av_4090','assignment':'original',
              'activation-storage':'gpu','checkpoint-cache':'mlp_window_capacity','repeats':'1'}
    require(all(argument(argv,name)==value for name,value in expected.items()) and '--trajectory' in argv
            and not any(flag in argv for flag in ('--profile','--quality-inputs','--export-adapters')),'Native capture SFT schedule differs')
    witnesses=runtime_witnesses(path,plan,digest,job,argv)
    record=witnesses[2]['native']['capture'];case=plan['case']
    require(case['shape']==[1,result['per_rank'][2]['rows'][1]['input_tokens'],6144]
            and case['shape']==[1,7892,6144] and case['rank']==2 and case['update']==1,'Actual first narrow MLP geometry differs')
    expected=capture_record(record,case);fixture=path/'worker/rank2.mlp-mul.safetensors'
    require(0<fixture.stat().st_size<=plan['capture_scope']['maximum_fixture_bytes']<=1<<30,'Unbounded native MLP fixture')
    require(witnesses[2]['native']['fixture']['path']==str(fixture),'Native fixture path differs')
    retained=fixture_bytes(fixture,expected)
    require(retained['file_sha256']==witnesses[2]['native']['fixture']['sha256']
            and sum(math.prod(item['shape'])*2 for item in retained['tensors'].values())==plan['capture_scope']['logical_BF16_fixture_bytes'],
            'Retained original fixture hash/bytes differ')
    return {'schema':'e2b_native_mlp_mul_capture_readout_v1','status':'NATIVE_MLP_MUL_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED',
        'created_utc':datetime.now(timezone.utc).isoformat(),'capture':str(path),
        'case':{**case,'original_tensor_metadata':record['tensors']},'capture_record':record,
        'fixture':{'path':str(fixture),**retained},'same_implementation_repeatability':repeated,'runtime_witnesses':witnesses,
        'eligible_for_paired_mul_operation':True,'candidate_arithmetic_qualified':False,'training_qualified':False,
        'performance_evidence':False,'quality_evidence':False,'automatic_promotion':False,
        'capture_wall_seconds':receipt['wall_seconds'],'capture_budget_seconds':90,'source_snapshot_count':len(job['source_sha256']),
        'evidence_sha256':{str(file):sha(file) for file in (Path(__file__),path/'job.json',path/'launch.json',path/'receipt.json',
            path/'worker/result.json',reference_path/'worker/result.json',reference_path/'receipt.json')},
        'limits':['Finite represented BF16 fixtures and unchanged trajectory only; no CPU/native/candidate multiply recomputation.',
            'Original producer edge and one-observation witnesses plus pinned sole-consumer source bind the product gradients.',
            'Inherited composition original_SFT_source_forks=0 and pointer dense-backward text describe their own wrappers; passive fork and compact witness above are authoritative.',
            'Native Norm control capture is representative; later exact training confirmation must use root current Norm-selected baseline.',
            'Original compact strict dQ failure, original44 quality inconclusive and physics-limit false remain unchanged.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path);parser.add_argument('--job',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:
        print(json.dumps({'status':'prepared_only','Torch_imports':0,'GPU_calls':0,'tensor_payload_reads':0,'automatic_promotion':False}));return
    require(args.plan and args.job and args.output,'Declare sealed reader plan, future capture and exclusive output')
    plan=read(args.plan);require(plan['dispatch_admitted'] is True,'Native MLP capture CPU readout is preparation-only')
    os.environ['CUDA_VISIBLE_DEVICES']='';os.sched_setaffinity(0,set(plan['CPU_affinity']))
    began,stop=time.monotonic(),threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic()-began>110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*1024**3:os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    result=analyze(args.job,plan);stop.set();watcher.join(timeout=1)
    result['reader_plan_sha256']=sha(args.plan)
    result['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'RAM_cap_GiB':2,'worker_timeout_seconds':110,
        'Torch_imports':0,'GPU_calls':0,'models_loaded':0}
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':result['status'],'output':str(args.output),'CPU_resources':result['CPU_resources']}))


if __name__=='__main__':main()
