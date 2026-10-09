"""Tiny stdlib capture admission proof; no actual capture arrays/results read."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
SOURCE=HERE/'e2b_mlp_mul_capture_readout_resume_20261008.py'
spec=importlib.util.spec_from_file_location('_mlp_mul_readout_CPU',SOURCE)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
began=time.monotonic();checks=[]


def check(name,value):
    if not value:raise AssertionError(name)
    checks.append(name)


def rejected(name,function):
    try:function()
    except (ValueError,KeyError,IndexError):checks.append(name);return
    raise AssertionError(name+' did not reject')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def encoded(header,payload):
    raw=json.dumps(header,separators=(',',':')).encode()
    return struct.pack('<Q',len(raw))+raw+payload


with tempfile.TemporaryDirectory(prefix='e2b_mlp_mul_readout_CPU_') as temporary:
    root=Path(temporary);tiny=root/'tiny.safetensors'
    words=[0,0x8000,0x0001,0x3f80,0xbf80,0x7f7f]
    payload=struct.pack('<6H',*words)*7
    header={name:{'dtype':'BF16','shape':[1,2,3],'data_offsets':[index*12,(index+1)*12]}
            for index,name in enumerate(sorted(r.ARRAYS))}
    expected={name:([1,2,3],{'BF16'}) for name in r.ARRAYS}
    tiny.write_bytes(encoded(header,payload));finite=r.fixture_bytes(tiny,expected)
    check('all7 BF16 finite signedzero subnormal maxnormal and exact payload hashes',len(finite['tensors'])==7
          and all(value['finite'] and value['payload_sha256']==hashlib.sha256(payload[:12]).hexdigest() for value in finite['tensors'].values()))
    for name,value in [('positive_inf',0x7f80),('negative_inf',0xff80),('NaN',0x7fc1)]:
        tiny.write_bytes(encoded(header,struct.pack('<H',value)+payload[2:]));rejected(name,lambda:r.fixture_bytes(tiny,expected))
    for name,mutation in [('missing_partial',lambda h:h.pop('gU')),('extra_tensor',lambda h:h.update(extra=h['G'])),
            ('wrong_dtype',lambda h:h['G'].update(dtype='F32')),('wrong_shape',lambda h:h['A'].update(shape=[2,1,3])),
            ('overlap',lambda h:h['U'].update(data_offsets=[0,12])),('gap',lambda h:h['U'].update(data_offsets=[13,25]))]:
        changed=copy.deepcopy(header);mutation(changed);tiny.write_bytes(encoded(changed,payload))
        rejected(name,lambda:r.fixture_bytes(tiny,expected))
    for name,value in [('truncated_prefix',b'ab'),('truncated_payload',encoded(header,payload[:-2])),
            ('trailing',encoded(header,payload)+b'xx'),('huge_header',struct.pack('<Q',(1<<20)+1))]:
        tiny.write_bytes(value);rejected(name,lambda:r.fixture_bytes(tiny,expected))
    case={'module':'module.text_model.layers.0.mlp','shape':[1,7892,6144],'rank':2,'update':1}
    record={'module':case['module'],'shape':case['shape'],'forward_method_changed':False,'forward_replacements':0,
        'gradient_replacements':0,'gradient_observations':{'gZ':1,'gA':1,'gU':1},
        'module_forward_observations':{'activation':2,'up':2,'down':2},
        'product':{'grad_fn':'MulBackward0','next_functions':['GeluBackward0','UnsafeViewBackward0'],
                   'source_single_consumer_required':True,'implicit_multiply_scale':1.},
        'tensors':{name:{'shape':case['shape'],'stride':[7892*6144,6144,1],'dtype':'torch.bfloat16',
            'device':'cuda:2','requires_grad':name in {'G','A','U','Z'}} for name in r.ARRAYS}}
    check('original producer + three initial gradients + seven actual metadata witnesses',set(r.capture_record(record,case))==r.ARRAYS)
    for name,mutate in [('repeated_gradient',lambda x:x['gradient_observations'].update(gA=2)),
            ('repeated_replay',lambda x:x['module_forward_observations'].update(activation=3)),
            ('wrong_edge_type',lambda x:x['product'].update(next_functions=['MmBackward0','UnsafeViewBackward0'])),
            ('scaled_product',lambda x:x['product'].update(implicit_multiply_scale=2.)),
            ('changed_forward',lambda x:x.update(forward_method_changed=True)),
            ('wrong_device',lambda x:x['tensors']['gZ'].update(device='cuda:1')),
            ('wrong_BF16',lambda x:x['tensors']['A'].update(dtype='torch.float32')),
            ('wrong_stride',lambda x:x['tensors']['A'].update(stride=[7892*6144,1,7892]))]:
        changed=copy.deepcopy(record);mutate(changed);rejected(name,lambda:r.capture_record(changed,case))
    jobpath=root/'job';worker=jobpath/'worker';worker.mkdir(parents=True)
    original='def main():\n    for repetition in (0, 1):\n        with profile as prof, observation if repetition == 0 else nullcontext():\n            pass\n'
    patch={'old':'        with profile as prof, observation if repetition == 0 else nullcontext():\n',
        'new':'        _e2b_mlp_mul_capture_begin(policy, repetition, args)\n        with profile as prof, observation if repetition == 0 else nullcontext():\n'}
    forksha=hashlib.sha256(original.replace(patch['old'],patch['new'],1).encode()).hexdigest()
    r.original_fork(original,patch,forksha);check('exact passive fork and reverse AST',True)
    rejected('nonobserver source mutation',lambda:r.original_fork(original,{'old':patch['old'],'new':patch['new'].replace('with profile','with changed_profile')},forksha))
    mlp='class Gemma4TextMLP:\n    def forward(self, x):\n        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))\n        return down_proj\n'
    r.original_mlp(mlp);check('pinned original sole-consumer MLP source',True)
    rejected('extra product consumer',lambda:r.original_mlp(mlp.replace('return down_proj','return down_proj * 2')))
    planpath=root/'capture-admitted.json';preppath=root/'capture-prep.json';manifestpath=root/'manifest.json';anchorpath=root/'anchor.json'
    ref=root/'reference';(ref/'worker').mkdir(parents=True)
    plan={'dispatch_admitted':True,'hold_reason':None,'uuids':[f'GPU-{i}' for i in range(6)],'case':case,
        'capture_entry':str(root/'capture.py'),'pointer_wrapper':str(root/'pointer.py'),'compact_wrapper':str(root/'compact.py'),
        'composition_entry':str(root/'composition.py'),'sft_worker':str(root/'sft.py'),'observer_patch':patch,
        'executed_source_fork_sha256':forksha,'repeatability_reference_job':str(ref),
        'resources':{'cpu_threads':26,'worker_threads':4,'max_ram_gib':208,'timeout_seconds':90,
                     'max_gpu_memory_mib':{str(i):30000 for i in range(6)}},
        'capture_scope':{'maximum_fixture_bytes':1<<30,'logical_BF16_fixture_bytes':7*2*7892*6144},
        'sft_arguments':['--model','e2b','--output','{output}','--attention','eager','--softmax','window_pointer_av_4090',
            '--assignment','original','--activation-storage','gpu','--checkpoint-cache','mlp_window_capacity','--repeats','1','--trajectory']}
    sources={plan['sft_worker']:original,str(root/'model.py'):mlp,
        **{plan[key]:'synthetic '+key for key in ('capture_entry','pointer_wrapper','compact_wrapper','composition_entry')}}
    plan['source_sha256']={name:hashlib.sha256(value.encode()).hexdigest() for name,value in sources.items()}
    prep=copy.deepcopy(plan);prep.update(dispatch_admitted=False,hold_reason='held');write(preppath,prep);write(planpath,plan)
    digest=r.sha(planpath);archives=jobpath/'sources';archives.mkdir()
    for name,value in sources.items():(archives/plan['source_sha256'][name]).write_text(value)
    (archives/digest).write_bytes(planpath.read_bytes())
    job={'label':'synthetic_native_mul','gpus':list(range(6)),**plan['resources'],
        'command':['torchrun','--nproc-per-node=6','--',plan['capture_entry'],'--run','--plan',str(planpath),'--output','{output}'],
        'source_sha256':{**plan['source_sha256'],str(planpath):digest}}
    write(manifestpath,job);write(jobpath/'job.json',job)
    actual=[item.replace('{output}',str(worker)) for item in job['command']]
    launch={'command':actual,'gpus':list(range(6)),'uuids':plan['uuids'],'job_sha256':r.sha(jobpath/'job.json'),'source_sha256':job['source_sha256']}
    receipt={'command':actual,'gpus':list(range(6)),'exit_code':0,'reason':'completed','timed_out':False,'wall_seconds':5.}
    write(jobpath/'launch.json',launch);write(jobpath/'receipt.json',receipt)
    result={name:'same_'+name for name in r.IDENTITY};result.update(world_size=6,campaign_mutations=0,per_rank=[])
    counts=[7660,7660,7892,7660,7660,7652]
    for rank in range(6):
        rows=[]
        for repetition in (0,1):
            row={name:0 for name in r.ROW_KEYS};row.update(repetition=repetition,warmup=repetition==0,profiled=False,
                global_loss_contribution=rank/6,gradient_sha256=f'{rank:064x}',adapter_grad_norm=1.,optimizer_step=1,
                input_tokens=counts[rank],target_tokens=112,batch_index=0,batch_sha256=f'{rank+1:064x}',global_input_tokens=46184,global_target_tokens=672)
            rows.append(row)
        result['per_rank'].append({'rank':rank,'initial_adapter_sha256':'same','parameter_names':[f'lora{i}' for i in range(100)],'rows':rows})
    write(ref/'worker/result.json',result);write(worker/'result.json',result);write(ref/'receipt.json',receipt)
    write(anchorpath,{'exact_state_evidence':{'compact':{'new_job':str(ref),'all42_rank_rows_loss_gradient_exact':True,
          'full100adapters_and_all6_rank400Adam_and100gradient_tensors_bytes_exact':True}}})
    argv=[str(worker) if item=='{output}' else item for item in plan['sft_arguments']]
    for rank in range(6):
        native={'schema':'e2b_native_mlp_mul_capture_runtime_v1','rank':rank,'completed':True,'plan_sha256':digest,
            'entry_source_sha256':plan['source_sha256'][plan['capture_entry']],'executed_source_fork_sha256':forksha,
            'original_MLP_forward_unchanged':True,'original_norm_forward_unchanged':True,'observer_replacements':0,
            'gradient_replacements':0,'hooks_removed':True,'composition_loader_restored':True,'pointer_loader_bindings':1,
            'canonical_sft_file_preserved':True,'diagnostic_only':True,'automatic_promotion':False,'capture':record if rank==2 else {}}
        if rank==2:
            fixture=worker/'rank2.mlp-mul.safetensors';fixture.write_bytes(b'x')
            native['fixture']={'path':str(fixture),'sha256':r.sha(fixture)}
        write(worker/f'mlp-mul-capture-runtime-rank{rank}.json',native)
        base={'rank':rank,'completed':True,'plan_sha256':digest,'actual_original_SFT_argv':argv}
        write(worker/f'pointer-product-runtime-rank{rank}.json',{**base,'arm':'pointer','QK_calls':1 if rank in (2,3,4) else 0,'dP_calls':1 if rank in (2,3,4) else 0})
        write(worker/f'compact-runtime-rank{rank}.json',{**base,'arm':'compact','backward_calls':1 if rank in (2,3,4) else 0})
        write(worker/f'compact-pointer-runtime-rank{rank}.json',{'schema':'e2b_compact_pointer_composition_runtime_v1',
            **base,'arm':'compact','entry_source_sha256':plan['source_sha256'][plan['composition_entry']],
            'original_SFT_delegations':1,'pointer_products_enabled_in_both_arms':True,'compact_backward_enabled':True})
    reader_plan={'capture_job':str(jobpath),'reader_sha256':r.sha(SOURCE),'source_sha256':{},'capture_preparation':str(preppath),
        'capture_admitted_plan':str(planpath),'capture_manifest':str(manifestpath),'qualification_anchor':str(anchorpath),
        'original_model_source':str(root/'model.py'),'reference_job':str(ref),
        'reference_result_sha256':r.sha(ref/'worker/result.json'),'reference_receipt_sha256':r.sha(ref/'receipt.json')}
    for key in ('capture_preparation','capture_admitted_plan','capture_manifest','qualification_anchor'):reader_plan[key+'_sha256']=r.sha(reader_plan[key])
    original_parser=r.fixture_bytes
    # Seven real large payloads are replaced only in synthetic whole-job tests;
    # the real finite parser is separately exercised on all seven tiny arrays.
    r.fixture_bytes=lambda file,expected:{'file_sha256':r.sha(file),'header_sha256':'synthetic','bytes':1,
        'tensors':{name:{'shape':case['shape'],'dtype':'BF16','finite':True} for name in r.ARRAYS}}
    try:
        admitted=r.analyze(jobpath,reader_plan)
        check('complete synthetic archive/runtime/trajectory admission',admitted['eligible_for_paired_mul_operation'] and not admitted['candidate_arithmetic_qualified'])
        for name,file,mutate in [('budget',jobpath/'receipt.json',lambda x:x.update(wall_seconds=90.01)),
                ('exit',jobpath/'receipt.json',lambda x:x.update(exit_code=1)),
                ('GPUorder',jobpath/'launch.json',lambda x:x.update(uuids=list(reversed(x['uuids'])))),
                ('realargv',jobpath/'receipt.json',lambda x:x.update(command=['different'])),
                ('loss',worker/'result.json',lambda x:x['per_rank'][3]['rows'][1].update(global_loss_contribution=99.)),
                ('gradient',worker/'result.json',lambda x:x['per_rank'][4]['rows'][1].update(gradient_sha256='different')),
                ('optimizer',worker/'result.json',lambda x:x['per_rank'][1]['rows'][1].update(optimizer_step=2)),
                ('initial',worker/'result.json',lambda x:x['per_rank'][0].update(initial_adapter_sha256='different')),
                ('hookcleanup',worker/'mlp-mul-capture-runtime-rank2.json',lambda x:x.update(hooks_removed=False)),
                ('pointercoverage',worker/'pointer-product-runtime-rank3.json',lambda x:x.update(dP_calls=0)),
                ('compactcoverage',worker/'compact-runtime-rank4.json',lambda x:x.update(backward_calls=0)),
                ('outsidecapture',worker/'mlp-mul-capture-runtime-rank0.json',lambda x:x.update(capture=record))]:
            original_value=json.loads(file.read_text());changed=copy.deepcopy(original_value);mutate(changed);write(file,changed)
            rejected('full admission rejects '+name,lambda:r.analyze(jobpath,reader_plan));write(file,original_value)
        archive=archives/plan['source_sha256'][plan['sft_worker']];prior=archive.read_bytes();archive.write_bytes(b'changed')
        rejected('full admission rejects archived source corruption',lambda:r.analyze(jobpath,reader_plan));archive.write_bytes(prior)
    finally:r.fixture_bytes=original_parser
    proc=subprocess.run([sys.executable,str(SOURCE)],capture_output=True,text=True,check=True)
    check('defaultoff zero framework/GPU/payload reads',json.loads(proc.stdout)['tensor_payload_reads']==0)
    denied=root/'denied.json';write(denied,{'dispatch_admitted':False});destination=root/'never.json'
    proc=subprocess.run([sys.executable,str(SOURCE),'--run','--plan',str(denied),'--job',str(root/'absent'),'--output',str(destination)],capture_output=True,text=True)
    check('held reader rejects before absent job/payload/output',proc.returncode!=0 and 'preparation-only' in proc.stderr and not destination.exists())
check('no Torch/framework/model import',not any(name=='torch' or name.startswith(('torch.','safetensors','transformers')) for name in sys.modules))
proof={'schema':'e2b_native_mlp_mul_capture_readout_CPU_proof_v1','status':'PASS','reader_sha256':r.sha(SOURCE),
    'proof_source_sha256':r.sha(__file__),'checks':checks,'check_count':len(checks),'actual_capture_outputs_read':False,
    'synthetic_full_job_fixture_payload_stubbed':True,'scope':'Tiny seven-array finite parser + complete synthetic source/launch/runtime/trajectory admission. No actual capture errors, arrays, model or framework.',
    'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'RAM_cap_GiB':2,'worker_timeout_seconds':110,'GPU_calls':0,'Torch_imports':0}}
with (HERE/'e2b-mlp-mul-capture-readout-resume-20261008-cpu-proof-v1.json').open('x') as stream:json.dump(proof,stream,indent=2,allow_nan=False);stream.write('\n')
print(json.dumps({'status':'PASS','checks':len(checks),'CPU_resources':proof['CPU_resources']}))
