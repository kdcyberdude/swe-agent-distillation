"""Default-off full-byte first-order GELU/product readout; no framework calls."""
import argparse
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import resource
import signal
import struct
import sys
import time
from e2b_gelu_product_readout_v2_resume_20261008 import ir_boundary

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKER = HERE/'e2b_gelu_product_autograd_operation_resume_20261008.py'
WORKER_SHA = 'cc38286935cdd5d509e0496cfba670301558e39221e6eb6cb0961a5650467167'
CASES = [('captured_narrow',7892,1),('retained_prefix_narrow',1024,1),('duplicated_prefix_wide',1024,2)]
UUIDS = ['GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c']
OUTPUTS = {'native.A','native.Z','native.gG','native.gU','candidate.Z','candidate.gG','candidate.gU',
    'represented.A','represented.Z','represented.gU'}
ORIGINAL = {'G','A','U','Z','gZ','gA','gU'}
NONFINITE = re.compile(rb'(?=([\x80-\xff][\x7f\xff]))')


def require(condition,message):
    if not condition: raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):digest.update(chunk)
    return digest.hexdigest()


def unique(pairs):
    require(len(set(n for n,_ in pairs))==len(pairs),'Duplicate JSON key')
    return dict(pairs)


def read(path):
    return json.loads(Path(path).read_text(),object_pairs_hook=unique)


def count_nonfinite(chunk):
    require(len(chunk)%2==0,'BF16 scan must use complete aligned words')
    return sum(match.start()%2==0 for match in NONFINITE.finditer(chunk))


def scan(path,names,shape,selected=None):
    selected=set(names) if selected is None else set(selected)
    with Path(path).open('rb') as stream:
        prefix=stream.read(8);require(len(prefix)==8,'Incomplete safetensors prefix')
        size=struct.unpack('<Q',prefix)[0];require(0<size<=1<<20,'Bounded header required')
        raw=stream.read(size);require(len(raw)==size,'Incomplete safetensors header')
        entries=json.loads(raw,object_pairs_hook=unique);require(set(entries)==set(names),'Tensor coverage differs')
        base=8+size;cursor=0;answer={}
        for left,right,name in sorted((e['data_offsets'][0],e['data_offsets'][1],n) for n,e in entries.items()):
            e=entries[name]
            require(set(e)=={'dtype','shape','data_offsets'} and e['dtype']=='BF16' and e['shape']==shape
                and type(left) is type(right) is int and left==cursor and right-left==2*math.prod(shape),'BF16 shape/extent coverage differs')
            cursor=right
            if name not in selected:continue
            stream.seek(base+left);remaining=right-left;digest=hashlib.sha256();nonfinite=0
            while remaining:
                chunk=stream.read(min(1<<20,remaining));require(chunk,'Truncated tensor payload')
                digest.update(chunk);nonfinite+=count_nonfinite(chunk);remaining-=len(chunk)
            answer[name]={**e,'elements':math.prod(shape),'payload_sha256':digest.hexdigest(),'finite':nonfinite==0,
                'nonfinite_elements':nonfinite}
        require(Path(path).stat().st_size==base+cursor,'Trailing or missing tensor bytes')
    return {'path':str(path),'header_sha256':hashlib.sha256(raw).hexdigest(),'bytes':base+cursor,'base':base,'tensors':answer}


def logical_digest(path,base,entry,tokens,repeat_width):
    """Original .repeat(1,1,width) duplicates each row's feature block."""
    require(entry['shape'][0]==1 and 0<tokens<=entry['shape'][1] and repeat_width in (1,2),'Logical prefix geometry differs')
    row_bytes=2*entry['shape'][2];start=base+entry['data_offsets'][0];digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        with mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as mapped:
            for row in range(tokens):
                block=mapped[start+row*row_bytes:start+(row+1)*row_bytes]
                require(len(block)==row_bytes,'Original row truncated')
                for _ in range(repeat_width):digest.update(block)
    return digest.hexdigest()


def byte_matches(hashes,represented):
    return ({n:hashes['native.'+n]==hashes['candidate.'+n] for n in ('Z','gG','gU')},
        {n:hashes['native.'+n]==hashes['represented.'+n]==represented[n] for n in ('A','Z','gU')})


def admit(plan):
    binding=plan['operation'];require(binding is not None,'Actual root operation binding required')
    require(binding['preparation']==plan['operation_preparation'],'Original prospective operation preparation differs')
    job=Path(binding['job']).resolve();worker=job/'worker'
    for n in ('manifest','admitted_plan','preparation'):
        require(sha(binding[n]['path'])==binding[n]['sha256'],'Operation launch pin changed')
    manifest,launch,receipt=[read(job/n) for n in ('job.json','launch.json','receipt.json')]
    require(manifest==read(binding['manifest']['path']) and sha(job/'job.json')==binding['manifest']['sha256']==launch['job_sha256']
        and manifest['label']==job.name==receipt['label']==plan['expected_job_label'],'Actual operation manifest/label differs')
    command=manifest['command'];entry=str(WORKER)
    require(command==[str(ROOT/'benchmarks/.venv/bin/python'),entry,'--plan',binding['admitted_plan']['path'],'--output','{output}','--run'],
        'Exact operation seven-argv contract differs')
    actual=[n.replace('{output}',str(worker)) for n in command]
    require(actual==launch['command']==receipt['command'] and manifest['source_sha256']==launch['source_sha256']
        and manifest['decision']==launch['decision']==receipt['decision'],'Executed argv/source/decision differs')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True and manifest['environment']=={}
        and manifest['gpus']==launch['gpus']==receipt['gpus']==[1,4] and launch['uuids']==UUIDS
        and launch['environment']['CUDA_VISIBLE_DEVICES']==','.join(UUIDS)
        and len(launch['cores'])==len(set(launch['cores']))==1,'GPU/CPU/env allocation differs')
    require(manifest['cpu_threads']==manifest['worker_threads']==1 and manifest['max_ram_gib']==8
        and manifest['timeout_seconds']==180 and manifest['max_gpu_memory_mib']=={'1':4096,'4':4096},'Resource limits differ')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=180,'Operation receipt/cost failed')
    for digest in set(manifest['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Archived source changed')
    prep=read(binding['preparation']['path']);digest=binding['admitted_plan']['sha256']
    require(manifest['source_sha256'][binding['admitted_plan']['path']]==digest,'Archived operation plan differs')
    executed=read(job/'sources'/digest)
    require(executed['schema']=='e2b_gelu_product_autograd_operation_plan_v1' and executed['dispatch_admitted'] is True
        and executed['default_off'] is False and prep['dispatch_admitted'] is False and prep['default_off'] is True,
        'Operation root admission missing')
    for n,v in prep.items():
        if n not in ('dispatch_admitted','default_off','source_sha256','admitted_plan_path'):
            require(executed[n]==v,'Protected operation preparation changed: '+n)
    extras={n:v for n,v in executed.items() if n not in prep}
    require(extras==binding['root_metadata'] and executed['admitted_plan_path']==binding['admitted_plan']['path']
        and all(executed['source_sha256'].get(n)==v for n,v in prep['source_sha256'].items())
        and manifest['source_sha256']=={**executed['source_sha256'],binding['admitted_plan']['path']:digest},'Exact root/source closure differs')
    require(executed['source_sha256'][entry]==WORKER_SHA and executed['cases']==[list(c) for c in CASES]
        and executed['capabilities']=={'1':[12,0],'4':[8,9]} and executed['budget']=={'CPU_threads':1,'host_RAM_GiB':8,
            'GPU_NVML_added_GiB':4,'GPU_allocator_GiB':3.5,'worker_seconds':170,'external_seconds':180},'Frozen worker/domain/budget differs')
    require(executed['UUIDs']==UUIDS and executed['current_boot']==launch['boot_id']
        and executed['kernel_sha256']=='8cf2edff3f9f5a0d60e5b9339a56d31520d053f6c4d8fd3cdad4dce14759b66c'
        and executed['autograd_candidate_sha256']=='fd64a0ee80230cd05e1e7f2bf22a6d42e64de3640357e39eb310383731baf30d'
        and executed['source_sha256'][executed['kernel']]==executed['kernel_sha256']
        and executed['source_sha256'][executed['autograd_candidate']]==executed['autograd_candidate_sha256'],
        'Original kernel/native-autograd or graphics boot epoch differs')
    require(read(worker/'executed-plan.json')==executed,'Worker executed plan differs')
    runtime=read(worker/'autograd-operation.json')
    require(runtime['schema']=='e2b_gelu_product_autograd_operation_result_v1' and runtime['status']=='COMPLETED_FULL_LOCAL_VJP_BYTE_SCREEN'
        and runtime['plan_sha256']==digest and runtime['worker_sha256']==WORKER_SHA
        and runtime['CPU_affinity']==launch['cores'] and 0<runtime['wall_seconds']<=170 and 0<runtime['peak_RSS_bytes']<=8*2**30,
        'Actual source/CPU/runtime/cost differs')
    require(len(runtime['inherited_leases'])==len(set(runtime['inherited_leases']))==3
        and all(type(n) is int and n>=3 for n in runtime['inherited_leases']),'Three source-bound lease descriptors required')
    require(all(runtime[n] is False for n in ('higher_order_autograd_qualified','actual_wide_model_inputs_captured',
        'native_backward_arithmetic_changed','performance_qualified','training_quality_qualified','automatic_promotion')),'Operation scope claim changed')
    require([(s['physical_GPU'],s['case'],s['tokens'],s['repeat_width']) for s in runtime['stages']]
        ==[(gpu,*c) for gpu in (1,4) for c in CASES],'Sequential architecture/case coverage differs')
    return job,executed,runtime,receipt


def artifacts(worker):
    cache=worker/'triton-cache';require(cache.is_dir() and not any(p.is_symlink() for p in cache.rglob('*')),'Fresh nonsymlink JIT artifacts required')
    inventory={str(p.relative_to(worker)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(cache.rglob('*')) if p.is_file()}
    require(inventory and all(x['bytes']<=64*2**20 for x in inventory.values()),'Compiled inventory empty/unbounded')
    compiled={};targets=set()
    for n,v in inventory.items():
        if n.endswith('.ptx'):
            target=re.findall(r'\.target\s+(sm_[A-Za-z0-9]+)',(worker/n).read_text());require(len(target)==1 and target[0] in ('sm_120a','sm_89'),'Actual PTX target differs')
            targets.update(target);compiled[n]={'target':target[0],'sha256':v['sha256'],'final_native_instruction_identity_proven':False}
        if n.endswith('.ttir'):compiled[n]={'sha256':v['sha256'],'BF16_activation_product_boundary':ir_boundary((worker/n).read_text())}
    require(targets=={'sm_120a','sm_89'} and any(n.endswith('.ttir') for n in compiled)
        and any(n.endswith('.cubin') for n in inventory),'Both architectures compiled TTIR/PTX/cubin evidence required')
    return {'files':inventory,'independent_boundary_and_target_diagnostics':compiled,'worker_inventory_exported':False}


def analyze(plan):
    job,executed,runtime,receipt=admit(plan);worker=job/'worker';capture_pin=executed['capture_admission']
    require(sha(capture_pin['path'])==capture_pin['sha256'],'Retained capture admission changed');capture=read(capture_pin['path'])
    require(capture['schema']=='e2b_native_mlp_mul_capture_readout_v1' and capture['status']=='NATIVE_MLP_MUL_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
        and capture['eligible_for_paired_mul_operation'] is True,'Original capture unadmitted')
    fixture=executed['fixture'];require(sha(fixture['path'])==fixture['sha256']==capture['fixture']['file_sha256'],'Original six-input fixture changed')
    original=scan(fixture['path'],ORIGINAL,[1,7892,6144],{'G','U','gZ','A','Z','gU'})
    require(original['header_sha256']==fixture['header_sha256']==capture['fixture']['header_sha256']
        and original['bytes']==capture['fixture']['bytes'],'Original fixture extents/header differ')
    for n,v in original['tensors'].items():require(v['finite'] and v['payload_sha256']==capture['fixture']['tensors'][n]['payload_sha256'],'Original represented operand changed')
    require(plan['retained_forward_admissions']==executed['accuracy_admissions'] and set(plan['retained_forward_admissions'])=={'1','4'},
        'Both immutable architecture forward prerequisites required')
    for pin in plan['retained_forward_admissions'].values():
        require(sha(pin['path'])==pin['sha256'],'Retained architecture forward admission changed')
        previous=read(pin['path']);require(previous['all_required_operation_checks_pass'] is True
            and previous['autograd_qualified'] is False and previous['automatic_promotion'] is False,'Prior forward-only scope differs')
    jit=artifacts(worker);stages=[]
    for s in runtime['stages']:
        physical=s['physical_GPU'];shape=[1,s['tokens'],6144*s['repeat_width']]
        require(s['UUID']==UUIDS[(1,4).index(physical)] and s['capability']==executed['capabilities'][str(physical)]
            and s['shape']==shape and 0<s['peak_allocator_reserved_bytes']<=3.5*2**30
            and s['input_grad_buffers_unchanged'] is True and s['finite'] is True,'Actual architecture/shape/allocator/local-grad witness differs')
        proof=worker/f"GPU{physical}-{s['case']}.safetensors"
        require(s['proof']==str(proof) and sha(proof)==s['proof_sha256'],'Actual full proof pin differs')
        output=scan(proof,OUTPUTS,shape)
        require(set(s['tensor_hashes'])==OUTPUTS and all(v['finite'] and v['payload_sha256']==s['tensor_hashes'][n]
            for n,v in output['tensors'].items()),'Full output bytes/finite witness differs')
        hashes={n:v['payload_sha256'] for n,v in output['tensors'].items()}
        represented={n:logical_digest(fixture['path'],original['base'],original['tensors'][n],s['tokens'],s['repeat_width']) for n in ('A','Z','gU')}
        full,captured=byte_matches(hashes,represented)
        require(full==s['full_byte_matches'] and all(full.values()) and captured==s['captured_native_matches']
            and all(captured.values()),'Independent whole-output native/candidate/captured comparison failed')
        stages.append({'physical_GPU':physical,'UUID':s['UUID'],'capability':s['capability'],'case':s['case'],'shape':shape,
            'independently_assessed_elements_per_output':math.prod(shape),'native_candidate_full_bytes':full,
            'native_represented_original_fixture_bytes':captured,'all_ten_outputs_finite':True,'proof':output,
            'actual_wide_inputs':False,'synthetic_wide_feature_duplication':s['repeat_width']==2})
    return {'schema':'e2b_gelu_product_autograd_independent_readout_v1','status':'FULL_FIRST_ORDER_LOCAL_VJP_BYTES_EXACT_RETAINED_CASES',
        'all_required_operation_checks_pass':True,'both_architectures_all_required_gates_pass':True,'stages':stages,'fixture':original,
        'compiled_evidence':jit,'first_order_autograd_qualified_for_declared_cases_only':True,'higher_order_autograd_qualified':False,
        'actual_wide_model_inputs_captured':False,'performance_qualified':False,'training_quality_qualified':False,'automatic_promotion':False,
        'source_runtime_limits':['Worker source asserts Torch commit/threads1+interop1 and unchanged native GELU backward. No independent runtime fields for these settings or precision flag snapshots are exported.',
            'Three actual descriptor numbers are retained; lease path/flock identity is source-bound to inherited_leases, without fabricated runtime FD-to-path mapping.',
            'All6 source inputs are fixture-hash and construction-source bound; only represented A/Z/gU are serialized for independent prefix/feature-duplication comparison.',
            'Fresh compiled files and BF16 activation dependency are independently hashed/reviewed; worker supplied no JIT inventory or final native instruction-identity proof.',
            'No actual wide-input, higher-order-autograd, end-to-end state/performance, heldout quality or automatic promotion qualification.'],
        'evidence':{'job':str(job),'GPU_wall_seconds':receipt['wall_seconds'],'operation_plan_sha256':runtime['plan_sha256'],'reader_sha256':sha(__file__)}}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:print(json.dumps({'dispatch_admitted':False,'Torch_imported':'torch' in sys.modules,'tensor_payload_reads':0,'GPU_calls':0}));return
    require(args.plan and args.output and not args.output.exists() and len(os.sched_getaffinity(0))==2,'Two inherited cores/fresh output/admission required')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('AutogradCPU120s')));signal.alarm(120)
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));plan=read(args.plan)
    require(plan['schema']=='e2b_gelu_product_autograd_CPU_readout_plan_v1' and plan['dispatch_admitted'] is True
        and plan['reader_sha256']==sha(__file__),'Frozen CPU root admission required')
    for n,v in plan['source_sha256'].items():require(sha(n)==v,'CPU reader/helper source changed')
    report=analyze(plan);cost={'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'GPU_calls':0,'framework_imports':0}
    require(cost['wall_seconds']<=120 and cost['peak_RSS_bytes']<=2*2**30 and all(n not in sys.modules for n in ('torch','triton','numpy')),'CPU resource/framework bound failed')
    report['CPU_resources']=cost
    with args.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    signal.alarm(0);print(json.dumps({'status':report['status'],'all_required_operation_checks_pass':True,'CPU_resources':cost}))


if __name__=='__main__':main()
