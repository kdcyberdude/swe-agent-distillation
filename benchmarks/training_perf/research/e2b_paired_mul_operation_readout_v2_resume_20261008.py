"""Default-off independent full-byte native/paired MLP multiply admission.

CPU streams retained original partials and all four outputs on each architecture;
no framework, model, multiplication, timing or training runs here.
"""
import argparse
import array
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import struct
import sys
import threading
import time

from e2b_fused_norm_timing_v2_resume_20261008 import read,require,sha
from e2b_paired_mul_ptx_semantics_resume_20261008 import compiled_semantics

HERE=Path(__file__).resolve().parent
SHAPE=[1,7892,6144]
N=math.prod(SHAPE)
KERNEL_SHA='c3560f254a573116a659201f7cde60805ff53f0f75eeee887392412b616257bc'
CAPTURE_SHA='9f5fd8e6b09130d0a67eb7dc14cd76768d216b1bf0334eade52d13fb5fa1944a'
FIXTURE_SHA='22fb1b2c5816ba0e9c47c86ce8a70ee84eb19c1db317e1aa1bbb7659a31defbc'
ORIGINAL={'G','A','U','Z','gZ','gA','gU'}
OUTPUTS={'native.gA','native.gU','candidate.gA','candidate.gU'}
COMPARISONS={'native.gA_vs_original','native.gU_vs_original','candidate.gA_vs_original','candidate.gU_vs_original',
             'candidate_vs_native.gA','candidate_vs_native.gU'}


def unique(pairs):
    require(len({key for key,_ in pairs})==len(pairs),'Duplicate JSON key')
    return dict(pairs)


def scan(path,names,selected,shape=SHAPE):
    """Validate every extent and scan only selected full BF16 tensors."""
    path=Path(path)
    with path.open('rb') as stream:
        prefix=stream.read(8);require(len(prefix)==8,'Incomplete safetensors prefix')
        length=struct.unpack('<Q',prefix)[0];require(0<length<=1<<20,'Unbounded safetensors header')
        raw=stream.read(length);require(len(raw)==length,'Incomplete header')
        header=json.loads(raw,object_pairs_hook=unique);require(set(header)==set(names),'Tensor coverage differs')
        base=8+length;extents=[];answer={}
        for name,value in header.items():
            require(set(value)=={'dtype','shape','data_offsets'} and value['dtype']=='BF16' and value['shape']==shape,
                    'Original full BF16 tensor contract differs: '+name)
            begin,end=value['data_offsets']
            require(type(begin) is int and type(end) is int and 0<=begin<=end
                    and end-begin==2*math.prod(shape),'Tensor byte extent differs')
            extents.append((begin,end,name))
        cursor=0
        for begin,end,name in sorted(extents):
            require(begin==cursor,'Overlapping or gapped tensor payload');cursor=end
            if name not in selected:continue
            stream.seek(base+begin);remaining=end-begin;digest=hashlib.sha256();nonfinite=0
            while remaining:
                chunk=stream.read(min(1<<20,remaining));require(chunk and len(chunk)%2==0,'Incomplete BF16 payload')
                digest.update(chunk);words=array.array('H');words.frombytes(chunk)
                if sys.byteorder!='little':words.byteswap()
                nonfinite+=sum(value&0x7f80==0x7f80 for value in words);remaining-=len(chunk)
            answer[name]={**header[name],'elements':math.prod(shape),'payload_sha256':digest.hexdigest(),
                'finite':nonfinite==0,'nonfinite_elements':nonfinite}
        require(path.stat().st_size==base+cursor,'Unexpected trailing tensor bytes')
    return {'path':str(path),'header_sha256':hashlib.sha256(raw).hexdigest(),'bytes':path.stat().st_size,'tensors':answer}


def comparisons(original,outputs):
    flags={arm+'.'+name+'_vs_original':outputs[arm+'.'+name]['payload_sha256']==original[name]['payload_sha256']
           for arm in ('native','candidate') for name in ('gA','gU')}
    flags.update({'candidate_vs_native.'+name:outputs['candidate.'+name]['payload_sha256']==outputs['native.'+name]['payload_sha256']
                  for name in ('gA','gU')})
    return flags


def artifacts(worker,runtime,physical):
    root=worker/'triton-cache';declared=runtime['JIT_artifacts']
    require(declared and all(not path.is_symlink() for path in root.rglob('*')),'Missing or symlinked JIT artifacts')
    actual={str(path.relative_to(worker)):{'sha256':sha(path),'bytes':path.stat().st_size}
            for path in sorted(root.rglob('*')) if path.is_file()}
    require(actual==declared and any(name.endswith('.cubin') for name in actual),'Compiled artifact closure differs')
    diagnostics,forms={},{}
    for name,metadata in actual.items():
        require(metadata['bytes']<=64<<20,'Unbounded compiled artifact')
        if name.endswith('.ptx'):
            source=(worker/name).read_text()
            diagnostics[name]={'sha256':metadata['sha256'],
                'FP32_multiply_instruction_count':len(re.findall(r'\bmul(?:\.[a-z0-9]+)*\.f32\b',source)),
                'BF16_RNE_conversion_present':'cvt.rn.bf16' in source}
            forms[name]=compiled_semantics(source,physical)
    require(forms and diagnostics==runtime['PTX_instruction_diagnostics'],'Original raw PTX diagnostics differ')
    return {'files':actual,'independent_compiled_semantics':forms,
        'original_worker_instruction_diagnostics':diagnostics,
        'original_FP32_compiled_gate':'FAIL_RETAINED_REQUIRES_F32_MUL_AND_SEPARATE_BF16_CVT'}


def analyze_job(binding,reader_plan,capture,original):
    path=Path(binding['job']).resolve();worker=path/'worker';physical=binding['physical_GPU']
    for key in ('manifest','admitted_plan','preparation'):
        require(sha(binding[key])==binding[key+'_sha256'],'Pinned operation launch contract differs')
    manifest=read(binding['manifest']);preparation=read(binding['preparation'])
    job,launch,receipt=[read(path/name) for name in ('job.json','launch.json','receipt.json')]
    require(all(job[key]==value for key,value in manifest.items()) and sha(path/'job.json')==launch['job_sha256']
            and job['source_sha256']==launch['source_sha256'],'Exact operation manifest/job/launch differs')
    actual=[value.replace('{output}',str(worker)) for value in job['command']]
    require(actual==launch['command']==receipt['command'] and job['gpus']==launch['gpus']==receipt['gpus']==[physical]
            and launch['uuids']==[preparation['uuid']],'Actual operation argv/GPU allocation differs')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=120,'Operation exceeded completion/resources')
    for name,digest in job['source_sha256'].items():require(sha(path/'sources'/digest)==digest,'Archived operation source differs: '+name)
    plan_digest=binding['admitted_plan_sha256'];plan=read(path/'sources'/plan_digest)
    require(job['source_sha256'][binding['admitted_plan']]==plan_digest and plan['dispatch_admitted'] is True
            and plan['resources']['physical_GPU']==physical,'Operation plan unadmitted')
    for key,value in preparation.items():
        if key not in ('dispatch_admitted','source_sha256','capture_admission','fixture','hold_reason','root_admission'):
            require(plan[key]==value,'Frozen exact operation contract differs: '+key)
    require(all(plan['source_sha256'].get(name)==value for name,value in preparation['source_sha256'].items())
            and job['source_sha256']==dict(plan['source_sha256'],**{binding['admitted_plan']:plan_digest}),'Operation source closure differs')
    require(plan['source_sha256'][plan['candidate']]==KERNEL_SHA and plan['worker_sha256']==reader_plan['operation_worker_sha256']
            and plan['capture_admission']==reader_plan['capture_admission'] and plan['fixture']==reader_plan['fixture'],
            'Original kernel/worker/capture/fixture pins differ')
    resources=plan['resources']
    require(resources=={'physical_GPU':physical,'max_GPU_GiB':2,'max_allocator_GiB':1.5,'CPU_threads':2,'torch_threads':1,
        'RAM_GiB':4,'worker_timeout_seconds':110,'external_timeout_seconds':120}
        and job['cpu_threads']==2 and job['worker_threads']==1 and job['max_ram_gib']==4 and job['timeout_seconds']==120
        and job['max_gpu_memory_mib']=={str(physical):2048},'Exact operation resource caps differ')
    require(read(worker/'executed-plan.json')==plan,'Worker executed plan differs')
    for name,digest in plan['source_sha256'].items():require(sha(worker/'sources'/digest)==digest,'Worker source snapshot differs')
    result=read(worker/'paired-mul-operation.json');runtime=read(worker/'paired-mul-operation-runtime.json')
    require(result['schema']=='e2b_paired_mul_operation_v1' and runtime['schema']=='e2b_paired_mul_operation_runtime_v1'
            and runtime['completed'] is True and result['plan_sha256']==runtime['plan_sha256']==plan_digest
            and result['worker_sha256']==runtime['worker_sha256']==reader_plan['operation_worker_sha256']
            and runtime['source_sha256']==plan['source_sha256'],'Operation result/runtime source binding differs')
    require(result['capture_admission']==runtime['capture_admission']==plan['capture_admission']
            and result['fixture']==runtime['fixture']==plan['fixture'] and result['physical_GPU']==runtime['physical_GPU']==physical
            and result['GPU_capability']==runtime['GPU_capability']==plan['GPU_capability']
            and runtime['visible_UUID']==plan['uuid'] and runtime['actual_CUDA_UUID'].removeprefix('GPU-').lower()==plan['uuid'].removeprefix('GPU-').lower()
            and runtime['logical_device']==0,'Actual capture/input/physical CUDA identity differs')
    require(runtime['CPU_affinity']==sorted(launch['cores']) and len(runtime['CPU_affinity'])==2
            and runtime['torch_threads']==runtime['torch_interop_threads']==1
            and runtime['torch_version']==plan['torch_version'] and runtime['torch_commit']==plan['torch_commit']
            and 0<runtime['wall_seconds']<=110 and 0<runtime['peak_RSS_bytes']<=4*2**30
            and all(0<runtime[key]<=1.5*2**30 for key in ('peak_allocated_GPU_bytes','peak_reserved_GPU_bytes')),
            'Actual operation CPU/Torch/resource witness differs')
    require(runtime['loaded_original_tensors']==['A','U','gZ','gA','gU'] and runtime['loaded_G_or_Z'] is False
            and runtime['original_input_metadata']==capture['case']['original_tensor_metadata']
            and all(runtime[key]==0 for key in ('full_model_loads','training_calls','optimizer_calls','performance_timing_calls','kernel_integrations'))
            and runtime['automatic_promotion'] is False,'Native operation escaped source/input/scope')
    for name in ('A','U','gZ'):
        packing=runtime['input_packing'][name]
        require(packing['original_stride']==capture['case']['original_tensor_metadata'][name]['stride']
                and packing['packed_stride']==[7892*6144,6144,1] and packing['represented_bytes_exact'] is True
                and type(packing['materialized']) is bool,'Original source/packing bytes/layout differ')
    jit=artifacts(worker,runtime,physical)
    proof=worker/'paired-mul-operation.safetensors'
    require(result['proof']['path']==str(proof) and result['runtime']['path']==str(worker/'paired-mul-operation-runtime.json')
            and result['runtime']['sha256']==sha(worker/'paired-mul-operation-runtime.json')
            and result['proof']['sha256']==sha(proof),'Full proof/runtime file binding differs')
    outputs=scan(proof,OUTPUTS,OUTPUTS)
    for name,value in outputs['tensors'].items():
        require({key:value[key] for key in ('shape','dtype','elements','payload_sha256','finite')}==result['proof']['tensors'][name],
                'Full output tensor metadata/finite/hash differs')
    flags=comparisons(original['tensors'],outputs['tensors']);finite={name:value['finite'] for name,value in outputs['tensors'].items()}
    passed=all(flags.values()) and all(finite.values())
    require(result['comparison_policy']=='ALL_FULL_BF16_BYTES_EXACT_AND_FINITE_NO_TOLERANCE'
            and result['full_comparisons']==flags and result['finite']==finite and result['all_required_operation_checks_pass'] is passed
            and result['status']==('FULL_BF16_BYTES_EXACT_FINITE' if passed else 'FULL_BYTE_OR_FINITE_FAILURE_RETAINED')
            and result['independent_CPU_receipt_and_full_proof_readout_required'] is True
            and result['performance_evidence'] is False and result['training_quality_evidence'] is False
            and result['automatic_promotion'] is False,'Independent full-byte result disagrees with retained GPU result')
    return {'physical_GPU':physical,'GPU_UUID':plan['uuid'],'GPU_capability':plan['GPU_capability'],'job':str(path),
        'native_qualified':all(flags['native.'+name+'_vs_original'] and finite['native.'+name] for name in ('gA','gU')),
        'candidate_qualified':passed,'eligible_for_component_timing':passed,'full_comparisons':flags,'finite':finite,
        'full_output_elements_each':N,'full_output_elements_total':4*N,'original_partial_elements_total':2*N,
        'proof':outputs,'JIT_artifacts':jit,'capture_wall_seconds':receipt['wall_seconds'],
        'evidence_sha256':{str(file):sha(file) for file in (path/'job.json',path/'launch.json',path/'receipt.json',
            worker/'paired-mul-operation.json',worker/'paired-mul-operation-runtime.json',proof)}}


def analyze(plan):
    require(plan['reader_sha256']==sha(__file__),'Reader differs from prespecification')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Pinned CPU source differs')
    require(plan['capture_admission'] and plan['fixture'] and set(plan['operations'])=={'2','1'}
            and all(isinstance(value,dict) for value in plan['operations'].values()),'Capture and both operation launch bindings required')
    require(plan['capture_admission']['sha256']==CAPTURE_SHA and sha(plan['capture_admission']['path'])==CAPTURE_SHA,
            'Original admitted capture differs')
    interpretation=plan['compiled_semantic_interpretation']
    require(interpretation['sha256']=='5a12c72eb84ff41192038b62a4f62b5456c6c98bb001371e8c6a19f92c81ae80'
            and sha(interpretation['path'])==interpretation['sha256'], 'Primary compiled-semantic interpretation differs')
    source_interpretation=read(interpretation['path'])
    require(source_interpretation['original_compiled_gate']=='FAIL_RETAINED_REQUIRES_F32_MUL_AND_SEPARATE_BF16_CVT'
            and source_interpretation['actual_output_bytes_assessed'] is False
            and source_interpretation['candidate_kernel_sha256']==KERNEL_SHA, 'Original compiled failure or prospective scope differs')
    capture=read(plan['capture_admission']['path']);fixture=capture['fixture']
    require(capture['status']=='NATIVE_MLP_MUL_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
            and capture['eligible_for_paired_mul_operation'] is True and capture['candidate_arithmetic_qualified'] is False
            and plan['fixture']=={'path':fixture['path'],'sha256':FIXTURE_SHA,'header_sha256':fixture['header_sha256']}
            and sha(fixture['path'])==FIXTURE_SHA,'Admitted fixture contract differs')
    original=scan(fixture['path'],ORIGINAL,{'gA','gU'})
    require(original['header_sha256']==fixture['header_sha256'] and original['bytes']==fixture['bytes'],'Original complete header/extent binding differs')
    for name,value in original['tensors'].items():
        require(value['payload_sha256']==fixture['tensors'][name]['payload_sha256'] and value['finite'] is True,'Original retained full partial differs')
    devices={key:analyze_job(plan['operations'][key],plan,capture,original) for key in ('2','1')}
    passed=all(value['eligible_for_component_timing'] for value in devices.values())
    return {'schema':'e2b_paired_mul_operation_readout_v2','status':'FULL_BF16_BYTES_EXACT_OPERATION_ADMITTED' if passed else 'FULL_BYTE_OR_FINITE_FAILURE_RETAINED',
        'created_utc':datetime.now(timezone.utc).isoformat(),'original_FP32_compiled_gate':'FAIL_RETAINED',
        'compiled_semantic_interpretation':plan['compiled_semantic_interpretation'],'prior_reader_sha256':'7fb4c385776cc00a63c098f9b63aa9c71124d80d09b492526a75889c0b45427c','candidate_kernel_sha256':KERNEL_SHA,'capture_admission_sha256':CAPTURE_SHA,
        'fixture_sha256':FIXTURE_SHA,'fixture':original,'devices':devices,'both_architectures_all_required_gates_pass':passed,
        'eligible_for_component_timing':passed,'native_qualified':all(value['native_qualified'] for value in devices.values()),
        'candidate_qualified':passed,'performance_evidence':False,'training_quality_evidence':False,'automatic_promotion':False,
        'limits':['Every original/output BF16 byte including signed zero is bound by full SHA; no tolerance, sampling or new multiply/reference computation.',
            'Exact primitive qualification covers retained first narrow native-Norm incoming separately on SM89/SM120; no wide MLP or new fused-Norm incoming/training claim.',
            'Separate packed BF16 RN compiled form is source justified; original FP32-instruction diagnostic remains failed, no universal native FTZ/SASS claim.',
            'Component timing and full-training scheduling/state preservation remain separate gates. Original compact strict failure and original44 inconclusive remain unchanged.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:
        print(json.dumps({'status':'prepared_only','Torch_imports':0,'GPU_calls':0,'tensor_payload_reads':0,'automatic_promotion':False}));return
    require(args.plan and args.output,'Declare sealed CPU readout plan and fresh output')
    plan=read(args.plan);require(plan['dispatch_admitted'] is True,'PairedMul CPU readout is preparation-only')
    os.environ['CUDA_VISIBLE_DEVICES']='';os.sched_setaffinity(0,set(plan['CPU_affinity']))
    began,stop=time.monotonic(),threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic()-began>110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*2**30:os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start();report=analyze(plan);stop.set();watcher.join(timeout=1)
    report['reader_plan_sha256']=sha(args.plan);report['evidence_sha256']={str(Path(__file__)):sha(__file__)}
    report['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'RAM_cap_GiB':2,'worker_timeout_seconds':110,'Torch_imports':0,'GPU_calls':0}
    with args.output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'output':str(args.output),'CPU_resources':report['CPU_resources']}))


if __name__=='__main__':main()
