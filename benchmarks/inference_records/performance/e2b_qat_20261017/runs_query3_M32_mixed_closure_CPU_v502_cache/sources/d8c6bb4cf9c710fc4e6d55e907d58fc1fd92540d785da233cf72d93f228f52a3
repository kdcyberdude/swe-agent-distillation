"""Retain both operation attempts and independently rederive their CPU numerics."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PREP=HERE/'query5_M32_v315'
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


def numeric_worker():
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from inference_adk_qat_attention_numeric import reference
    from inference_adk_qat_attention_probe import sha
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    capture,output=Path('/capture'),Path('/results')
    manifest=read(capture/'manifest.json')
    assert sha(capture/'projection_inputs.safetensors')==manifest['tensor_file_sha256']
    name,metadata=next((n,m) for n,m in manifest['attention'].items() if m['sliding_window'][0]==-1)
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as stream:
        q,k,v=[stream.get_tensor(name+'.'+part) for part in ('q','k','v')]
    n=len(k);assert n==31485
    tail=torch.arange(n-64,n)
    fresh=reference(q,k,v,tail,metadata)
    saved_reference=load_file(output/'tail_FP64.safetensors')
    assert torch.equal(saved_reference['rows'],tail)
    assert torch.allclose(saved_reference['FP64'],fresh,rtol=1e-12,atol=1e-12)
    samples=load_file(output/'sampled_outputs.safetensors')
    cases=[json.loads(line) for line in (output/'cases.jsonl').read_text().splitlines()]
    labels=['native_guard_q'+str(c) for c in (1,2,3,4)]
    labels += ['near32k_q5_contexts'+str(c) for c in (64,80,128)]
    labels += ['ragged_causal_boundaries','finite_negative_scores']
    assert [r['label'] for r in cases]==labels[:len(cases)]
    def same(left,right):
        if isinstance(left,dict):
            assert left.keys()==right.keys()
            for key in left:same(left[key],right[key])
        elif isinstance(left,(list,tuple)):
            assert len(left)==len(right)
            for a,b in zip(left,right,strict=True):same(a,b)
        elif type(left) is float:
            assert math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-14)
        else:
            assert left==right
    checked=[]
    for row in cases:
        label=row['label']
        if label.startswith('native_guard_q'):
            count=int(label.removeprefix('native_guard_q'))
            lengths=[n-64+count+i%(65-count) for i in range(8)]
            rows=torch.tensor([r for length in lengths for r in range(length-count,length)])
            expected=fresh[rows-(n-64)]
        elif label.startswith('near32k_q5_contexts'):
            contexts=int(label.removeprefix('near32k_q5_contexts'))
            lengths=[n-59+i%60 for i in range(contexts)]
            rows=torch.tensor([r for length in lengths for r in range(length-5,length)])
            expected=fresh[rows-(n-64)]
        elif label=='ragged_causal_boundaries':
            lengths=[17,18,31,32,33,255,256,257];counts=[2,5,3,2,5,3,2,5]
            rows=torch.tensor([r for length,count in zip(lengths,counts,strict=True) for r in range(length-count,length)])
            expected=reference(q,k,v,rows,metadata)
        else:
            expected=torch.ones((5,4096),dtype=torch.float64)
        errors,identical={},{}
        for mode in ('eager','cuda_graph'):
            values={backend:samples[label+'.'+mode+'.'+backend] for backend in ('native','query5_M32')}
            assert all(x.dtype==torch.bfloat16 and x.shape==expected.shape for x in values.values())
            errors[mode]={backend:metrics(expected,x) for backend,x in values.items()}
            errors[mode]['candidate_to_native']=error_metrics(values['native'].double(),values['query5_M32'])
            identical[mode]=torch.equal(values['native'],values['query5_M32'])
        same(errors,row['errors']);assert identical==row['native_bit_equality_diagnostic']
        passed=all(errors[mode][backend]['passed'] for mode in errors for backend in ('native','query5_M32'))
        passed &= all(errors[mode]['candidate_to_native']['normalized_RMS_error']<=.015625 for mode in errors)
        assert bool(passed)==row['passed']
        ratios={}
        if row['timings']:
            assert passed and label.startswith('near32k_q5_contexts')
            for mode,backends in row['timings'].items():
                medians={}
                for backend,states in backends.items():
                    medians[backend]={}
                    for state,values in states.items():
                        assert len(values)==10 and all(math.isfinite(x[k]) and x[k]>0 for x in values for k in ('GPU_ms','wall_ms'))
                        medians[backend][state]=statistics.median(x['GPU_ms'] for x in values)
                        assert medians[backend][state]==row['medians'][mode][backend][state]
                ratios[mode]={state:medians['native'][state]/medians['query5_M32'][state] for state in medians['native']}
        checked.append(dict(label=label,passed=bool(passed),errors=errors,bit_equal=identical,native_over_candidate_GPU_ratio=ratios))
    complete=output/'results.json'
    if complete.exists():
        result=read(complete);assert result['cases']==cases
        assert result['sampled_outputs_sha256']==sha(output/'sampled_outputs.safetensors')
        assert result['tail_FP64_sha256']==sha(output/'tail_FP64.safetensors')
        assert result['passed']==(len(cases)==9 and all(r['passed'] for r in checked))
    assert not torch.cuda.is_initialized()
    return dict(numerical_samples_rederived=True,fresh_FP64_tail_agrees=True,cases=checked,
        complete_numerical_gate_passed=len(cases)==9 and all(r['passed'] for r in checked),
        torch_version=torch.__version__,CUDA_initialized=False,
        scope='Fresh pinned-image CPU FP64 from the original represented BF16 Q/K/V, all valid KV, unchanged tolerances. Every saved output metric, bit diagnostic and available10-sample timing median rederived. No GPU kernels, model, serving or task accuracy qualification.')


def close(output):
    ROOT=HERE.parents[4]
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    helper=runpy.run_path(str(HERE/'close_mtp4_positions_v280.py'))
    sha,copy=helper['sha'],helper['copy']
    exporter=runpy.run_path(str(HERE/'close_native_screens_v240.py'))['copy_sample']
    from gpu_queue import UUIDS
    output.mkdir(parents=True,exist_ok=False)
    def queue_retention(manifest_path,record):
        manifest=read(manifest_path)
        job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
        receipt,launch=read(job/'receipt.json'),read(job/'launch.json')
        assert read(job/'job.json')==manifest and launch['source_sha256']==manifest['source_sha256']
        record.mkdir(exist_ok=True)
        for name in ('job.json','launch.json','receipt.json','log.txt'):copy(job/name,record/name)
        for directory,target in (('sources','source_snapshots'),('worker','worker')):
            for path in (job/directory).rglob('*'):
                if path.is_file():copy(path,record/target/path.relative_to(job/directory))
        assert all(sha(job/'sources'/digest)==digest and sha(Path(path))==digest for path,digest in manifest['source_sha256'].items())
        return manifest,receipt
    retained=[]
    # Retain both attempts before a numerical or reader failure can interrupt closure.
    for arch in ('sm120','sm89'):
        spec=read(PREP/f'{arch}_spec.json');record=BASE/f'runs_query5_M32_{arch}_v315'
        manifest,receipt=queue_retention(PREP/f'{arch}_job.json',record)
        assert all(sha(Path(p))==d for p,d in spec['source_sha256'].items())
        raw=Path(spec['work'])/'results'
        for path in raw.iterdir():
            if path.is_file() and path.suffix!='.safetensors':copy(path,record/'results'/path.name)
        retained.append(dict(arch=arch,spec=spec,record=record,raw=raw,manifest=manifest,receipt=receipt))
    for saved in retained:
        record,raw=saved['record'],saved['raw'];originals=[]
        for path in sorted(raw.iterdir()):
            if not path.is_file():continue
            before=path.stat()
            if path.suffix=='.safetensors':
                command=['docker','run','--rm','--pull=never','--network=none','--read-only','--cap-drop=ALL',
                    '--cpus=1','--memory=128m','--pids-limit=32','--mount',f'type=bind,src={path},dst=/tensor,readonly',
                    '--entrypoint=/usr/bin/sha256sum',IMAGE,'/tensor']
                digest=subprocess.check_output(command,text=True,timeout=30).split()[0]
                if path.name=='sampled_outputs.safetensors':exporter(path,record/'results'/path.name,digest)
            else:
                digest=sha(path);copy(path,record/'results'/path.name)
            after=path.stat();fields=('st_ino','st_mtime_ns','st_size','st_uid','st_gid','st_mode')
            assert all(getattr(before,k)==getattr(after,k) for k in fields)
            originals.append(dict(path=str(path),sha256=digest,bytes=before.st_size,
                original_metadata={k:getattr(before,k) for k in fields},FP64_reference_stays_on_artifact_disk=path.name=='tail_FP64.safetensors'))
        write(record/'original_output_manifest_v316.json',originals)
    # Preserve the completed ADK CPU audit and its original queue/source evidence too.
    adk=HERE/'mtp4_M32_mem95_state15_v312'
    cpu_record=BASE/'runs_MTP4_M32_closure_CPU_v313'
    cpu_manifest,cpu_receipt=queue_retention(adk/'closure_job_v313.json',cpu_record)
    assert cpu_receipt['exit_code']==0 and not cpu_receipt['timed_out']
    for name in ('closed_audit.json','per_gpu_work_v314.json'):copy(adk/name,cpu_record/name)
    audited=read(adk/'closed_audit.json')
    assert audited['valid_short_screen'] and audited['source_pins_verified']==539
    assert read(adk/'per_gpu_work_v314.json')['passed']
    write(cpu_record/'retention_audit_v316.json',dict(passed=True,source_pins_verified=len(cpu_manifest['source_sha256']),
        original_receipt=cpu_receipt,source_sha256=sha(Path(__file__)),scope='Byte-exact successful CPU313 queue/source/worker/report retention; no new inference or promotion.'))
    reports=[]
    for saved in retained:
        arch,record,raw=saved['arch'],saved['record'],saved['raw']
        command=['docker','run','--rm','--pull=never','--network=none','--read-only','--cap-drop=ALL',
            '--cpus=1','--memory=4g','--memory-swap=4g','--pids-limit=64','--tmpfs','/tmp:rw,size=64m',
            '--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),
            '--env','CUDA_VISIBLE_DEVICES=','--env','PYTHONPATH=/code','--env','PYTHONDONTWRITEBYTECODE=1',
            '--env','OMP_NUM_THREADS=1','--env','MKL_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1',
            '--mount',f'type=bind,src={ROOT/"benchmarks/training_perf"},dst=/code,readonly',
            '--mount',f'type=bind,src={Path(__file__)},dst=/audit.py,readonly',
            '--mount',f'type=bind,src={saved["spec"]["capture"]},dst=/capture,readonly',
            '--mount',f'type=bind,src={raw},dst=/results,readonly',
            '--entrypoint=/usr/bin/python3',IMAGE,'-B','/audit.py','--worker']
        numeric=None
        if (raw/'sampled_outputs.safetensors').exists() and (raw/'tail_FP64.safetensors').exists():
            process=subprocess.run(command,capture_output=True,text=True,timeout=300)
            for name,data in (('numeric_CPU_stdout.txt',process.stdout),('numeric_CPU_stderr.txt',process.stderr)):
                with (record/name).open('x') as stream:stream.write(data)
            write(record/'numeric_CPU_launch.json',dict(command=command,exit_code=process.returncode))
            if process.returncode:raise RuntimeError('Independent CPU numerical readout failed: '+arch)
            numeric=json.loads(process.stdout.splitlines()[-1])
        result=read(raw/'results.json') if (raw/'results.json').exists() else None
        if result:assert result['GPU_UUID']==UUIDS[saved['spec']['gpu']]
        passed=bool(saved['receipt']['exit_code']==0 and not saved['receipt']['timed_out'] and result
            and result['passed'] and numeric and numeric['complete_numerical_gate_passed'])
        report=dict(architecture=arch,terminal_attempt_retained=True,original_receipt=saved['receipt'],
            source_pins_verified=len(saved['manifest']['source_sha256']),operation_gate_passed=passed,
            numerical_CPU=numeric,closure_source_sha256=sha(Path(__file__)),
            whole_model_trial_admitted=False,task_accuracy_qualified=False,useful_MFU_qualified=False)
        write(record/'closed_audit_v316.json',report);reports.append(report)
    combined=dict(operation_gate_passed=all(r['operation_gate_passed'] for r in reports),
        per_architecture=reports,whole_model_trial_admitted=False,task_accuracy_qualified=False)
    write(PREP/'closed_audit_v316.json',combined)
    write(output/'completion.json',dict(completed=True,operation_gate_passed=combined['operation_gate_passed'],
        report=str(PREP/'closed_audit_v316.json')))
    print(json.dumps(dict(completed=True,operation_gate_passed=combined['operation_gate_passed'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES'):raise ValueError('Closure requires no GPU devices')
    if args.worker:print(json.dumps(numeric_worker()))
    else:
        if args.output is None:parser.error('--output is required')
        close(args.output)
