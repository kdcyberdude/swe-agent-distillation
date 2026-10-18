"""Audit an operation-only SM-margin result; no NCCL or model qualification."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def witness(trace,native):
    kernels=[r for r in trace['traceEvents'] if r.get('ph')=='X' and r.get('cat')=='kernel']
    assert len(kernels)==2
    compute=next(r for r in kernels if r['name']==native['kernel_name'])
    holder=next(r for r in kernels if r is not compute)
    assert holder['name']==native['holder_name']
    assert compute['args']['grid']==[124,1,1] and holder['args']['grid']==[1,1,1]
    assert compute['args']['block']==[256,1,1] and compute['args']['registers per thread']==255
    device=next(r for r in trace['deviceProperties'] if r['id']==3)
    assert device['numSms']==128 and device['regsPerMultiprocessor']==65536
    for row in kernels:
        assert row['args']['device']==3 and math.isfinite(row['ts']) and math.isfinite(row['dur']) and row['dur']>0
    overlap=max(0,min(compute['ts']+compute['dur'],holder['ts']+holder['dur'])-max(compute['ts'],holder['ts']))/compute['dur']
    assert overlap>=.95
    return dict(actual_Marlin_grid=124,physical_SM_count=128,finite_holder_CTAs=1,overlap_fraction=overlap,
        same_native_kernel_name_block_and_register_count=True,actual_NCCL_executed=False)


def readout(directory,native_path):
    read=lambda p:json.loads(Path(p).read_text())
    job=read(directory/'job.json');launch=read(directory/'launch.json');receipt=read(directory/'receipt.json')
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert job['gpus']==list(range(6)) and job['max_ram_gib']==8 and job['timeout_seconds']==210
    assert launch['job_sha256']==sha(directory/'job.json') and launch['source_sha256']==job['source_sha256']
    for name,digest in job['source_sha256'].items():assert sha(name)==sha(directory/'sources'/digest)==digest,name
    plan=read(job['command'][job['command'].index('--plan')+1]);result=read(directory/'worker/result.json')
    assert plan['SM_counts']==[128,124] and plan['physical_gpu']==3
    assert result['complete'] and result['passed'] and result['peak_GPU_reserved_bytes']<=6*2**30
    assert not result['NCCL_executed'] and not result['model_integration_admitted'] and result['actual_SFT_FLOPs_credited']==0
    native=read(native_path)
    assert native['finite_holder_contention_demonstrated'] and native['all120_native_output_checks_exact']
    records=[];proof=None
    expected=dict(QKV=[1024,16384,5376],O=[1024,5376,8192],gate=[1024,21504,5376],up=[1024,21504,5376],down=[1024,5376,21504])
    assert [c['name'] for c in result['cases']]==list(expected)
    for case in result['cases']:
        assert case['shape']==expected[case['name']] and case['native128_ABI_all_output_words_exact'] and case['semantic_SM_counts']==[128,124]
        assert set(case['FP64'])=={'128','124'}
        for n in case['FP64'].values():assert n['passed'] and n['finite'] and n['relative_L2']<=.01 and n['significant_outliers']==0
        rows=case['rows'];assert len(rows)==48
        timing={}
        for row in rows:
            assert math.isfinite(row['milliseconds']) and row['milliseconds']>0
            key=(row['repetition'],row['sms'],row['blocked']);assert key not in timing;timing[key]=row['milliseconds']
            window=row['finite_holder_window']
            if row['blocked']:assert 0<=window['compute_start_from_holder_begin_ms']<=window['compute_end_from_holder_begin_ms']<=window['holder_ms']
            else:assert window is None
        assert set(timing)=={(r,s,b) for r in range(12) for s in (128,124) for b in (False,True)}
        speedup=statistics.median(timing[r,128,True]/timing[r,124,True] for r in range(12))
        slowdown=statistics.median(timing[r,124,False]/timing[r,128,False] for r in range(12))
        assert speedup==case['paired_holder_speedup'] and slowdown==case['paired_alone_slowdown']
        records.append(dict(name=case['name'],FP64=case['FP64'],paired_holder_speedup=speedup,paired_alone_slowdown=slowdown,
            medians_ms={f'{s}_{b}':statistics.median(timing[r,s,b] for r in range(12)) for s in (128,124) for b in (False,True)}))
        if case['name']=='gate':
            trace=case['diagnostic_trace'];assert trace['excluded_from_timing'] and Path(trace['path']).stat().st_size<8*2**20 and sha(trace['path'])==trace['sha256']
            proof=witness(read(trace['path']),native['diagnostic_trace'])
    assert proof is not None
    gate=next(r for r in records if r['name']=='gate');shortlisted=gate['paired_holder_speedup']>=1.5 and gate['paired_alone_slowdown']<=1.1
    assert result['resource_screen_shortlisted']==shortlisted
    return dict(source_sha256=sha(__file__),job_sha256=sha(directory/'job.json'),result_sha256=sha(directory/'worker/result.json'),
        native_readout_sha256=sha(native_path),records=records,diagnostic_trace=proof,resource_screen_shortlisted=shortlisted,
        native_ABI_and_fixed_FP64_and_semantic_gates_passed=True,actual_NCCL_causality_proven=False,
        model_integration_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--native-readout',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=readout(args.job_directory,args.native_readout)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
