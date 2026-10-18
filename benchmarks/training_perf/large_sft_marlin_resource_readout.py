"""Audit the finite-holder witness before interpreting native Marlin timings.

This establishes only operation-level resource contention. Kernel names and
coarse grids in a training trace mix shapes; native model gains need fresh
end-to-end evidence with the original objective and quality checks.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def witness(trace):
    kernels=[row for row in trace['traceEvents'] if row.get('ph')=='X' and row.get('cat')=='kernel']
    assert len(kernels)==2,'Expected one native Marlin kernel and one finite holder'
    marlin=[row for row in kernels if 'marlin' in row['name'].lower()]
    assert len(marlin)==1
    compute=marlin[0];holder=next(row for row in kernels if row is not compute)
    for row in kernels:
        assert row['args']['device']==3 and math.isfinite(row['ts']) and math.isfinite(row['dur']) and row['dur']>0
    assert holder['args']['grid']==[1,1,1],'The witness must use exactly one holder CTA'
    assert compute['args']['grid']==[128,1,1]
    device=next(row for row in trace['deviceProperties'] if row['id']==3)
    assert device['numSms']==128
    first=max(compute['ts'],holder['ts'])
    last=min(compute['ts']+compute['dur'],holder['ts']+holder['dur'])
    overlap=max(0,last-first)/compute['dur']
    assert overlap>=.95,'The finite holder did not cover the measured kernel'
    # SM89 allocates registers per warp in units of256. Avoid the profiler's
    # occupancy estimate, which used the default rather than opt-in SMEM cap.
    def registers(row):
        threads=math.prod(row['args']['block']);per_thread=row['args']['registers per thread']
        assert threads>0 and per_thread>0
        return math.ceil(threads/32)*math.ceil(per_thread*32/256)*256
    compute_regs,holder_regs=registers(compute),registers(holder)
    cannot_share=compute_regs+holder_regs>device['regsPerMultiprocessor']
    assert cannot_share,'Register evidence does not establish separate SM residency'
    return dict(kernel_name=compute['name'],holder_name=holder['name'],overlap_fraction=overlap,
        SMs=128,holder_CTAs=1,compute_registers_per_CTA=compute_regs,
        holder_registers_per_CTA=holder_regs,registers_per_SM=device['regsPerMultiprocessor'],
        simultaneous_same_SM_residency_excluded_by_registers=True,
        equal_work_wave_count_hypothesis=dict(alone=1,with_one_SM_unavailable=2))


def readout(directory):
    def read(path):return json.loads(Path(path).read_text())
    job=read(directory/'job.json');launch=read(directory/'launch.json');receipt=read(directory/'receipt.json')
    assert job['gpus']==list(range(6)) and receipt['exit_code']==0 and not receipt['timed_out']
    assert job['max_ram_gib']==8 and job['timeout_seconds']==210
    assert launch['job_sha256']==sha(directory/'job.json') and launch['source_sha256']==job['source_sha256']
    for name,digest in job['source_sha256'].items():
        assert sha(name)==sha(directory/'sources'/digest)==digest,name
    plan=read(job['command'][job['command'].index('--plan')+1])
    result=read(directory/'worker/result.json')
    assert plan['physical_gpu']==result['physical_gpu']==3 and result['SMs']==128
    assert result['runtime_uuid'].lower().removeprefix('gpu-')==plan['GPU_UUIDs'][3].lower().removeprefix('gpu-')
    assert result['complete'] and result['passed'] and not result['arithmetic_changed'] and not result['NCCL_executed']
    assert result['actual_SFT_FLOPs_credited']==0 and result['peak_GPU_reserved_bytes']<=6*2**30
    expected=dict(QKV=[1024,16384,5376],O=[1024,5376,8192],gate=[1024,21504,5376],up=[1024,21504,5376],down=[1024,5376,21504])
    assert [row['name'] for row in result['cases']]==list(expected)
    records=[];trace_proof=None
    for case in result['cases']:
        assert case['shape']==expected[case['name']] and case['all24_outputs_exact']
        rows=case['rows'];assert len(rows)==24
        assert {(row['repetition'],row['blocked']) for row in rows}=={(rep,blocked) for rep in range(12) for blocked in (False,True)}
        timings={}
        for row in rows:
            assert row['all_output_bytes_exact'] and math.isfinite(row['milliseconds']) and row['milliseconds']>0
            if row['blocked']:
                window=row['finite_holder_window']
                assert 0<=window['compute_start_from_holder_begin_ms']<=window['compute_end_from_holder_begin_ms']<=window['holder_ms']
            else:assert row['finite_holder_window'] is None
            timings[row['repetition'],row['blocked']]=row['milliseconds']
        ratios=[timings[rep,True]/timings[rep,False] for rep in range(12)]
        records.append(dict(name=case['name'],shape=case['shape'],native_median_ms=statistics.median(timings[rep,False] for rep in range(12)),
            holder_median_ms=statistics.median(timings[rep,True] for rep in range(12)),paired_median_slowdown=statistics.median(ratios),paired_slowdown_range=[min(ratios),max(ratios)]))
        if case['name']=='gate':
            trace=case['diagnostic_trace'];assert trace['excluded_from_timing'] and trace['bytes']<8*2**20
            assert Path(trace['path']).stat().st_size==trace['bytes'] and sha(trace['path'])==trace['sha256']
            trace_proof=witness(read(trace['path']))
    assert trace_proof is not None
    return dict(source_sha256=sha(__file__),job_sha256=sha(directory/'job.json'),result_sha256=sha(directory/'worker/result.json'),records=records,
        diagnostic_trace=trace_proof,all120_native_output_checks_exact=True,
        finite_holder_contention_demonstrated=next(row for row in records if row['name']=='gate')['paired_median_slowdown']>=1.2,
        prospective_gate_slowdown_threshold=1.2,actual_NCCL_causality_proven=False,
        model_integration_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=readout(args.job_directory)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
