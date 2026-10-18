"""Matched short stage screen; proxy packet spans never qualify model MFU."""
import argparse
import inspect
import json
import math
from pathlib import Path

try:
    from . import large_sft_root_anchor_stage_readout as parent
except ImportError:
    import large_sft_root_anchor_stage_readout as parent


def source():
    original=inspect.getsource(parent.readout)
    changes=[
        ("result['schema']=='large_sft_root_anchor_stage_debug_v2'","result['schema']=='large_sft_root_anchor_stage_perf_v1'"),
        ("assert result['debug_hashes_preclude_performance_claim']","assert not result['debug_hashes_preclude_performance_claim']"),
        ("sum(r['stored_forward_root_hashes'] for r in contexts)==3456","sum(r['stored_forward_root_hashes'] for r in contexts)==0"),
        ("and row['debug_hashes_preclude_performance_claim']","and not row['debug_hashes_preclude_performance_claim']"),
        ('actual_forward_root_hashes_exact=3456','actual_forward_root_hashes_exact=0'),
        ('admitted_for_unhashed_stage_screen=True','admitted_for_unhashed_stage_screen=False'),
    ]
    changed=original
    for before,after in changes:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**vars(parent),'__file__':__file__,'__doc__':__doc__}
exec(compile(source(),__file__+':same_gradient_memory_audit_without_debug_hashes','exec'),scope)
operation=scope['readout']


def packet_totals(rows):
    expected={(r,d,p,s) for r in (0,1) for d in range(6) for p in ('forward','backward') for s in range(0,32212,1024)}
    assert len(rows)==768 and {(r['repetition'],r['document'],r['phase'],r['start']) for r in rows}==expected
    totals={rep:dict(forward=0.,backward=0.) for rep in (0,1)}
    for row in rows:
        seconds=row['CUDA_stream_span_seconds'];assert math.isfinite(seconds) and seconds>0
        totals[row['repetition']][row['phase']]+=seconds
    for row in totals.values():row['total']=row['forward']+row['backward']
    return totals


def readout(directory):
    report=operation(directory)
    read=lambda p:json.loads(Path(p).read_text())
    job=read(directory/'job.json');plan=read(job['command'][job['command'].index('--plan')+1]);result=read(directory/'worker/result.json')
    reference=plan['root_anchor_debug_admission'];assert parent.sha(reference['path'])==reference['sha256']
    admission=read(reference['path']);assert admission['admitted_for_unhashed_stage_screen'] and admission['actual_forward_root_hashes_exact']==3456
    assert admission['per_document_BF16_gradient_tensors_exact']==408 and not admission['full_model_memory_admitted']
    measured=result['root_anchor_packet_profile'];assert measured['methods_restored'] and not measured['debug_root_hashes_executed']
    assert all(c['debug_root_D2H_bytes']==0 for c in result['root_anchor_binding']['contexts'])
    candidate=packet_totals(measured['samples'])
    control=read(result['root_anchor_gradient_control']['path']);baseline=packet_totals(control['connection_packet_profile']['samples'])
    ratio=baseline[1]['total']/candidate[1]['total']
    return {**report,'candidate_pass_spans_seconds':candidate,'retained_control_pass_spans_seconds':baseline,
        'steady_pass_speedup':ratio,'prospective_shortlist_threshold':1.05,'shortlisted_for_fresh_matched_stage_repetition':ratio>=1.05,
        'complete_matched_hardware_covariates_available':False,
        'full_model_memory_admitted':False,'model_integration_admitted':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=readout(args.job_directory)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
