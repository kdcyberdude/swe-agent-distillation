"""Preserve failed CPU292 and verify its completed reports through the correct path."""
import json
import math
from pathlib import Path
import resource
import runpy
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
PREP = HERE/'mtp4_mem95_uni_w480_m120_v291'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS

helper = runpy.run_path(str(HERE/'close_mtp4_positions_v280.py'))
read,sha,copy = (helper[name] for name in ('read','sha','copy'))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    recipe = read(PREP/'closure_job_v292.json')
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/recipe['label']
    receipt,manifest,launch = (read(job/n) for n in ('receipt.json','job.json','launch.json'))
    assert receipt['exit_code']==1 and not receipt['timed_out']
    assert manifest==recipe and manifest['source_sha256']==launch['source_sha256']
    record = BASE/'runs_MTP4_mem95_closure_CPU_v292'
    record.mkdir(exist_ok=True)
    pairs = [(job/n,record/n) for n in ('job.json','launch.json','receipt.json','log.txt')]
    pairs += [(p,record/'source_snapshots'/p.relative_to(job/'sources'))
        for p in (job/'sources').rglob('*') if p.is_file()]
    pairs += [(p,record/'worker'/p.relative_to(job/'worker'))
        for p in (job/'worker').rglob('*') if p.is_file()]
    pairs += [(PREP/n,record/n) for n in ('closed_audit.json','per_gpu_work_v293.json')]
    files = []
    for source,target in pairs:
        copy(source,target)
        files.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,sha256=sha(target)))
    for path,digest in manifest['source_sha256'].items():
        assert sha(job/'sources'/digest)==digest and sha(Path(path))==digest
    closed = read(record/'closed_audit.json')
    per_gpu = read(record/'per_gpu_work_v293.json')
    run = Path(closed['run'])
    correct = BASE/'runs_mtp4_mem95_uni_v291'/run.name
    wrong = BASE/'runs_mtp4_uni_v281'/run.name
    log = (job/'log.txt').read_text()
    assert 'FileNotFoundError' in log and str(wrong/'episode_evidence_index.json') in log
    assert not (wrong/'episode_evidence_index.json').exists()
    assert closed['source_pins_verified']==455 and closed['hardware_artifacts_verified']==21
    assert closed['native_speculation_counter_evidence']['all_six_ranks_exercised']
    assert not closed['valid_short_screen'] and closed['metrics']['context_failures']==1
    assert closed['metrics']['task_errors']==1 and not closed['paired_quality_passed']
    artifacts = {}
    for name,key in (('episode_evidence_index.json','episode_evidence_index'),
            ('context_occupancy_audit.json','context_occupancy')):
        path = correct/name
        assert read(path)==closed[key]
        artifacts[str(path)] = sha(path)
    assert per_gpu['passed'] and len(per_gpu['per_gpu'])==6
    assert {r['rank'] for r in per_gpu['per_gpu']}==set(range(6))
    gpu_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/closed['metrics']['label']
    measurement = read(gpu_job/'worker/measurement.json')
    assert measurement['step_work']['valid'] and measurement['step_work']['invalid_requests']==0
    seconds = measurement['seconds']
    assert seconds==per_gpu['seconds']==120
    peak = sum(BF16_FP32_ACCUM_TFLOPS)*1e12
    for bound in ('lower','upper'):
        fresh = 100*sum(r[bound+'_flops'] for r in per_gpu['per_gpu'])/(seconds*peak)
        assert math.isclose(fresh,measurement['step_work'][bound+'_pct'],rel_tol=1e-12)
        assert fresh==closed['metrics']['observed_step_MFU_pct_'+bound]
    for field,metric in (('uncached_prefill_tokens','uncached_prefill_tokens_per_wall_second'),
            ('sampled_tokens','sampled_tokens_per_wall_second')):
        assert sum(r[field] for r in per_gpu['per_gpu'])/seconds==measurement['step_work'][metric]
    result = dict(retention_passed=True,completed_math_reports_rechecked=True,
        original_CPU_queue_succeeded=False,original_receipt=receipt,
        source_pins_verified=len(manifest['source_sha256']),files=files,
        correct_RUN=str(run),correct_RECORD=str(correct),artifacts=artifacts,
        wrapper_failure='Final audit namespace retained the old V281 record prefix. Both V291 core reports and full attempt retention had completed before the wrapper path lookup failed.',
        original_ledger_valid=True,invalid_request_records=0,measured_short_screen_valid=False,
        measured_context_failures=1,attempts=closed['episode_evidence_index']['attempts'],
        retained_snapshots=closed['episode_evidence_index']['retained_snapshot_count'],
        source_sha256=sha(Path(__file__)),
        scope='Read-only completion verification and exact failed-job/report retention. Original exit1, reader sources, reports and measured context failure remain unchanged. Fresh scalar per-GPU conservation and correct episode/context index identities pass. No repeated inference, overwritten audit, best-result, task-quality or sustained qualification.')
    with (record/'retention_completion_v305.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(retention_passed=True,original_CPU_exit_code=1,
        reports_rechecked=True,source_pins=len(manifest['source_sha256']),files=len(files),
        attempts=result['attempts'],retained_snapshots=result['retained_snapshots'])))
