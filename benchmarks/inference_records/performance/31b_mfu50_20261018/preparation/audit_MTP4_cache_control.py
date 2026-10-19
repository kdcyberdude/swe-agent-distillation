"""Regrade all cold-cache controls and require the original frozen comparisons."""
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT, HERE, PERF, sha, save
from MTP4_cache_canary_audit import audit_phase
from audit_long_context_v2 import frozen
from inference_adk_31b_mtp4_cache_control import PHASES, phase_spec, seed_rows
from inference_adk_readout_10m import boards


def same(rows, reference):
    return len(rows) == len(reference) and all(frozen(a, b) and all(
        a['reply']['choices'][0][k] == b['reply']['choices'][0][k] for k in ('text', 'finish_reason'))
        for a, b in zip(rows, reference, strict=True))


def decide(phases, positive, negative):
    checks = dict(all_three_phases_present=set(phases) == set(PHASES))
    if not checks['all_three_phases_present']:
        return dict(checks=checks, controlled_cache_effect_qualified=False)
    checks.update(A1_original_canary=phases['A1']['initialization_and_native_MTP_proof_qualified'],
        A2_original_canary=phases['A2']['initialization_and_native_MTP_proof_qualified'],
        all_cached_choices_retained=all(r.get('independent_cached_choices_retained') for r in phases.values()),
        A1_matches_original_cold_source=same(phases['A1']['raw_first_responses'], positive),
        A2_matches_original_cold_source=same(phases['A2']['raw_first_responses'], positive),
        A1_A2_frozen=same(phases['A1']['raw_first_responses'], phases['A2']['raw_first_responses']),
        B_matches_original_failed_source=same(phases['B']['raw_first_responses'], negative),
        B_reproduces_original_case340_loss=phases['B']['native_correct_candidate_incorrect'] == [dict(dataset='gsm8k', index=340)])
    return dict(checks=checks, controlled_cache_effect_qualified=all(checks.values()))


def audit():
    source = Path(__file__).resolve()
    dependencies = [source, HERE/'MTP4_cache_canary_audit.py', PERF/'inference_adk_31b_mtp4_cache_control.py',
        HERE/'audit_long_context_v2.py', HERE/'audit_cast_quality.py']
    for path in dependencies:
        archive = HERE/'audit_sources'/(sha(path)+'.py')
        if archive.exists(): assert archive.read_bytes() == path.read_bytes()
        else: archive.write_bytes(path.read_bytes())
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-MTP4-cache-control-20261019-v1'
    if not (job/'receipt.json').exists():
        print(json.dumps(dict(closed=False, pending=True))); return
    receipt = json.loads((job/'receipt.json').read_text())
    manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
    path = HERE/'MTP4_cache_control_spec_v1.json'
    assert sha(path) == manifest['source_sha256'][str(path)]
    spec = json.loads(path.read_text())
    root = job/'worker'
    result = json.loads((root/'cache_control_result.json').read_text()) if (root/'cache_control_result.json').exists() else {}
    report = dict(closed=True, receipt=receipt, phases={}, controlled_cache_effect_qualified=False,
        promoted=False, full_quality_qualified=False, native_task_quality_qualified=False,
        sustained_50pct_qualified=False, goal_complete=False,
        scope='Predeclared cached-choice A/B/A diagnostic. Reproduction must match original source '
              'tokens/text/finish/top5/5e-4 across cold processes. Cache inputs and final choices are '
              'checked; this does not locate the first divergent internal operation, establish full '
              'functional/task quality, or qualify native600s/whole-job improvement.')
    read = lambda p:list(map(json.loads, p.read_text().splitlines()))
    runs = []
    for phase in PHASES:
        location = root/phase/'worker/campaign_location.json'
        if not location.exists(): continue
        run = Path(json.loads(location.read_text())['directory']); runs.append((phase, run))
        try:
            code = result.get('phases', {}).get(phase, {}).get('exit_code')
            evidence = audit_phase(job, run, spec, code, receipt['timed_out'])
            records = json.loads((run/'cache_control_after_canary.json').read_text())
            actual = {r['relative']:r for r in records}
            expected = seed_rows(phase_spec(spec, phase))
            assert len(actual) == len(records) == len(expected) == 130
            normalize = lambda v:{k:x for k,x in v.items() if k not in ('time_taken_ms', 'triton_cache_hash')}
            checks = []
            for row in expected:
                observed = actual[row['relative']]
                current = run/row['relative']
                assert sha(current) == observed['sha256']
                assert json.loads(current.read_text()) == observed['value']
                checks.append(normalize(observed['value']) == normalize(row['value']))
            evidence['independent_cached_choices_retained'] = all(checks)
            steps = read(run/'request_pipeline_steps.jsonl')
            useful = [r for r in steps if r['total_tokens']]
            assert useful and all(not r['isolated'] and r['speculative'] and r['token_budget'] == 1024
                and r['pipeline_batches'] == 7 and len(r['scheduled']) == 1 for r in useful)
            report['phases'][phase] = evidence
        except Exception as error:
            report['phases'][phase] = dict(audit_failure=type(error).__name__+': '+str(error))
    try:
        def original(name):
            source_audit = json.loads((HERE/name).read_text())
            return read(Path(source_audit['run'])/'mtp_bootstrap/responses.jsonl')
        positive = original('MTP4_native_closed_audit_v2.json')
        negative = original('MTP4_isolated_history_closed_audit_v2.json')
        if all('raw_first_responses' in r for r in report['phases'].values()):
            decision = decide(report['phases'], positive, negative)
            report.update(decision)
            report['controlled_cache_effect_qualified'] &= receipt['exit_code'] == 0 and not receipt['timed_out']
        whole = json.loads((job/'whole_job_window.json').read_text())
        report['whole_cold_model_seconds'] = whole['end_monotonic']-whole['start_monotonic']
        report['whole_cold_model_power_energy'] = boards(job/'whole_job_boards.csv', whole['start_monotonic'], whole['end_monotonic'], spec['serving_gpu_uuids'])
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
    report['source_sha256'] = {str(p):sha(p) for p in dependencies+[path, job/'job.json', job/'receipt.json']}
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job, HERE.parent/'MTP4_cache_control_v1/queue')
    for phase, run in runs: retain(run, HERE.parent/'MTP4_cache_control_v1'/phase/'run')
    save(HERE/'MTP4_cache_control_closed_audit_v1.json', report)
    print(json.dumps(dict(closed=True, observed_phases=list(report['phases']),
        controlled_cache_effect_qualified=report['controlled_cache_effect_qualified'], audit_failure=report.get('audit_failure'))))


if __name__ == '__main__': audit()
