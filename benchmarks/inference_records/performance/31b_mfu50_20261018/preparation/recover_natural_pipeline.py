"""Recover only completed response evidence after the summary-schema failure."""
import ast
import json
from pathlib import Path

from prepare_partition import ROOT, HERE, PERF, sha, save
from audit_long_context_v2 import frozen, peak
from inference_adk_readout_10m import boards


def recover():
    prior = HERE/'natural_pipeline_closed_audit_v1.json'; audit = json.loads(prior.read_text())
    for name, digest in audit['source_sha256'].items():
        assert sha(Path(name)) == digest, 'Preserve all original failed-run bytes'
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-natural-pipeline-20261018-v1'
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    assert receipt['exit_code'] == 1 and not receipt['timed_out']
    assert (job/'log.txt').read_text().rstrip().endswith("KeyError: 'budget_exhausted'")
    run = Path(audit['run']); summary = json.loads((run/'summary.json').read_text())
    assert summary['completed'] and 'budget_exhausted' not in summary and summary['measured_responses'] == 18
    assert audit['frozen_natural_history_screen_qualified'] is False and all(audit['checks'].values())
    rows = list(map(json.loads, (run/'natural_pipeline/responses.jsonl').read_text().splitlines()))
    bykey = {(r['phase'], r['session']):r for r in rows}
    assert len(rows) == len(bykey) == 18
    phases = ('serial_before', 'isolated6', 'serial_after')
    for name in phases:
        ordered = [bykey[name, i] for i in range(6)]
        assert peak(ordered) == (6 if name == 'isolated6' else 1)
        assert all(frozen(bykey['serial_before', i], row) for i, row in enumerate(ordered))
        m = audit['measurements'][name]
        assert m['hardware']['all_six_DRAM_PCIe_coverage_passed'] and m['power_energy']['min_power_coverage'] >= .995
    old = manifest['source_sha256'][str(PERF/'inference_adk_31b_natural_pipeline.py')]
    original = job/'sources'/old; assert sha(original) == old
    tree = ast.parse((PERF/'inference_adk_31b_natural_pipeline.py').read_text()); removed = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
            keys = {k.arg for k in node.keywords}
            if 'frozen_natural_history_screen_passed' in keys:
                assert next(k.value.value for k in node.keywords if k.arg == 'budget_exhausted') is False
                node.keywords = [k for k in node.keywords if k.arg != 'budget_exhausted']; removed += 1
    assert removed == 1 and ast.dump(tree) == ast.dump(ast.parse(original.read_text()))
    whole = json.loads((job/'whole_job_window.json').read_text())
    whole_power = boards(job/'whole_job_boards.csv', whole['start_monotonic'], whole['end_monotonic'],
        audit['device_provenance']['ordered_visible_UUIDs'])
    assert whole_power['min_power_coverage'] >= .995
    gain = min(audit['measurements'][n]['wall_seconds'] for n in ('serial_before', 'serial_after'))/audit['measurements']['isolated6']['wall_seconds']
    result = dict(independent_frozen_natural_history_evidence_passed=True, original_run_qualified=False,
        original_exit_code=1, original_run_and_failed_audit_preserved=True, collector_shutdown_receipt_complete=False,
        unknown_collector_exit_codes=None, conservative_gain=gain,
        natural_reply_at_least512_tokens_observed=audit['natural_reply_at_least512_tokens_observed'],
        observed_phase_measurements=audit['measurements'], whole_cold_model_power_energy=whole_power,
        whole_cold_model_seconds=whole['end_monotonic']-whole['start_monotonic'],
        fix_only_adds_required_budget_exhausted_summary_field=True,
        cleanup_regression='Five actual native observe_campaign CPU cases now verify all three observer closures and cleanup_after.',
        full_quality_qualified=False, native_agent_SWE_goal_satisfied=False, promoted=False,
        scope='All18 responses, same-engine frozen comparisons, actual singleton/concurrent requests and full observed phase '
              'counters are intact. CPU field fix changes no inference arithmetic. Original collector cleanup receipt is missing; '
              'do not fabricate exits or terminal success. These are short diagnostic observations and numerical admission '
              'evidence only, not qualified whole-run performance or native closed-loop/task-quality evidence.',
        source_sha256={str(p):sha(p) for p in (prior, job/'job.json', job/'receipt.json', job/'whole_job_window.json',
            job/'whole_job_boards.csv', PERF/'inference_adk_31b_natural_pipeline.py',
            PERF/'test_inference_adk_31b_natural_pipeline.py', Path(__file__).resolve())})
    save(HERE/'natural_pipeline_completed_response_recovery_v1.json', result)
    print(json.dumps(dict(completed_response_evidence_passed=True,original_run_qualified=False,conservative_gain=gain)))


if __name__ == '__main__': recover()
