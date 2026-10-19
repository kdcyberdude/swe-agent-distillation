"""Independently audit the prospective12-lane/1K native singleton screen."""
from partial_prefill_discarded_audit import audit_discarded
from inference_31b_progress_audit import controls as control_progress,native as native_progress
from collections import Counter
import json
import runpy
from pathlib import Path
import traceback

from prepare_partition import ROOT, HERE, PERF, save, sha
from audit_long_context_v2 import frozen
from progress_native_canary_audit import audit_phase
from prefill_first_frozen_audit import analyze_native as frozen_audit
from MTP4_decode_pairs_native_audit import analyze_native as native_audit
from inference_adk_31b_mtp4_cache_control import seed_rows
from MTP4_pairs_CPU_protocol_audit_v2 import audit_protocol

LABEL = 'adk-31b-progress-native-20261019-v1'


def cache_choices(run, spec):
    expected = {'Gemma4Model': [], 'Gemma4MTP': []}
    for row in seed_rows(spec):
        parts = Path(row['relative']).parts
        model = 'Gemma4MTP' if parts[4].startswith('5fae2126') else 'Gemma4Model'
        expected[model].append(dict(relative=str(Path(*parts[-2:])), value=row['value']))
    source = run/'kernel_choice_input.json'
    assert json.loads(source.read_text()) == expected
    seeds = [json.loads(p.read_text()) for p in (run/'kernel_choice_seeds').glob('*.json')]
    assert Counter(r['model'] for r in seeds) == {'Gemma4Model': 6, 'Gemma4MTP': 1}
    normalize = lambda v: {k: x for k, x in v.items() if k not in ('time_taken_ms', 'triton_cache_hash')}
    paths = set()
    for row in seeds:
        assert row['input_sha256'] == sha(source) and row['native_content_keys_preserved']
        relative = Path(row['cache']).relative_to('/kaggle/working')
        assert relative.parts[:4] == ('cache', 'vllm', 'torch_compile_cache', 'torch_aot_compile')
        assert '..' not in relative.parts and relative.parts[-1] == 'inductor_cache'
        assert row['entries'] == len(expected[row['model']])
        for entry in expected[row['model']]:
            path = run/relative/entry['relative']
            assert normalize(json.loads(path.read_text())) == normalize(entry['value'])
            paths.add(str(path.relative_to(run)))
    return dict(retained=True, seed_witnesses=seeds, distinct_seeded_paths=len(paths),
        scope='Known validated content-keyed choices retained in new native roots. Unused seeded entries are not proof of consumption; no compiled binary is substituted. Exact frozen/public gates independently test outputs.')


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt = json.loads((job/'receipt.json').read_text())
    manifest = json.loads((job/'job.json').read_text())
    spec_path = HERE/'progress_native_spec_v1.json'
    assert sha(spec_path) == manifest['source_sha256'][str(spec_path)]
    spec = json.loads(spec_path.read_text())
    for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
    location = job/'worker/campaign_location.json'
    attempts = sorted((Path(spec['prepared'])/'runs').glob('*'))
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else attempts[0] if len(attempts) == 1 else None
    report = dict(closed=True, receipt=receipt, run=str(run), short_progress_native_qualified=False,
        full_quality_qualified=False, native_task_quality_qualified=False, sustained_50pct_qualified=False,
        native_agent_SWE_final_goal_satisfied=False, promoted=False)
    try:
        assert run is not None
        report['public_canary'] = audit_phase(job, run, spec, receipt['exit_code'], receipt['timed_out'])
        report['frozen_histories'] = frozen_audit(job, run, spec)
        assert report['frozen_histories']['qualified'], report['frozen_histories'].get('audit_failure')
        reference = Path(spec['cache_pinned_frozen_reference'])
        assert sha(reference) == spec['cache_pinned_frozen_reference_sha256']
        left = json.loads(reference.read_text())['responses']
        right = json.loads((run/'natural_pipeline/serial_before.json').read_text())['responses']
        assert len(left) == len(right) == 6
        cross = all(frozen(a, b) and all(a['reply']['choices'][0][k] == b['reply']['choices'][0][k]
            for k in ('text', 'finish_reason')) for a, b in zip(left, right, strict=True))
        report['cross_configuration_frozen_passed'] = cross
        assert cross
        report['cache_choices'] = cache_choices(run, spec)
        expected=json.loads(json.loads((HERE/'value_columns_backend_installed_CPU_v2.json').read_text())['stdout'].splitlines()[-1])['witness']['candidate_kernel_source_sha256']
        snapshots={}
        for edge in ('before','after_frozen','after'):
            rows=json.loads((run/('value_columns_'+edge+'.json')).read_text())['results']
            assert len(rows)==6 and {r['rank'] for r in rows}==set(range(6))
            assert all(r['installed'] and r['native_delegate'] and r['value_parts']==4 and r['fixed_for_entire_engine']
                and r['candidate_kernel_source_sha256']==expected for r in rows)
            if edge!='before':assert all(r['selected_host_launches']>0 and any(shape[2]==2 for shape in r['selected_shapes']) for r in rows)
            snapshots[edge]=rows
        for name,digest in spec['value_columns_bundle_sha256'].items():assert sha(Path(spec['scheduler_module']).parent/name)==digest
        report['attention_runtime_witnesses']=snapshots
        report['discarded_draft_work']=audit_discarded(run,spec)

        config = json.loads((run/'server_config.json').read_text())['vllm_extra_args']
        assert config[config.index('--max-num-seqs')+1] == '12'
        assert config[config.index('--max-num-batched-tokens')+1] == '2048'
        assert config[config.index('--max-num-scheduled-tokens')+1] == '1024'
        memories = {}
        for edge in ('before', 'after'):
            memory = json.loads((run/'native_mtp4_lanes12'/(edge+'_KV.json')).read_text())['results']
            assert {r['rank'] for r in memory} == set(range(6))
            assert all(r['max_requests'] == 12 and r['capacity'] == 2048 and r['max_in_flight_tokens'] == 14336
                and not r['hybrid_disabled'] and r['num_blocks'] > 0 and r['groups'] for r in memory)
            memories[edge] = memory
        report['actual_KV_pool'] = memories
        steps = [json.loads(line) for line in (run/'request_pipeline_steps.jsonl').read_text().splitlines()]
        assert steps and all(r['engine_capacity'] == 2048 and r['native_scheduled_token_capacity'] == 1024
            and r['max_requests'] == 12 and r['pipeline_batches'] == 7 for r in steps)
        native = [r for r in steps if r['phase'] == 'MTP4_native_ADK12' and r['total_tokens']]
        assert native and max(r['running'] for r in native) > 6
        report['maximum_actual_native_running_requests'] = max(r['running'] for r in native)
        report['transport_protocol'] = audit_protocol(run)
        report['native_diagnostic'] = native_audit(job, run, spec)
        report['control_progress']=control_progress(run)
        report['native_progress']=native_progress(run,json.loads((run/'summary.json').read_text()))
        assert report['native_progress']==json.loads((run/'mfu_progress_native_gate.json').read_text())
        assert all(row['type']!='invalid' for row in map(json.loads,(run/'mfu_step_progress.jsonl').read_text().splitlines()))
        assert sha(Path(spec['prepared'])/'runtime.py')==spec['prepared_sources_sha256']['runtime.py']

        report['short_progress_native_qualified'] = bool(report['public_canary']['initialization_and_native_MTP_proof_qualified']
            and report['frozen_histories']['qualified'] and report['native_diagnostic']['qualified']
            and receipt['exit_code'] == 0 and not receipt['timed_out'])
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
        report['audit_traceback'] = traceback.format_exc()
    sources = [Path(__file__).resolve(), HERE/'progress_native_canary_audit.py', HERE/'MTP4_decode_pairs_native_audit.py',
        HERE/'MTP4_pairs_CPU_frozen_audit.py', HERE/'prefill_first_frozen_audit.py', HERE/'partial_prefill_discarded_audit.py', HERE/'MTP4_isolated_history_work_audit.py', PERF/'inference_31b_fixed_window.py',PERF/'inference_31b_progress_audit.py',PERF/'inference_31b_step_work.py',PERF/'inference_31b_progress_ids.py']
    for source in sources:
        archive = HERE/'audit_sources'/(sha(source)+'.py')
        if archive.exists(): assert archive.read_bytes() == source.read_bytes()
        else: archive.write_bytes(source.read_bytes())
    sources += [HERE/'MTP4_pairs_CPU_protocol_audit_v2.py',HERE/'MTP4_pairs_CPU_native_queue_constructor_CPU_v1.json']
    report['kernel_fixed_for_all_phases']=True
    report['matched_kernel_speedup_qualified']=False
    report['auditor_sources_sha256'] = {str(p): sha(p) for p in sources}
    save(HERE/'progress_native_closed_audit_v1.json', report)
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'progress_native_v1/queue')
    if run is not None: retain(run,HERE.parent/'progress_native_v1/run')
    print(json.dumps(dict(closed=True, qualified=report['short_progress_native_qualified'],
        failure=report.get('audit_failure'), run=str(run))))


if __name__ == '__main__':
    audit()
