"""Freeze fresh native A/A and selected MTP1 quality/energy recipes before either run."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
HERE = BASE/'preparation'
CODE = ROOT/'benchmarks/training_perf'
PLAN = HERE/'MTP1_quality_mem96_goal45_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')
sys.path.insert(0, str(CODE))
from gpu_queue import validate
from inference_adk_qat_mtp1_adk import validate_inputs
from inference_adk_qat_quality import inputs


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


def main():
    prior = HERE/'native_MTP1_P32768_CG640_mem97_wm3_fd_v502_cache'
    closed = read(prior/'closed_audit_v502_cache.json')
    assert closed['valid_short_screen'] and closed['metrics']['observed_step_MFU_pct_lower'] > 45
    assert not any(closed['campaign_preemptions_by_rank'].values())
    assert not closed['full_campaign_context_failures'] and not closed['metrics']['campaign_task_errors']
    assert closed['actual_native_MTP_depth'] == 1 and closed['prefix_cache']['APC_enabled_all_six']
    original_protocol = HERE/'prospective_MTP1_quality_energy_v502_cache/protocol.json'
    selected = read(original_protocol)
    assert selected['selected_candidate_serving_spec_sha256'] == sha(prior/'run_spec.json')
    assert selected['positive_loss_margin'] == 0 and not selected['retry_until_pass']
    test_log = Path('/tmp/gemma-mtp1-quality-energy-mem96-goal45-tests.log')
    assert '9 passed' in test_log.read_text()
    shutil.copyfile(test_log, PLAN/'CPU_worker_audit_tests.log')
    write(PLAN/'CPU_worker_audit_tests.json', dict(passed=True, tests=9, GPU_initialized=False,
        worker_tests_sha256=sha(CODE/'test_inference_adk_qat_mtp1_quality_energy.py'),
        audit_tests_sha256=sha(CODE/'test_inference_adk_qat_mtp1_quality_mem96_audit.py')))
    quality = read(HERE/'quality_MTP2_native_control_v692/run_spec.json')
    control = HERE/'quality_native_AA_v710'
    initial = HERE/'host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    policy = ('The original sustained native1 attempt exited1 before server readiness and before any benchmark/model request or MFU interval: GPU5had30.44/31.43GiBfree but native.97reservation requested30.48GiB. Preserve that exact failed run and its original source/receipt. The sole candidate serving change is native gpu_memory_utilization.97->.96 on all six engines, with fresh namespaces. Rounded logged values imply about.27GiBstartup headroom onGPU5; actual startup remains guarded. No native guard bypass, desktop/service/GPU6 change, context/output-cap reduction, precision/weight/math/sampling/task-weight change. Same native1/BF16assistant/standard/V2uni/async/M32/local2D/q5/P32768/CG640/.03watermark/TP1PP1DP6API6/B128/setup16/26CPU200GiBDocker/32Kcombined ceiling and original model/position/numerical proofs. The old.97quality pass1096/120/18 remains historical; it is not relabeled as.96quality. Select and freeze new.96candidate and one fresh original nativeA/A recipe before either generates. Evaluate all original1501items with original routing,T0seed42and512/1024/128caps, original grader/checkpoint/prompts and APCall-sixreadbacks. Original fixed floors1088/1319,115/164,18/18cannotlower or be replaced by freshA/A. No positive loss margin, selective regrading, pooling or retry until pass. Retain original paired intervals and population uncertainty separately. Two exclusiveGPUs0-5 fullquality jobs,26CPU208GiBqueue/1800seach; AAoriginal12CPU64GiBDocker/serial-per-replica, candidate26CPU200GiBDocker/B128. Same four-counter whole-child board-energy observer; host energy/parent imports/queue wait excluded. Two independent CPU1/6GiB/600s closures and24GiBdisk guards. Preserve all outcomes/partial failures and FIFO/owners. Only independently qualified.96quality can support subsequent sustained600s/all-ten-minute>45 qualification. No goal or equivalent-quality energy-saving claim follows from preparation.')
    specs = {}
    ancestors = {}
    jobs = {}
    for role, source, name, port in [
        ('reference', control, 'quality_native_AA_energy_mem96_goal45_v502_cache', 24048),
        ('candidate', prior, 'quality_MTP1_energy_mem96_goal45_v502_cache', 24064)]:
        prep = HERE/name;prep.mkdir(exist_ok=False)
        runtime = RUNTIME/('prepared_'+name);runtime.mkdir(exist_ok=False)
        prepared = runtime/'prepared';prepared.mkdir()
        original = read(source/'run_spec.json')
        config_before = read(source/'prepared_sources/run-config.json')
        for filename, expected in original['prepared_sources_sha256'].items():
            path = source/'prepared_sources'/filename;assert sha(path) == expected
            target = prepared/filename;target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        state = runtime/'compaction_state';state.mkdir();shutil.copyfile(initial, state/'state.json')
        config = deepcopy(config_before);config.update(port=port, compaction_state_dir=str(state))
        if role=='candidate':config['gpu_memory_utilization']=.96
        inverse = deepcopy(config);inverse.update({k:config_before[k] for k in ('port','compaction_state_dir')})
        inverse['gpu_memory_utilization']=config_before['gpu_memory_utilization']
        assert inverse == config_before
        (prepared/'run-config.json').write_text(json.dumps(config, indent=2)+'\n')
        hashes = {filename:sha(prepared/filename) for filename in original['prepared_sources_sha256']}
        assert {k for k in hashes if hashes[k] != original['prepared_sources_sha256'][k]} == {'run-config.json'}
        shutil.copytree(prepared, prep/'prepared_sources')
        (prep/'.gitignore').write_text('# Exact maintained source bundle.\n!prepared_sources/submission.zip\n')
        spec = deepcopy(original)
        spec.update(prepared=str(prepared), prepared_sources_sha256=hashes,
            records=str(BASE/('runs_'+name)), warmup_seconds=0, measurement_seconds=600,
            refill_tasks=False, replicated_lanes=False, user_policy=policy)
        if role == 'candidate':
            spec['quality'] = deepcopy(quality['quality'])
            spec['prospective_quality_diagnostic_reference'] = deepcopy(quality['prospective_quality_diagnostic_reference'])
            validate_inputs(spec)
        assert spec['quality']['mode'] == role
        inputs(spec['quality'])
        for item in spec['quality']['datasets']:
            assert sha(item['path']) == item['sha256']
        probes = []
        try:
            for number in range(port, port+6):
                probe = socket.socket();probe.bind(('127.0.0.1',number));probes.append(probe)
        finally:
            for probe in probes:probe.close()
        write(prep/'run_spec.json', spec)
        write(prep/'CPU_preparation.json', dict(passed=True, role=role,
            ancestor=str(source), ancestor_spec_sha256=sha(source/'run_spec.json'),
            configuration_exact_inverse=True, only_config_changes=['port','compaction_state_dir']+(['gpu_memory_utilization'] if role=='candidate' else []),
            unchanged_prepared_helpers=len(hashes)-1, actual_frozen_input_validation_passed=True,
            initial_state_sha256=sha(initial), GPU_job_submitted=False))
        specs[role] = prep;ancestors[role] = read(source/'job.json')
    write(PLAN/'prospective_decision.json', dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        user_target_MFU_percent=45, comparison='strictly greater than',
        architecture_history_reference_sha256=sha(original_protocol),
        original_native1_architecture_spec_sha256=sha(prior/'run_spec.json'),
        original_quality_floors=selected['minimum_correct'], positive_loss_margin=0,
        candidate_has_no_full_quality_result=True, both_fresh_recipes_frozen_before_generation=True,
        reference_spec_sha256=sha(specs['reference']/'run_spec.json'),
        candidate_spec_sha256=sha(specs['candidate']/'run_spec.json'),
        original_reference_replacement=False, retry_until_pass=False, decision=policy))
    (PLAN/'README.md').write_text('# Native-one quality and energy for the updated >45% target\n\n'+policy+'\n')
    common = [Path(__file__), CODE/'inference_adk_qat_mtp1_quality_energy.py',
        CODE/'inference_adk_quality_energy.py', CODE/'energy.py',
        CODE/'test_inference_adk_qat_mtp1_quality_energy.py',
        CODE/'inference_adk_qat_mtp1_quality_mem96_audit.py',
        CODE/'test_inference_adk_qat_mtp1_quality_mem96_audit.py',
        HERE/'audit_quality_v705.py', original_protocol,
        *[p for p in PLAN.rglob('*') if p.is_file()],
        *[p for prep in specs.values() for p in prep.rglob('*') if p.is_file()]]
    added = {str(path):sha(path) for path in common}
    for role, prep in specs.items():
        old = ancestors[role]
        for filename, expected in old['source_sha256'].items():
            assert sha(filename) == expected, filename
        job = deepcopy(old)
        token = 'native-AA' if role == 'reference' else 'native-MTP1'
        job.update(label=f'adk-e2b-qat-{token}-quality-energy-mem96-goal45-20261020-v502-cache',
            command=[str(ROOT/'benchmarks/.venv/bin/python'), str(CODE/'inference_adk_qat_mtp1_quality_energy.py'),
                     '--spec', str(prep/'run_spec.json'), '--output', '{output}'],
            source_sha256={**old['source_sha256'], **added}, decision=policy)
        validate(job);write(prep/'job.json', job);jobs[role] = job
    audit_ancestor = read(control/'audit_job_v710.json')
    for role, prep in specs.items():
        audit = deepcopy(audit_ancestor)
        token = 'native-AA' if role == 'reference' else 'native-MTP1'
        audit.update(label=f'adk-e2b-qat-{token}-quality-energy-mem96-goal45-audit-CPU-20261020-v502-cache',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_mtp1_quality_mem96_audit.py'),
                     '--prep',str(prep),'--output','{output}'],
            source_sha256={**audit_ancestor['source_sha256'], **jobs[role]['source_sha256'],
                **{str(p/'job.json'):sha(p/'job.json') for p in specs.values()}},
            decision='CPU1/6GiB/600s after the matching full-quality GPUterminal0. Preserve every original '
                'frozen request/rank/token/usage/cap/source/completeness/grade/APC/numerical guard. Reconcile '
                'four raw energy snapshots, exact queued helper source and complete child duration. '
                'Original score floors and uncertainty remain; no regrading, retry or promotion from a failed score.')
        validate(audit);write(prep/'audit_job.json', audit)
    assert shutil.disk_usage(RUNTIME).free >= 24*2**30
    print(json.dumps(dict(prepared=True, GPU_jobs_submitted=False, fresh_quality_runs=2,
        CPU_tests=9, native1_model_helpers_unchanged=True, candidate_memory_fraction=.96,
        source_pins={role:len(job['source_sha256']) for role, job in jobs.items()})))


if __name__ == '__main__':
    main()
