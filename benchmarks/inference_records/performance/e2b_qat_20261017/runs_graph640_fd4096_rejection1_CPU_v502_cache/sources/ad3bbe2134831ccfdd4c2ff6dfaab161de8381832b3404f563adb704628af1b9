"""Prepare a native MTP ADK screen only after both committed witnesses pass."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CONTROL = HERE.parent/'native_uni_after_firmware_v190'
WITNESS = HERE.parent/'mtp_committed_positions_v255'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp_uni_v253')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    witnesses = read(WITNESS/'closed_audit.json')
    assert witnesses['committed_positions_qualified'] and len(witnesses['per_architecture']) == 2
    for row in witnesses['per_architecture']:
        assert row['committed_positions_qualified'] and row['exit_code'] == 0
        assert row['reconciliation']['completed_requests'] == 5
        assert row['reconciliation']['original_cache_and_emitted_tokens_independently_reconciled']
    job = read(CONTROL/'job.json')
    assert all(sha(Path(path)) == digest for path, digest in job['source_sha256'].items())
    for arch in ('sm120', 'sm89'):
        witness_job = read(WITNESS/f'{arch}_job.json')
        assert all(sha(Path(path)) == digest for path, digest in witness_job['source_sha256'].items())
    assistant = read(HERE.parent/'gemma4_mtp_assistant_v237/effective_token_ID_audit_v244.json')
    assert assistant['completed'] and assistant['static_text_MTP_compatible']
    for row in assistant['files']:
        path = Path(assistant['directory'])/row['name']
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']

    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared'
    shutil.copytree(CONTROL/'prepared_sources', prepared)
    state = RUNTIME/'compaction_state'
    state.mkdir()
    for target in (state/'state.json', HERE/'compaction_state_initial.json'):
        shutil.copyfile(CONTROL/'compaction_state_initial.json', target)
        assert sha(target) == sha(CONTROL/'compaction_state_initial.json')
    spec = read(CONTROL/'run_spec.json')
    modules = ['inference_adk_qat_mtp_scheduler.py', 'inference_adk_qat_spec_scheduler.py',
        'inference_adk_qat_mtp_worker.py']
    for name in modules:
        source = ROOT/'benchmarks/training_perf'/name
        shutil.copyfile(source, prepared/name)
        spec['prepared_sources_sha256'][name] = sha(source)
    # Mount immutable assistant bytes separately from retained source files.
    # This only extends the original Docker argv with one read-only mount.
    benchmark = prepared/'benchmark.py'
    original_benchmark = benchmark.read_text()
    needle = "            '-v', f\"{c['model_dir']}:/model:ro\","
    replacement = "            '-v', "+repr(assistant['directory']+':/assistant:ro')+",\n"+needle
    assert original_benchmark.count(needle) == 1
    patched = original_benchmark.replace(needle, replacement)
    assert patched.replace(replacement, needle) == original_benchmark
    compile(patched, str(benchmark), 'exec')
    benchmark.write_text(patched)
    config_path = prepared/'run-config.json'
    config = read(config_path)
    original = read(CONTROL/'prepared_sources/run-config.json')
    flags = config['vllm_extra_args']
    scheduler_index = flags.index('--scheduler-cls')+1
    extension_index = flags.index('--worker-extension-cls')+1
    assert flags[scheduler_index] == 'inference_adk_qat_mmap_scheduler.MmapObservedScheduler'
    assert flags[extension_index] == 'inference_adk_qat_local2d.Local2DWorkerExtension'
    flags[scheduler_index] = 'inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
    flags[extension_index] = 'inference_adk_qat_mtp_worker.MtpWorkerExtension'
    flags += ['--speculative-config', json.dumps(dict(method='mtp', model='/assistant',
        num_speculative_tokens=2, quantization=None, rejection_sample_method='standard'))]
    config.update(port=20953, compaction_state_dir=str(state))
    restored = dict(config, port=original['port'], compaction_state_dir=original['compaction_state_dir'],
        vllm_extra_args=list(flags[:-2]))
    restored['vllm_extra_args'][scheduler_index] = original['vllm_extra_args'][scheduler_index]
    restored['vllm_extra_args'][extension_index] = original['vllm_extra_args'][extension_index]
    assert restored == original
    config_path.write_text(json.dumps(config, indent=2)+'\n')
    spec.update(prepared=str(prepared), records=str(BASE/'runs_mtp_uni_v253'),
        step_observer_source='inference_adk_qat_mtp_scheduler.py',
        assistant={key:assistant[key] for key in ('directory', 'revision', 'files')},
        mtp_committed_witness=str(WITNESS/'closed_audit.json'),
        mtp_committed_witness_sha256=sha(WITNESS/'closed_audit.json'))
    for name in ('run-config.json', 'benchmark.py'):
        spec['prepared_sources_sha256'][name] = sha(prepared/name)
    spec['user_policy'] = ('Original V190 QAT/BF16/local2D/uni/V2/async DP6/API6/B128/P8192/setup8, '
        'actor tools/sampling,32K/adaptive compaction and exact initial learned16K bytes. '
        'Add the verified native BF16 Gemma4 assistant with two MTP drafts and standard verification, '
        'the independently qualified committed-position target ledger and transparent native-call hooks. '
        'Read-only assistant mount; original target weights/tokenizer unchanged.480s warmup+120s '
        'unprofiled measurement,24CPU/188GiB Docker/208GiB queue RAM,1800s whole-job deadline. '
        'Retain all wall/energy costs, credit only committed target FLOPs. No task-quality, '
        'zero-loss non-inferiority, sustained600s or >50% qualification from this screen.')
    write(HERE/'run_spec.json', spec)
    shutil.copytree(prepared, HERE/'prepared_sources')
    write(HERE/'CPU_launcher_regression.json', dict(result='6 passed in0.13s',
        command='uv run --offline --no-project --python /usr/bin/python3 --with pytest python -B -m pytest -q '
            'benchmarks/training_perf/test_inference_adk_qat_mtp_adk.py',
        scope='Fail before startup on changed assistant/witness bytes, failed native architecture, '
            'synthetic verification or unqualified ledger.38 committed-position/runtime tests also pass.'))
    write(HERE/'admission_decision.json', dict(scope=spec['user_policy'],
        cost='Exclusive physical GPUs0–5 only,24CPU/208GiB queue and188GiB Docker;1800s whole-job bound.',
        decision='Test whether native MTP amortizes target-model decode launches in the actual loaded '
            'ADK workload. Reuse the closed V190 control; preserve all original task and sampling settings.',
        cheaper_evidence='Native compatibility and committed-position accounting pass on both GPU types. '
            'Those eager single-GPU calls cannot establish graph/DP6/HTTP/tool/compaction throughput or '
            'include memory, communication, scheduling and synchronization costs under supplied load.',
        quality='No task-quality claim follows from standard verification, raw acceptance or short '
            'witnesses. Existing paired accuracy and zero-loss statistical protocols remain binding. '
            'Preserve all failures and original references; no margin change or promotion.',
        baseline_configuration_identity_except_declared_MTP_and_namespace=True,
        assistant_mount_only_benchmark_patch=True, witnesses=witnesses))
    job.update(label='adk-e2b-qat-MTP2-uni-setup8-b128-w480-m120-20261018-v253',
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_adk.py'),
            '--spec', str(HERE/'run_spec.json'), '--output', '{output}'], decision=spec['user_policy'])
    added = [Path(__file__), HERE/'run_spec.json', HERE/'admission_decision.json',
        HERE/'CPU_launcher_regression.json', HERE/'compaction_state_initial.json', WITNESS/'closed_audit.json',
        ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_adk.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_mtp_adk.py',
        *[ROOT/'benchmarks/training_perf'/name for name in modules],
        *[path for path in (HERE/'prepared_sources').rglob('*') if path.is_file()]]
    job['source_sha256'].update({str(path): sha(path) for path in added})
    write(HERE/'job.json', job)
    print(job['label'], len(job['source_sha256']))
