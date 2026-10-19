"""Prepare the unchanged graph screen with bounded host descriptor admission."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/graph640_fd4096_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_graph640_fd4096_v502_cache')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/graph640_v502_cache'
    old_spec, old_job = read(prior/'run_spec.json'), read(prior/'job.json')
    failed = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/old_job['label']
    receipt = read(failed/'receipt.json')
    assert receipt['exit_code'] == 1 and not receipt['timed_out']
    diagnostic = read(prior/'descriptor_exhaustion_diagnostic.json')
    assert diagnostic['failed_episode_initializations'] == 125
    assert all(not row['entries'] and row['campaign_elapsed_seconds'] < 1 for row in diagnostic['items'])
    gate = BASE/'preparation/fd_admission_v502_cache'
    assert read(gate/'CPU_receipt.json')['exit_code'] == 0
    assert 'Ran 4 tests' in (gate/'CPU_tests.log').read_text() and '\nOK\n' in (gate/'CPU_tests.log').read_text()
    assert all(sha(path) == digest for path, digest in old_job['source_sha256'].items())
    PREP.mkdir(); RUNTIME.mkdir(); prepared = RUNTIME/'prepared'; prepared.mkdir()
    for name, digest in old_spec['prepared_sources_sha256'].items():
        source = prior/'prepared_sources'/name
        assert sha(source) == digest
        target = prepared/name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == read(prior/'CPU_preparation.json')['initial_state_sha256']
    state = RUNTIME/'compaction_state'; state.mkdir(); shutil.copyfile(initial, state/'state.json')
    original = read(prepared/'run-config.json'); config = copy.deepcopy(original)
    config.update(port=21632, compaction_state_dir=str(state))
    inverse = copy.deepcopy(config); inverse.update({k:original[k] for k in ('port', 'compaction_state_dir')})
    assert inverse == original
    (prepared/'run-config.json').write_text(json.dumps(config, indent=2)+'\n')
    hashes = {name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name] != old_spec['prepared_sources_sha256'][name]} == {'run-config.json'}
    for path in prepared.rglob('*.py'):
        ast.parse(path.read_text())
    for port in range(21632, 21638):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', port))
    assert shutil.disk_usage(RUNTIME).free >= 64*2**30
    shutil.copytree(prepared, PREP/'prepared_sources')
    policy = ('Same P16384/CG640 native QAT/BF16/MTP4 standard verifier/M32/local2D/guardedq5 '
        'TP1/PP1/DP6/API6/B128/.95KV/32768ceiling,26CPU/200GiB Docker/setup16, original actor, '
        'tools, inputs, sampling, caps and exact14Kinitial state. All34 executable/helper '
        'files and native compilation config remain byte-identical to the invalid screen. '
        'Only fresh namespaces and a new host entry wrapper admitting softNOFILE4096 differ; '
        'hard/queue/host/container limits are unchanged. No actor lane reduction, error '
        'masking, kernel/dtype/verifier/q5-range, quality-margin or memory-guard change.')
    decision = ('The first graph screen lost125actor lanes during its first0.162seconds to '
        'EMFILE under inheritedsoft1024. Its40.54–40.78% is not a controlled graph comparison. '
        'Four CPU regressions reproduce the old shortage and admit the declared2560FD '
        'launch envelope under a bounded4096worker limit. One corrected current-workload '
        'screen is justified by the original coverage evidence; this is infrastructure '
        'correction, not retry-until-pass. Preserve the failed screen before enqueue. '
        'The P32768runner49% failed its work/preemption gate and is not the baseline.')
    write(PREP/'contract.json', dict(policy=policy, decision=decision,
        cost=dict(gpus=list(range(6)),CPU_threads=26,queue_RAM_GiB=208,Docker_RAM_GiB=200,
            whole_job_seconds=1800,warmup_seconds=480,measurement_seconds=120,host_soft_NOFILE=4096),
        enqueue_gate='Require the original failed-screen CPU closure to complete and all partial/empty attempts to be retained and committed. Recheck live owners, resources, ports, initial state and all pins.',
        limitations='Startup/CPU evidence cannot establish replay, speed, full32K useful occupancy, task quality, sustained600seconds or equivalent-quality whole-job cost. All original error/context/preemption/hardware/energy guards remain.'))
    write(PREP/'CPU_preparation.json', dict(passed=True,exact_config_inverse=True,
        unchanged_executable_helper_files=len(hashes)-1,initial_state_sha256=sha(initial),
        original_GPU_source_pins_verified=len(old_job['source_sha256']),descriptor_tests=read(gate/'CPU_receipt.json'),
        preload_reuse='All actual fork/setup/native executable sources and immutable seeds remain unchanged; reuse the original native preload/two-private-fork witness. New wrapper is host resource admission only.'))
    spec = copy.deepcopy(old_spec)
    spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_graph640_fd4096_v502_cache'),user_policy=policy+decision)
    write(PREP/'run_spec.json', spec)
    sources = [Path(__file__), ROOT/'benchmarks/training_perf/inference_adk_qat_fd_run.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_fd_run.py', prior/'descriptor_exhaustion_diagnostic.json',
        failed/'receipt.json', *[p for p in gate.iterdir() if p.is_file()],
        *[p for p in PREP.rglob('*') if p.is_file()]]
    job = copy.deepcopy(old_job)
    job.update(label='adk-e2b-qat-P16384-CG640-FD4096-20261019-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fd_run.py'),
            '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(p):sha(p) for p in sources}},decision=decision+policy)
    write(PREP/'job.json', job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),GPU_enqueued=False,
        unchanged_executable_helper_files=len(hashes)-1,host_soft_NOFILE=4096)))
