"""Freeze one native memory-fraction change after the rejected P32768 screen."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import socket

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/native_prefill32768_mem98_v535'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_prefill32768_mem98_v535')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    prior = BASE / 'preparation/native_prefill32768_v527'
    old_spec, old_job = read(prior/'run_spec.json'), read(prior/'job.json')
    rejection = read(prior/'closed_rejection_v532.json')
    assert rejection['qualification_rejected'] and not rejection['valid_short_screen']
    assert rejection['qualified_MFU_pct'] is None and rejection['forensic_checks_completed']
    assert rejection['source_pins_verified'] == 871
    assert read(prior/'CPU_v532_receipt.json')['exit_code'] == 0
    assert read(prior/'CPU_v531_receipt.json')['exit_code'] == 1
    assert all(sha(path) == digest for path, digest in old_job['source_sha256'].items())
    gate_dir = BASE/'preparation/native_memory_source_v534'
    gate = read(gate_dir/'gate.json')
    assert gate['passed'] and gate['native_startup_guard_preserved']
    assert gate['native_graph_memory_deduction_preserved'] and gate['native_non_KV_deduction_preserved']
    assert not gate['torch_imported'] and not gate['model_loaded']
    for name, row in read(gate_dir/'source_capture.json')['sources'].items():
        assert sha(gate_dir/name) == row['sha256']
    PREP.mkdir(); RUNTIME.mkdir(); prepared = RUNTIME/'prepared'; prepared.mkdir()
    for name, digest in old_spec['prepared_sources_sha256'].items():
        source = prior/'prepared_sources'/name; assert sha(source) == digest
        target = prepared/name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    original = read(prepared/'run-config.json'); config = deepcopy(original)
    assert config['gpu_memory_utilization'] == .95
    flags = config['vllm_extra_args']
    assert flags[flags.index('--max-num-batched-tokens')+1] == '32768'
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME/'compaction_state'; state.mkdir(); shutil.copyfile(initial, state/'state.json')
    config.update(gpu_memory_utilization=.98, port=21940, compaction_state_dir=str(state))
    inverse = deepcopy(config)
    inverse.update({k: original[k] for k in ['gpu_memory_utilization', 'port', 'compaction_state_dir']})
    assert inverse == original
    (prepared/'run-config.json').write_text(json.dumps(config, indent=2)+'\n')
    for path in prepared.rglob('*.py'):
        ast.parse(path.read_text())
    hashes = {name: sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name] != old_spec['prepared_sources_sha256'][name]} == {'run-config.json'}
    probes = []
    try:
        for port in range(21940, 21946):
            probe = socket.socket(); probe.bind(('127.0.0.1', port)); probes.append(probe)
    finally:
        for probe in probes:
            probe.close()
    assert shutil.disk_usage(RUNTIME).free >= 64*2**30
    shutil.copytree(prepared, PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Retain this exact small frozen agent source archive.\n!prepared_sources/submission.zip\n')
    policy = ('Native P32768 control with only executor memory fraction0.95->0.98 and fresh '
        'port/state/output namespaces. All34 frozen executable/helper files, QAT/BF16 KV/MTP4 '
        'standard verifier/M32/local2D/guardedq5, DP6/API6/TP1/PP1/B128/context32768, '
        'setup16/26CPU/200GiB Docker, exact14K initial state and original tasks/tools/prompts/'
        'sampling/stopping/caps are unchanged. Retain default native memory/graph profiling, '
        'startup free-memory rejection, original preemption/work/context/error/numerical/'
        'quality/hardware/energy/retention guards and all failures. No quantization, verifier, '
        'error suppression, recomputation credit, quality margin or cache change.')
    decision = ('P32768 was rejected with149invalid request observations on4090ranks3/4, '
        'whose interior KV usage reached99.95/99.82% and preemption counters rose1->4/0->1. '
        'Final DP0 KV memory fell15.58->14.56GiB versusP16384. Exact installed scalar logic '
        'shows fraction0.95->0.98 conditionally adds0.955GiB requested on5090/0.720GiB on4090 '
        'with native startup and graph deductions intact. This may reduce KV pressure while '
        'retaining larger useful batches; actual admission, capacity, preemptions, work validity '
        'and performance require one loaded screen. No safe-headroom or gain prediction.')
    limitations = ('Short dynamic-trajectory screen:480warmup/120measured seconds. No causal '
        'equivalent-work speedup, uniformly useful full32K occupancy, zero-loss task quality, '
        '600second/all-ten-minute>50% or equivalent-quality time/energy qualification.')
    write(PREP/'contract.json', dict(policy=policy, decision=decision, limitations=limitations,
        cost=dict(gpus=list(range(6)), CPU_threads=26, queue_RAM_GiB=208, Docker_RAM_GiB=200,
            whole_job_seconds=1800, warmup_seconds=480, measurement_seconds=120)))
    write(PREP/'CPU_preparation.json', dict(passed=True, configuration_exact_inverse=True,
        baseline_source_pins_verified=len(old_job['source_sha256']), unchanged_frozen_files=len(hashes)-1,
        only_changed_prepared_file='run-config.json', initial_state_sha256=sha(initial),
        native_memory_source_gate_sha256=sha(gate_dir/'gate.json'),
        native_startup_guard_preserved=True, native_graph_memory_profiling_preserved=True,
        baseline_preload_reused=read(prior/'CPU_preparation.json')['baseline_preload_reused'],
        reuse_reason='Only GPU memory allocation and namespaces change; CPU-only setup/preload '
            'executables, inputs and native pip/Git seeds are byte-identical. Original45second bound retained.'))
    spec = deepcopy(old_spec)
    spec.update(prepared=str(prepared), prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_prefill32768_mem98_v535'), user_policy=policy+limitations)
    write(PREP/'run_spec.json', spec)
    (PREP/'README.md').write_text('# Native P32768 with98% executor memory\n\n'+decision+'\n\n'+policy+'\n\n'+limitations+'\n')
    sources = [Path(__file__), *[p for p in PREP.rglob('*') if p.is_file()],
        *[p for p in gate_dir.iterdir() if p.is_file()], prior/'closed_rejection_v532.json',
        prior/'CPU_v531_receipt.json', prior/'CPU_v532_receipt.json',
        prior/'memory_observation_v533.json', prior/'RESULTS.md']
    job = deepcopy(old_job)
    job.update(label='adk-e2b-qat-native-P32768-mem98-20261019-v535',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),
            str(ROOT/'benchmarks/training_perf/inference_adk_qat_shared_git_adk.py'),
            '--spec', str(PREP/'run_spec.json'), '--output', '{output}'],
        source_sha256={**old_job['source_sha256'], **{str(path): sha(path) for path in sources}},
        decision=decision+policy+limitations)
    write(PREP/'job.json', job)
    print(json.dumps(dict(prepared=True, source_pins=len(job['source_sha256']),
        configuration_exact_inverse=True, unchanged_frozen_files=len(hashes)-1, GPU_enqueued=False)))
