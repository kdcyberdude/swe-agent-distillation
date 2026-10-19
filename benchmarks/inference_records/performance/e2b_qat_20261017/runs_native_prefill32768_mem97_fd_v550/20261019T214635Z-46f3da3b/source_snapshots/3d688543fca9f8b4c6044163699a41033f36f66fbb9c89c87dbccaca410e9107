"""Replace only an unstarted memory98 job with bounded host FD admission."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_prefill32768_mem98_fd_v541'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_prefill32768_mem98_fd_v541')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/native_prefill32768_mem98_v535'
    old_spec, old_job = read(prior/'run_spec.json'), read(prior/'job.json')
    withdrawal = read(prior/'withdrawal_v541.json')
    assert withdrawal['never_launched'] and withdrawal['label'] == old_job['label']
    assert sha(Path(withdrawal['retained_ready_path'])) == withdrawal['manifest_sha256']
    assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/old_job['label']/'launch.json').exists()
    assert all(sha(path) == digest for path, digest in old_job['source_sha256'].items())
    wrapper = ROOT/'benchmarks/training_perf/inference_adk_qat_fd_run.py'
    tests = ROOT/'benchmarks/training_perf/test_inference_adk_qat_fd_run.py'
    PREP.mkdir(); RUNTIME.mkdir(); prepared = RUNTIME/'prepared'; prepared.mkdir()
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    command = [str(ROOT/'benchmarks/.venv/bin/python'), '-B', '-m', 'unittest', '-v',
        'benchmarks.training_perf.test_inference_adk_qat_fd_run']
    begin = time.monotonic()
    with (PREP/'CPU_tests.log').open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=30)
    write(PREP/'CPU_receipt.json', dict(command=command, exit_code=result.returncode,
        wall_seconds=time.monotonic()-begin, scheduling='SCHED_IDLE', uses_GPU=False,
        wrapper_sha256=sha(wrapper), tests_sha256=sha(tests),
        scope='Four CPU-only descriptor-bound, real EMFILE/closure, hard-limit and argument/error-forwarding regressions.'))
    result.check_returncode()
    for name, digest in old_spec['prepared_sources_sha256'].items():
        source = prior/'prepared_sources'/name; assert sha(source) == digest
        target = prepared/name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    original = read(prepared/'run-config.json'); config = deepcopy(original)
    assert original['gpu_memory_utilization'] == .98
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME/'compaction_state'; state.mkdir(); shutil.copyfile(initial, state/'state.json')
    config.update(port=21948, compaction_state_dir=str(state))
    inverse = deepcopy(config); inverse.update({k:original[k] for k in ['port','compaction_state_dir']})
    assert inverse == original
    (prepared/'run-config.json').write_text(json.dumps(config, indent=2)+'\n')
    hashes = {name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name] != old_spec['prepared_sources_sha256'][name]} == {'run-config.json'}
    probes = []
    try:
        for port in range(21948,21954):
            probe = socket.socket(); probe.bind(('127.0.0.1',port)); probes.append(probe)
    finally:
        for probe in probes: probe.close()
    assert shutil.disk_usage(RUNTIME).free >= 64*2**30
    shutil.copytree(prepared, PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Retain this exact small frozen agent source archive.\n!prepared_sources/submission.zip\n')
    policy = ('Same frozen P32768/memory98 QAT/BF16/MTP4 standard verifier/M32/local2D/guardedq5 '
        'DP6/API6/B128/TP1/PP1/context32768/setup16/26CPU/200GiB Docker, original tasks/tools/'
        'prompts/sampling/stopping/caps/seeds and exact14K initial state. All34 executable/helper '
        'files remain byte-identical. Only new host wrapper admits4096soft file descriptors '
        'for768lanes/2560declared demand, retaining inherited hard limit, plus fresh namespaces. '
        'Queue/host/container limits and native GPU-memory/graph profiling, preemption, work, '
        'context/error, numerical, quality, hardware/energy/retention guards remain unchanged. '
        'Do not mask file errors, reduce actors, credit invalid work, change quality margin or '
        'infer equivalence from source identity.')
    decision = ('The shared graph screen lost125actors beforewarmup under inherited1024soft '
        'descriptors. The same live queue limit applies to the unstarted memory98job. Preserve '
        'and withdraw that exact manifest; submit one separately labeled4096-bounded wrapper '
        'candidate after four CPU regressions. Memory98 still tests the original KV-pressure '
        'hypothesis; FD admission is a host resource correction, not a measured GPU gain.')
    limits = ('1800seconds exclusiveGPUs0-5,26CPU/208GiB queue/200GiB Docker;480warmup/120measured. '
        'GPU6excluded,64GiBstartup/16GiBruntime disk guards. No sustained600second/all-ten-minute '
        '>50%, uniformly useful full32K, zero-loss quality or equivalent-quality time/energy claim.')
    write(PREP/'contract.json',dict(policy=policy,decision=decision,limitations=limits))
    write(PREP/'CPU_preparation.json',dict(passed=True,configuration_exact_inverse=True,
        source_pins_verified=len(old_job['source_sha256']),unchanged_frozen_files=len(hashes)-1,
        baseline_GPU_preparation_sha256=sha(prior/'CPU_preparation.json'),
        descriptor_CPU_receipt_sha256=sha(PREP/'CPU_receipt.json'),
        unchanged_model_arithmetic=True,original_preload_45second_gate_reused=True))
    spec = deepcopy(old_spec); spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_prefill32768_mem98_fd_v541'),user_policy=policy+limits)
    write(PREP/'run_spec.json',spec)
    (PREP/'README.md').write_text('# Native P32768/memory98 with bounded host descriptors\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    sources = [Path(__file__),wrapper,tests,prior/'withdrawal_v541.json',prior/'job.json',
        *[p for p in PREP.rglob('*') if p.is_file()],
        BASE/'preparation/fd_admission_v502_cache/CPU_receipt.json',
        BASE/'preparation/graph640_v502_cache/descriptor_exhaustion_diagnostic.json']
    job = deepcopy(old_job); job.update(label='adk-e2b-qat-native-P32768-mem98-fd4096-20261019-v541',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(wrapper),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(p):sha(p) for p in sources}},
        decision=decision+policy+limits)
    write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),
        unchanged_frozen_files=len(hashes)-1,CPU_exit_code=result.returncode,GPU_enqueued=False)))
