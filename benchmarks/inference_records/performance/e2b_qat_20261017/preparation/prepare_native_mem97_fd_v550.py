"""Use observed native startup bounds for a lower, guarded KV-memory experiment."""
import ast
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
import socket
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_prefill32768_mem97_fd_v550'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_prefill32768_mem97_fd_v550')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/native_prefill32768_mem98_fd_v541'
    failure = read(prior/'closed_startup_failure_v549.json')
    assert failure['startup_failed'] and failure['original_native_memory_guard_preserved']
    assert failure['retained_actor_attempts'] == 0 and not failure['valid_short_screen']
    old_spec, old_job = read(prior/'run_spec.json'), read(prior/'job.json')
    native = BASE/'preparation/native_memory_source_v534/worker_utils.py'
    capture = read(native.parent/'source_capture.json')
    assert sha(native) == capture['sources']['worker_utils.py']['sha256']
    node = next(n for n in ast.parse(native.read_text()).body
        if isinstance(n,ast.FunctionDef) and n.name=='request_memory')
    namespace=dict(math=math,format_gib=lambda n:f'{n/2**30:.4f}')
    exec(compile('from __future__ import annotations\n'+ast.unparse(node),'<installed-request-memory>','exec'),namespace)
    fixtures=[]
    for rank,free,total in [(0,30.82,31.45),(5,30.64,31.43)]:
        assert any(f'cuda:{rank} ({free}/{total} GiB)' in line for line in failure['native_failure_lines'])
        snapshot=NS(total_memory=math.ceil((total+.005)*2**30),
            free_memory=math.floor((free-.005)*2**30),device_=f'scalar-native-rank{rank}')
        requested=namespace['request_memory'](snapshot,NS(gpu_memory_utilization=.97))
        assert requested <= snapshot.free_memory
        snapshot.free_memory=requested-1
        try: namespace['request_memory'](snapshot,NS(gpu_memory_utilization=.97))
        except ValueError: pass
        else: raise AssertionError('Native insufficient-free-memory guard was bypassed')
        fixtures.append(dict(rank=rank,logged_free_GiB=free,logged_total_GiB=total,
            conservative_rounding_buffer_bytes=math.floor((free-.005)*2**30)-requested,
            scope='Rounded retained startup values with adverse0.005GiB rounding. Scalar evidence only; future actual startup must independently pass.'))
    descriptor_cpu=read(prior/'CPU_receipt.json')
    wrapper=ROOT/'benchmarks/training_perf/inference_adk_qat_fd_run.py'
    tests=ROOT/'benchmarks/training_perf/test_inference_adk_qat_fd_run.py'
    assert descriptor_cpu['exit_code']==0 and sha(wrapper)==descriptor_cpu['wrapper_sha256']
    assert sha(tests)==descriptor_cpu['tests_sha256']
    PREP.mkdir();RUNTIME.mkdir();prepared=RUNTIME/'prepared';prepared.mkdir()
    for name,digest in old_spec['prepared_sources_sha256'].items():
        source=prior/'prepared_sources'/name;assert sha(source)==digest
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    original=read(prepared/'run-config.json');config=deepcopy(original)
    assert original['gpu_memory_utilization']==.98
    initial=BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial)=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state=RUNTIME/'compaction_state';state.mkdir();shutil.copyfile(initial,state/'state.json')
    config.update(gpu_memory_utilization=.97,port=21964,compaction_state_dir=str(state))
    inverse=deepcopy(config);inverse.update({k:original[k] for k in ['gpu_memory_utilization','port','compaction_state_dir']})
    assert inverse==original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    hashes={name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name]!=old_spec['prepared_sources_sha256'][name]}=={'run-config.json'}
    probes=[]
    try:
        for port in range(21964,21970):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    shutil.copytree(prepared,PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Retain this exact small frozen agent source archive.\n!prepared_sources/submission.zip\n')
    policy=('Same native P32768 QAT/BF16/MTP4 standard verifier/M32/local2D/guardedq5 '
        'DP6/API6/B128/TP1/PP1/context32768/setup16/26CPU/200GiB Docker with4096host FD bound '
        'and all768actors, original tasks/tools/prompts/sampling/stopping/caps/seeds and exact14K '
        'initial state. Only executor memory fraction0.98->0.97 and fresh namespaces change; '
        'all34 frozen executable/helper files are byte-identical. Preserve native startup free-memory '
        'rejection, non-KV and CUDA graph memory profiling, preemption/work/context/error, numerical, '
        'quality, hardware/energy and retention gates. No unrelated service termination, precision '
        'or verifier change, error suppression, recomputation credit or quality margin.')
    decision=('The0.98trial failed before inference because native5090startup free memory '
        'was30.64/31.43GiB onrank5 and30.82/31.45GiB onrank0. Exact installed request_memory '
        'accepts0.97under conservative rounding of these retained observations and still rejects '
        'one byte below its requirement. This does not prove future admission or safe dynamic '
        'headroom. Test one bounded0.97trial, which allocates more native KV than0.95while '
        'keeping the original memory guard. The0.95P32768invalid ledger remains rejected.')
    limits=('ExclusiveGPUs0-5,26CPU/208GiB queue/200GiB Docker,1800seconds,480warmup/120measured; '
        'GPU6excluded,64GiBstartup/16GiBruntime disk guards. No sustained600second/all-ten-minute '
        '>50%, uniformly useful full32K, zero-loss quality or equivalent-quality time/energy claim.')
    write(PREP/'contract.json',dict(policy=policy,decision=decision,limitations=limits))
    write(PREP/'CPU_preparation.json',dict(passed=True,configuration_exact_inverse=True,
        unchanged_frozen_files=len(hashes)-1,native_startup_guard_preserved=True,
        native_source_sha256=sha(native),native_startup_rounding_fixtures=fixtures,
        descriptor_CPU_reused=str(prior/'CPU_receipt.json'),descriptor_CPU_sha256=sha(prior/'CPU_receipt.json'),
        baseline_preload_45second_gate_reused=True,initial_state_sha256=sha(initial),
        no_new_numerical_or_quality_tolerance=True))
    spec=deepcopy(old_spec);spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_prefill32768_mem97_fd_v550'),user_policy=policy+limits)
    write(PREP/'run_spec.json',spec)
    (PREP/'README.md').write_text('# Native P32768 with97% memory and4096host descriptors\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    sources=[Path(__file__),*[p for p in PREP.rglob('*') if p.is_file()],
        prior/'closed_startup_failure_v549.json',prior/'CPU_receipt.json',native,
        BASE/'preparation/close_mem98_startup_v549.py']
    job=deepcopy(old_job);job.update(label='adk-e2b-qat-native-P32768-mem97-fd4096-20261019-v550',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(wrapper),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(p):sha(p) for p in sources}},decision=decision+policy+limits)
    write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),
        startup_scalar_fixtures=fixtures,unchanged_frozen_files=len(hashes)-1,GPU_enqueued=False)))
