"""Freeze a single native token-budget increase after audited work and KV source gates."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import socket

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/native_prefill32768_v527'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_prefill32768_v527')

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')

if __name__=='__main__':
    prior=BASE/'preparation/prefill16384_v502_cache'
    old_spec,old_job=read(prior/'run_spec.json'),read(prior/'job.json')
    closed=read(prior/'closed_audit_P16384_v502_cache.json')
    assert closed['valid_short_screen'] and closed['source_pins_verified']==819
    assert not closed['metrics']['context_failures'] and not closed['metrics']['task_errors']
    assert all(sha(path)==digest for path,digest in old_job['source_sha256'].items())
    kv=BASE/'preparation/native_hybrid_capacity_v525'
    gate,receipt=read(kv/'gate.json'),read(kv/'CPU_receipt.json')
    assert gate['passed'] and receipt['exit_code']==0 and not receipt['timed_out']
    assert gate['async_PP1_sliding_reservation_plateaus_at_budget16384']
    assert not gate['torch_imported'] and not gate['model_loaded'] and gate['DCP_guard_preserved']
    native=read(prior/'per_gpu_work_P16384_v502_cache.json')
    assert {r['rank'] for r in native['per_gpu']}==set(range(6))
    assert all(r['admitted_token_budget']['ceiling']==16384 and
        r['admitted_token_budget']['steps_at_cap']>0 for r in native['per_gpu'])
    PREP.mkdir();RUNTIME.mkdir();prepared=RUNTIME/'prepared';prepared.mkdir()
    for name,digest in old_spec['prepared_sources_sha256'].items():
        source=prior/'prepared_sources'/name;assert sha(source)==digest
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    original=read(prepared/'run-config.json');config=deepcopy(original)
    flags=config['vllm_extra_args'];assert flags.count('--max-num-batched-tokens')==1
    slot=flags.index('--max-num-batched-tokens')+1;assert flags[slot]=='16384';flags[slot]='32768'
    initial=BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial)=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state=RUNTIME/'compaction_state';state.mkdir();shutil.copyfile(initial,state/'state.json')
    config.update(port=21932,compaction_state_dir=str(state))
    inverse=deepcopy(config);inverse['vllm_extra_args'][slot]='16384'
    inverse.update({k:original[k] for k in ['port','compaction_state_dir']});assert inverse==original
    assert 'combined_snapshot_cache' not in config
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    for path in prepared.rglob('*.py'):ast.parse(path.read_text())
    hashes={name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {n for n in hashes if hashes[n]!=old_spec['prepared_sources_sha256'][n]}=={'run-config.json'}
    probes=[]
    try:
        for port in range(21932,21938):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    shutil.copytree(prepared,PREP/'prepared_sources')
    policy=('Same audited native P16384 QAT/BF16/MTP4 standard verifier/M32/local2D/guardedq5, '
        'TP1/PP1/DP6/API6/B128/.95KV/32768 combined ceiling, setup16/26CPU/200GiB Docker, '
        'original actor/tools/inputs/prompts/sampling/stopping/caps and exact14K initial state. '
        'Only native max-num-batched-tokens16384->32768 and fresh port/state/output namespace differ. '
        'All34 executable/helper files and original native pip/Git/compiler seeds are unchanged; '
        'reuse the qualified native preload/two-private-fork witness and its original45second '
        'readiness limit. Keep original work/context/error/preemption/numerical/quality/retention/'
        'hardware/energy/64GiB startup/16GiB runtime guards. No precision or cache change.')
    decision=('The independently audited control reaches its16K admitted-token cap on every rank '
        '(22-51fully-contained steps/rank/120s). CPU525 executes six exact installed KV methods '
        'and proves the PP1/async/V2 worst-case sliding reservation already saturates at32K '
        'by budget16K. This removes a linear-extrapolation assumption, not the actual memory risk: '
        'activation/workspace memory can still increase and4090live KV fractions were high. '
        'A larger native batch may improve useful projection work and reduce chunk overhead, '
        'but no speedup or memory headroom is forecast. One bounded loaded screen is required; '
        'reject invalid/slower results and retain failures. Combined snapshot cache is not promoted.')
    limits=('Short120second dynamic-trajectory screen after480second warmup. No equivalent-work '
        'causal speedup, uniformly useful full32K occupancy, task quality or600second/all-ten-minute50% claim.')
    write(PREP/'contract.json',dict(policy=policy,decision=decision,limitations=limits,
        cost=dict(gpus=list(range(6)),CPU_threads=26,queue_RAM_GiB=208,Docker_RAM_GiB=200,
            whole_job_seconds=1800,warmup_seconds=480,measurement_seconds=120)))
    write(PREP/'CPU_preparation.json',dict(passed=True,baseline_source_pins_verified=819,
        configuration_exact_inverse=True,only_changed_prepared_file='run-config.json',
        unchanged_frozen_files=len(hashes)-1,initial_state_sha256=sha(initial),
        native_KV_source_gate=str(kv/'gate.json'),native_KV_source_gate_sha256=sha(kv/'gate.json'),
        native_KV_source_receipt=receipt,
        baseline_preload_reused=read(prior/'CPU_preparation.json')['baseline_preload_reused'],
        reuse_reason='Only GPU token budget and namespaces change. Original CPU-only preload/setup executable bytes, inputs and native pip/Git seed identities are unchanged.'))
    spec=deepcopy(old_spec);spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_prefill32768_v527'),user_policy=policy+limits)
    write(PREP/'run_spec.json',spec)
    (PREP/'README.md').write_text("""# Native 32K scheduling-budget screen

This candidate changes the audited native control's batch-token budget from 16,384 to 32,768. The combined snapshot cache was slower in its audited short screen and is excluded. All 34 frozen executable/helper files, model and assistant weights, BF16 KV, native MTP4 standard verifier, M32/local2D/guardedq5, B128/API6/DP6, task and sampling policies remain identical. The 32,768 combined context ceiling is unchanged. The original 14K adaptive state is byte exact in a fresh namespace.

CPU525 executed six exact installed methods without Torch or a model. For PP1/async/V2, worst-case sliding reservation already reaches the context cap at a 16K scheduling budget. This does not establish actual GPU memory headroom: workspace allocations may increase, and the control has high live KV fractions on 4090s. The existing memory, preemption, context, numerical and quality gates remain. Every rank reaches the control's 16K cap; a loaded GPU screen is needed to measure any gain.

The cost bound is 1,800 seconds on exclusive physical GPUs 0-5, 26 CPUs and 208 GiB queue RAM, with 200 GiB Docker RAM, 480 seconds warmup and 120 seconds measured. GPU6 is excluded. The original 45-second native preload bound and 64/16 GiB startup/runtime disk margins remain. CPU-only bootstrap and two-fork gates are reused because their sources and inputs are unchanged. No quality margin or tolerance changes.

Track useful MFU, native-step prefill/sampled output, completed-call throughput, board power and energy, DRAM/PCIe, context and task failures, actual token budget, KV capacity and preemptions over the original intervals. A short dynamic-trajectory result cannot establish sustained 600-second/all-ten-minute >50%, useful uniformly full32K occupancy, causal speedup, task quality or equivalent-quality job time/energy.
""")
    sources=[Path(__file__),*[p for p in PREP.rglob('*') if p.is_file()],
        prior/'closed_audit_P16384_v502_cache.json',prior/'per_gpu_work_P16384_v502_cache.json',
        kv/'gate.json',kv/'CPU_receipt.json',kv/'observations.json',kv/'RESULTS.md',
        ROOT/'benchmarks/training_perf/inference_adk_kv_capacity_source.py']
    sources += list((kv/'native_sources').glob('*'))
    job=deepcopy(old_job);job.update(label='adk-e2b-qat-native-P32768-20261019-v527',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_shared_git_adk.py'),
            '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(path):sha(path) for path in sources}},
        decision=decision+policy+limits)
    write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),
        configuration_exact_inverse=True,unchanged_frozen_files=len(hashes)-1,GPU_enqueued=False)))
