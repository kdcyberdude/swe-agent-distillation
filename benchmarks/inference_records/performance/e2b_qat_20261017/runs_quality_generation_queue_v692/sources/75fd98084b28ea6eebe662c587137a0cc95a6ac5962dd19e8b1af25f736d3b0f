"""Freeze one native prefill-budget change from the independently audited best."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/prefill16384_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_prefill16384_v502_cache')


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with path.open('x') as stream: stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    prior = BASE / 'preparation/shared_git_loaded_v504'
    old_spec, old_job = read(prior/'run_spec.json'), read(prior/'job.json')
    closed = read(prior/'closed_audit_v505.json')
    assert closed['valid_short_screen'] and not closed['sustained_600seconds']
    assert all(sha(path) == digest for path, digest in old_job['source_sha256'].items())
    budget_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b-scheduled-budget-CPU-v502-cache-v2'
    receipt = read(budget_job/'receipt.json'); evidence = read(budget_job/'worker/results/scheduled_budget.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out'] and evidence['passed']
    best = next(c for c in evidence['cohorts'] if c['label'] == 'shared_git_v504')
    assert best['ceiling'] == 8192
    assert all(best['per_gpu'][r]['groups']['at_cap']['fraction_of_useful_flops'] > .50 for r in (2,3,4))
    PREP.mkdir(); RUNTIME.mkdir(); prepared = RUNTIME/'prepared'; prepared.mkdir()
    for name, digest in old_spec['prepared_sources_sha256'].items():
        source = prior/'prepared_sources'/name; assert sha(source) == digest
        target = prepared/name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == read(prior/'admission.json')['initial_state_sha256']
    state = RUNTIME/'compaction_state'; state.mkdir(); shutil.copyfile(initial,state/'state.json')
    old_config = read(prepared/'run-config.json'); config = copy.deepcopy(old_config)
    flags = config['vllm_extra_args']; assert flags.count('--max-num-batched-tokens') == 1
    slot = flags.index('--max-num-batched-tokens') + 1; assert flags[slot] == '8192'; flags[slot] = '16384'
    config.update(port=21532, compaction_state_dir=str(state))
    inverse = copy.deepcopy(config); inverse['vllm_extra_args'][slot] = '8192'
    inverse.update({k:old_config[k] for k in ('port','compaction_state_dir')}); assert inverse == old_config
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    for p in prepared.rglob('*.py'): ast.parse(p.read_text())
    hashes = {name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {n for n in hashes if hashes[n] != old_spec['prepared_sources_sha256'][n]} == {'run-config.json'}
    with_all_ports = []
    try:
        for port in range(21532,21538):
            probe = socket.socket(); probe.bind(('127.0.0.1',port)); with_all_ports.append(probe)
    finally:
        for probe in with_all_ports: probe.close()
    assert shutil.disk_usage(RUNTIME).free >= 64*2**30
    shutil.copytree(prepared,PREP/'prepared_sources')
    policy = ('Same audited V504 QAT/BF16/MTP4 standard verifier/M32/local2D/guardedq5, '
        'TP1/PP1/DP6/API6/B128/.95KV/32768ceiling, setup16/26CPU/200GiB Docker, original '
        'actor/tool/input/sampling/stopping/cap policies and byte-exact14K adaptive state. '
        'Only native max-num-batched-tokens8192→16384 and fresh port/state/output paths differ. '
        'All frozen executable sources and seeds are unchanged; reuse their qualified native '
        'preload/two-fork witness. Keep original work/context/error/preemption/hardware/'
        'energy/retention/per-GPU/64GiB-startup/16GiB-runtime guards. No task-quality '
        'margin or600second qualification changes.')
    contract = dict(policy=policy, decision='Exact native-hook token-budget recovery passes12regressions '
        'and conserves all old work. In the audited best, cap-bound steps account for53.02–73.41% '
        'of4090 useful FLOPs, versus the old low-cap-hit cohort that deferred this test. '
        'A larger native chunk can reduce repeated chunk overhead and change projection efficiency. '
        'CPU/query evidence cannot establish its actual gain or memory footprint; one controlled '
        'screen is needed. Current4090 KV peak90.45% makes profile allocation/preemption a real risk. '
        'Preserve failures and reject invalid or slower results; no guard relaxation.',
        cost=dict(gpus=list(range(6)),CPU_threads=26,queue_RAM_GiB=208,Docker_RAM_GiB=200,
                  whole_job_seconds=1800,warmup_seconds=480,measurement_seconds=120),
        limitations='Short dynamic-trajectory screen only. No equivalent-work causal speedup, '
            'uniform full32K occupancy, task-quality or sustained>50% claim.')
    write(PREP/'contract.json',contract); write(PREP/'budget_evidence.json',evidence)
    write(PREP/'CPU_preparation.json',dict(passed=True,baseline_source_pins_verified=len(old_job['source_sha256']),
        configuration_exact_inverse=True,only_changed_prepared_file='run-config.json',
        unchanged_frozen_files=len(hashes)-1,initial_state_sha256=sha(initial),
        budget_receipt=receipt,baseline_preload_reused=read(prior/'admission.json')['CPU503_preload_seconds'],
        reuse_reason='Only GPU serving batch-token budget and namespace change; all actual preload/setup sources, inputs, pip and Git seeds are unchanged.'))
    spec = copy.deepcopy(old_spec); spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_prefill16384_v502_cache'),user_policy=policy+contract['limitations'])
    write(PREP/'run_spec.json',spec)
    sources = [Path(__file__),*[p for p in PREP.rglob('*') if p.is_file()]]
    job = copy.deepcopy(old_job); job.update(label='adk-e2b-qat-shared-git-P16384-20261019-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_shared_git_adk.py'),
            '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(p):sha(p) for p in sources}},
        decision=contract['decision']+policy+contract['limitations'])
    write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),configuration_exact_inverse=True,
        GPU_enqueued=False,actual_new_MFU_claim=False)))
