"""Freeze one additional native graph size only after current coverage evidence."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/graph640_v502_cache'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_graph640_v502_cache')


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with p.open('x') as f:f.write(json.dumps(v,indent=2)+'\n')


if __name__=='__main__':
    prior=BASE/'preparation/prefill16384_v502_cache'
    old_spec,old_job=read(prior/'run_spec.json'),read(prior/'job.json')
    closed=read(prior/'closed_audit_P16384_v502_cache.json')
    assert closed['valid_short_screen'] and closed['actual_native_token_budget']==16384
    assert all(sha(p)==h for p,h in old_job['source_sha256'].items())
    cpu=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b-native-graph-coverage-CPU-v502-cache'
    receipt,evidence=read(cpu/'receipt.json'),read(cpu/'worker/results/graph_coverage.json')
    assert receipt['exit_code']==0 and not receipt['timed_out'] and evidence['passed']
    assert evidence['maximum_captured_tokens']==512
    qualifying=[]
    for row in evidence['per_gpu']:
        if row['rank'] not in (0,1,5):continue
        bins=row['bins'];beyond=bins.get('no_committed_prefill_above_limit',{})
        within=bins.get('no_committed_prefill_within_limit',{})
        total=beyond.get('steps',0)+within.get('steps',0)
        if total and beyond.get('steps',0)/total>=.20 and beyond.get('CPU_interval_union_seconds',0)>=20:
            qualifying.append(row['rank'])
    assert len(qualifying)>=2,'Current coverage does not justify another640 capture screen'
    sizes=evidence['captured_sizes'];assert sizes==sorted(set(sizes)) and max(sizes)==512
    combined=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-combined-cache-P16384-20261019-v520'
    assert read(combined/'receipt.json')['exit_code']==0
    assert read(combined/'worker/measurement.json')['step_work']['lower_pct']<50
    PREP.mkdir();RUNTIME.mkdir();prepared=RUNTIME/'prepared';prepared.mkdir()
    for name,h in old_spec['prepared_sources_sha256'].items():
        source=prior/'prepared_sources'/name;assert sha(source)==h
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    initial=BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial)==read(prior/'CPU_preparation.json')['initial_state_sha256']
    state=RUNTIME/'compaction_state';state.mkdir();shutil.copyfile(initial,state/'state.json')
    old_config=read(prepared/'run-config.json');config=copy.deepcopy(old_config)
    flags=config['vllm_extra_args'];assert '--compilation-config' not in flags
    compilation=dict(cudagraph_capture_sizes=sizes+[640],max_cudagraph_capture_size=640)
    flags.extend(['--compilation-config',json.dumps(compilation)])
    config.update(port=21540,compaction_state_dir=str(state))
    inverse=copy.deepcopy(config);del inverse['vllm_extra_args'][-2:]
    inverse.update({k:old_config[k] for k in ('port','compaction_state_dir')});assert inverse==old_config
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    for p in prepared.rglob('*.py'):ast.parse(p.read_text())
    hashes={name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {n for n in hashes if hashes[n]!=old_spec['prepared_sources_sha256'][n]}=={'run-config.json'}
    probes=[]
    try:
        for port in range(21540,21546):
            s=socket.socket();s.bind(('127.0.0.1',port));probes.append(s)
    finally:
        for s in probes:s.close()
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    shutil.copytree(prepared,PREP/'prepared_sources')
    policy=('Same qualified P16384 QAT/BF16/nativeMTP4 standard verifier/M32/local2D/guardedq5 '
        'TP1/PP1/DP6/API6/B128/.95KV/32768ceiling, setup16/26CPU/200GiB Docker, original '
        'actor/tool/input/sampling/stopping/cap policies and exact14Kinitial state. '
        'Only native compilation config preserves all57sizes and adds640(max640), plus '
        'fresh namespaces. No new kernel/dtype/verifier or q5 guard change. Native graph '
        'padding may activate an existing qualified branch; padded work earns no MFU. '
        'All executable/preload sources and seeds remain unchanged.')
    contract=dict(policy=policy,decision='Current source-verified coverage, after four CPU regressions '
        'and original work conservation, finds at least20% no-committed-prefill steps above512 '
        'and20seconds CPU interval union on at least two5090ranks. Native target MTP4 can admit '
        '128*5=640tokens; remaining compatibility guards still apply. Prior V149 was slower '
        'under GPU-ngram/older host supply without the present MTP4/P16384/q5 policy. '
        'Revisit once using only one additional size, not the prior four. CPU evidence cannot '
        'prove actual gain or memory cost; one controlled screen is needed.',
        cost=dict(gpus=list(range(6)),CPU_threads=26,queue_RAM_GiB=208,Docker_RAM_GiB=200,
            whole_job_seconds=1800,warmup_seconds=480,measurement_seconds=120),
        risks='New graph-pool allocation may shrink already-tight4090KV capacity; padding may '
            'cost more than replay saves. Preserve preemption/context/error/64GiB-startup/'
            '16GiB-runtime guards, source/seed/hardware/energy/retention/per-GPU checks and '
            'all failures. No quality margin or600second exception.',
        limitations='No causal speedup, full32K occupancy, quality or sustained>50% claim before qualification.')
    write(PREP/'contract.json',contract);write(PREP/'coverage_evidence.json',evidence)
    write(PREP/'CPU_preparation.json',dict(passed=True,configuration_exact_inverse=True,
        unchanged_frozen_files=len(hashes)-1,qualifying_ranks=qualifying,
        initial_state_sha256=sha(initial),prior_source_pins_verified=len(old_job['source_sha256']),
        compilation_config=compilation,CPU_coverage_receipt=receipt,
        preload_reuse='All actual preload/setup sources, inputs and seeds remain byte-identical to the qualified24.73second native two-fork witness; GPU compilation only changes.'))
    spec=copy.deepcopy(old_spec);spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_graph640_v502_cache'),user_policy=policy+contract['risks']+contract['limitations'])
    write(PREP/'run_spec.json',spec)
    files=[Path(__file__),*[p for p in PREP.rglob('*') if p.is_file()]]
    job=copy.deepcopy(old_job);job.update(label='adk-e2b-qat-P16384-CG640-20261019-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_shared_git_adk.py'),
            '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(p):sha(p) for p in files}},
        decision=contract['decision']+policy+contract['risks']+contract['limitations'])
    write(PREP/'job.json',job);print(json.dumps(dict(prepared=True,pins=len(job['source_sha256']),GPU_enqueued=False)))
