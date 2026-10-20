"""Prepare one MTP4 KV-capacity screen without changing arithmetic or accounting."""
import ast
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import types
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CONTROL = HERE.parent/'mtp4_uni_w480_m120_v281'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp4_mem95_uni_v291')
PORT = 21091


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    job = read(CONTROL/'job.json')
    assert all(sha(Path(p)) == digest for p, digest in job['source_sha256'].items())
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job['label']
    receipt = read(queue/'receipt.json')
    measurement = read(queue/'worker/measurement.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert not measurement['step_work']['valid'] and measurement['step_work']['invalid_requests'] == 1408
    assert not measurement['campaign_error'] and not measurement['observed_task_errors']
    assert not measurement['observed_context_failures']
    run = Path(read(queue/'worker/campaign_location.json')['directory'])
    record = BASE/'runs_mtp4_uni_v281'/run.name
    server = read(record/'server_config.json')['server_command']
    assert server.count('--gpu-memory-utilization') == 1
    assert server[server.index('--gpu-memory-utilization')+1] == '0.9'
    native = read(CONTROL/'native_preemption_readout_v290.json')
    assert not native['original_step_work_valid'] and not native['performance_claim_qualified']
    assert sha(record/'vllm_native_recovered.log') == native['native_log_sha256']
    launch = read(queue/'launch.json')
    assert launch['gpus'] == list(range(6)) and len(launch['uuids']) == 6
    maxima = collections.defaultdict(int)
    with (run/'performance/boards.csv').open() as stream:
        for row in csv.DictReader(stream):
            maxima[row['uuid']] = max(maxima[row['uuid']], int(row['vram_used_bytes']))
    inventory_command = ['nvidia-smi','--id='+','.join(launch['uuids']),
        '--query-gpu=uuid,memory.total','--format=csv,noheader,nounits']
    inventory = subprocess.check_output(inventory_command, text=True, timeout=15)
    totals = {u.strip():int(m.strip())*2**20 for u,m in csv.reader(inventory.splitlines())}
    assert set(totals) == set(launch['uuids']) == set(maxima)
    headroom = []
    for rank, uuid in enumerate(launch['uuids']):
        extra = .05*totals[uuid]
        remaining = totals[uuid]-maxima[uuid]-extra
        assert remaining > 2*2**30
        headroom.append(dict(rank=rank,uuid=uuid,physical_total_bytes=totals[uuid],
            observed_480warm_120measure_peak_bytes=maxima[uuid],
            estimated_additional_KV_budget_bytes=extra,estimated_remaining_bytes=remaining))
    # Read only the final complete metrics payload, retaining the exact inspected row.
    metrics = run/'performance/server_metrics.jsonl'
    with metrics.open('rb') as stream:
        stream.seek(max(0,metrics.stat().st_size-2_000_000))
        stream.readline()
        tail = stream.read().splitlines()
    last = next(json.loads(line) for line in reversed(tail) if 'metrics' in json.loads(line))
    preemptions = {rank:sum(value for key,value in last['metrics'].items()
        if key.startswith('vllm:num_preemptions_total{') and f'engine="{rank}"' in key) for rank in range(6)}
    assert preemptions == {0:0,1:0,2:0,3:31,4:0,5:0}
    write(HERE/'capacity_evidence_CPU.json',dict(passed=True,control_ledger_valid=False,
        preemptions=preemptions,last_metrics_row=last,headroom=headroom,
        boards_sha256=sha(run/'performance/boards.csv'),inventory_command=inventory_command,
        inventory_stdout=inventory,
        limitation='Adding0.05 of physical VRAM is a budget estimate, not a measured candidate peak or guarantee. Existing480warm/120s peaks leave over2GiB after that estimate on every card. Native preemptions are confined to rank3. No qualified control MFU or causal attribution.'))
    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared'
    shutil.copytree(CONTROL/'prepared_sources',prepared)
    original = read(CONTROL/'prepared_sources/run-config.json')
    assert original['gpu_memory_utilization'] == .9
    state = RUNTIME/'compaction_state'
    state.mkdir()
    for target in (state/'state.json',HERE/'compaction_state_initial.json'):
        shutil.copyfile(CONTROL/'compaction_state_initial.json',target)
        assert sha(target) == sha(CONTROL/'compaction_state_initial.json')
    config = copy.deepcopy(original)
    config.update(gpu_memory_utilization=.95,port=PORT,compaction_state_dir=str(state))
    restored = copy.deepcopy(config)
    for name in ('gpu_memory_utilization','port','compaction_state_dir'):
        restored[name] = original[name]
    assert restored == original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    # Execute the unchanged native-config binding with ADK construction stubbed.
    module = types.ModuleType('adk_submission')
    module.VllmConfig = lambda **kwargs: kwargs
    class Server:
        def __init__(self, config, **kwargs):
            self.config = config
    module.VllmServer = Server
    module.discover_adapters = lambda *args, **kwargs: types.SimpleNamespace(adapters={})
    swe = types.ModuleType('swegemma.config')
    swe.ALLOWED_ADAPTER_EXTENSIONS = ()
    tree = ast.parse((prepared/'runtime.py').read_text())
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == 'server_objects')
    namespace = dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(prepared/'runtime.py'),'exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':module,'swegemma.config':swe}):
        old, _ = namespace['server_objects'](original)
        new, _ = namespace['server_objects'](config)
    assert new.config['gpu_memory_utilization'] == .95
    inverse = new.config|dict(gpu_memory_utilization=.9)
    assert inverse == old.config
    tree = ast.parse((prepared/'benchmark.py').read_text())
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == 'docker_command')
    namespace = dict(Path=Path,IMAGE='gemma-swe-adk-perf:0.30.0-split-v1')
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(prepared/'benchmark.py'),'exec'),namespace)
    submission = prepared/'mini-swe-submission'
    assert config['agent_profile'] == 'mini-swe' and config['submission_dir'] is None and submission.is_dir()
    docker = namespace['docker_command'](config|dict(submission_dir=str(submission)),
        prepared,RUNTIME/'CPU_argv_only','unused-mtp4-mem95-probe')
    assert docker[docker.index('--cpus')+1] == '24' and docker[docker.index('--memory')+1] == '188g'
    assert docker[docker.index('--gpus')+1] == '"device=0,1,2,3,4,5"'
    assert sum(str(x).endswith(':/assistant:ro') for x in docker) == 1
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',PORT))
    spec = read(CONTROL/'run_spec.json')
    assert spec['warmup_seconds'] == 480 and spec['measurement_seconds'] == 120 and not spec['kernel_profile']
    spec.update(prepared=str(prepared),records=str(BASE/'runs_mtp4_mem95_uni_v291'))
    spec['prepared_sources_sha256']['run-config.json'] = sha(prepared/'run-config.json')
    spec['user_policy'] = ('Original V281 native MTP4/QAT/BF16/local2D/V2/uni/async DP6/API6/B128/P8192/setup8 '
        'and exact initial16K state. Change only GPU-memory-utilization0.90->0.95 and fresh port/state/records namespace '
        'to test observed rank3 KV preemption. Target/draft/attention/accumulation, standard verifier, hooks, canonical '
        'useful-work arithmetic, actor tasks/tools/sampling,32K and all sources stay unchanged. Original V281 ledger '
        'remains INVALID; no relabeling or qualified control MFU.480s warmup+120s unprofiled measurement, '
        '24CPU/188GiB Docker/208GiB queue RAM/1800s whole-job cap, exclusive GPUs0–5 and no GPU6. '
        'All assistant/rejected/scheduling costs stay in elapsed time/energy. Require valid original ledger and '
        'independent closed audit. No task-quality, causal speedup,600s/all-ten-minute or >50% qualification from preparation.')
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_qat_mtp_adk import validate_inputs
    validate_inputs(spec,draft_tokens=4)
    write(HERE/'pre_admission_CPU.json',dict(passed=True,config_identity_except_KV_budget_namespace=True,
        actual_runtime_function_kwargs=new.config,Docker_argv=docker,port_bind_close_passed=True,port=PORT,
        benchmark_sha256=sha(prepared/'benchmark.py'),runtime_sha256=sha(prepared/'runtime.py'),
        assistant_and_MTP4_witness_validated=True,
        scope='Actual unchanged server_objects binding with ADK construction mocked, actual Docker argv function and local socket bind/close. No container, GPU context or model startup. Existing numerical/runtime/accounting gates are reused unchanged.'))
    write(HERE/'run_spec.json',spec)
    shutil.copytree(prepared,HERE/'prepared_sources')
    write(HERE/'admission_decision.json',dict(scope=spec['user_policy'],
        decision='One bounded native-KV capacity screen; inspect whether the measured accounting invalidity/preemptions disappear. Do not change ledger gates or label V281 a pass.',
        cost='Exclusive physical GPUs0–5,24CPU/208GiB queue/188GiB Docker,1800s whole-job deadline.',
        cheaper_evidence='V279 real two-architecture native MTP4 witnesses and CPU binding/source identity checks preserve arithmetic. They cannot predict loaded KV occupancy, preemptions, dynamic target work, physical-memory peaks, energy or throughput. A real bounded ADK window is required.',
        quality='Original paired zero-loss protocol and fixed precision/numerical gates remain unchanged; no accuracy or serving promotion.'))
    job.update(label='adk-e2b-qat-MTP4-mem95-uni-setup8-b128-w480-m120-20261018-v291',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp4_adk.py'),
            '--spec',str(HERE/'run_spec.json'),'--output','{output}'],decision=spec['user_policy'])
    added = [Path(__file__),HERE/'run_spec.json',HERE/'admission_decision.json',HERE/'capacity_evidence_CPU.json',
        HERE/'pre_admission_CPU.json',HERE/'compaction_state_initial.json',CONTROL/'native_preemption_readout_v290.json',
        HERE.parent/'native_preemption_readout_v290.py',
        *[p for p in (HERE/'prepared_sources').rglob('*') if p.is_file()]]
    job['source_sha256'].update({str(p):sha(p) for p in added})
    assert all(sha(Path(p)) == digest for p,digest in job['source_sha256'].items())
    write(HERE/'job.json',job)
    print(json.dumps(dict(label=job['label'],source_pins=len(job['source_sha256']),CPU_binding_passed=True)))
