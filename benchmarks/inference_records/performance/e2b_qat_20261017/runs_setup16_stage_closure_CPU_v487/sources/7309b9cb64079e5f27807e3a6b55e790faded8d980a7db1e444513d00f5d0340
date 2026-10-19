"""Freeze stage observation of the unchanged setup16 actor/model workload."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/loaded_setup_profile_v484'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_setup16_stage_profile_v486')


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    prior = BASE / 'preparation/host_supply_restored_v476'
    old_job, old_spec = read(prior / 'job_v476.json'), read(prior / 'run_spec_v476.json')
    assert all(sha(p) == h for p, h in old_job['source_sha256'].items())
    closed = read(prior / 'closed_audit_v478.json')
    supply_job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b-setup16-supply-CPU-20261019-v482'
    assert read(supply_job / 'receipt.json')['exit_code'] == 0
    supply = read(supply_job / 'worker/results/supply.json')
    assert closed['source_pins_verified'] == 736 and supply['slots'] == 16
    RUNTIME.mkdir(); prepared = RUNTIME / 'prepared'; prepared.mkdir()
    for name, digest in old_spec['prepared_sources_sha256'].items():
        source = prior / 'prepared_sources' / name
        assert sha(source) == digest
        target = prepared / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    observer = ROOT / 'benchmarks/training_perf/inference_adk_setup_stages.py'
    shutil.copyfile(observer, prepared / observer.name)
    runtime = prepared / 'runtime.py'; before = runtime.read_text()
    old = '    with setup:\n'
    new = ('    from inference_adk_setup_stages import observe_setup\n'
           '    with observe_setup(episode, evaluator.sandbox, agent_runner), setup:\n')
    assert before.count(old) == 1
    runtime.write_text(before.replace(old, new))
    assert runtime.read_text().replace(new, old) == before
    state = RUNTIME / 'compaction_state'; state.mkdir()
    initial = prior / 'compaction_state_initial.json'
    shutil.copyfile(initial, state / 'state.json')
    before_config = read(prepared / 'run-config.json'); config = copy.deepcopy(before_config)
    config.update(port=21486, compaction_state_dir=str(state))
    inverse = copy.deepcopy(config)
    for key in ('port', 'compaction_state_dir'): inverse[key] = before_config[key]
    assert inverse == before_config
    (prepared / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    for file in prepared.rglob('*.py'): ast.parse(file.read_text())
    with socket.socket() as probe: probe.bind(('127.0.0.1', 21486))
    hashes = {name: sha(prepared / name) for name in [*old_spec['prepared_sources_sha256'], observer.name]}
    assert {n for n in old_spec['prepared_sources_sha256'] if hashes[n] != old_spec['prepared_sources_sha256'][n]} == {'runtime.py', 'run-config.json'}
    contract = dict(cost=dict(GPUs=list(range(6)), CPU_threads=26, queue_RAM_GiB=208,
        Docker_RAM_GiB=200, whole_job_seconds=1800, warmup_seconds=480, measurement_seconds=120,
        startup_disk_GiB=64, runtime_disk_GiB=16, extra_observer_records_per_actor=9),
        evidence=dict(setup_slot_busy_fraction=supply['fraction_of_slot_capacity_busy'],
            setup_hold_seconds_median=supply['acquired_setup_hold_seconds_median'],
            host=closed['host']),
        why_expensive='The unchanged16-slot run keeps slots98.0percent busy but median holds grow to9.35s, '
            'with56.28percent some I/O pressure and23.50average host cores. Existing serial three-task '
            'CPU timings cannot attribute loaded wall cost; aggregate hold/counter evidence cannot '
            'separate extraction, installation, baseline Git work and between-stage dispatch gaps. '
            'Real loaded stage spans are required before another concurrency/cache change.',
        policy='Keep V476 original QAT/BF16/MTP4 standard verifier/M32/local2D/guardedq5, '
            'DP6/API6/B128/P8192/.95KV/32K ceiling,26CPU/setup16/200GiB, original actor/tool/input/'
            'sampling/stopping/caps and byte-exact14K adaptive initial state. Add first-call native '
            'setup timing/resource observation only; venv_start remains outside the setup gate.',
        gates='Four CPU forwarding/exception/restoration/gate-order tests, then frozen-image preload '
            'and two real private async setup forks before GPU admission. Preserve all original '
            'work/context/error/counter/energy/retention gates, including partial failures.',
        limits='Diagnostic120second screen, not a serving speedup or600second/quality qualification. '
            'Resource counters include process/reaped children; between-stage gaps are not removable '
            'CPU idle or proof of an I/O cause. No data sharing, cache semantics or grading changes.')
    write(PREP / 'prospective_contract_v484.json', contract)
    proof = dict(passed=True, runtime_exact_inverse=True, config_exact_inverse=True,
        changed_sources=['runtime.py', 'run-config.json'], added_source=observer.name,
        initial_state_sha256=sha(initial), sources=len(hashes), CPU_witness_pending=True,
        prior_GPU_receipt=read(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / old_job['label'] / 'receipt.json'))
    write(PREP / 'CPU_preparation_v484.json', proof)
    shutil.copytree(prepared, PREP / 'prepared_sources')
    spec = copy.deepcopy(old_spec)
    spec.update(prepared=str(prepared), prepared_sources_sha256=hashes,
        records=str(BASE / 'runs_setup16_stage_profile_v486'), user_policy=contract['policy'] + contract['limits'])
    write(PREP / 'run_spec_v486.json', spec)
    paths = [Path(__file__), observer, ROOT / 'benchmarks/training_perf/test_inference_adk_setup_stages.py',
        ROOT / 'benchmarks/training_perf/inference_adk_setup_stage_witness.py',
        PREP / 'native_source_capture.json', PREP / 'agent_runner.py', PREP / 'container_setup.py',
        PREP / 'prospective_contract_v484.json', PREP / 'CPU_preparation_v484.json', PREP / 'run_spec_v486.json',
        *[p for p in (PREP / 'prepared_sources').rglob('*') if p.is_file()]]
    pins = {**old_job['source_sha256'], **{str(p): sha(p) for p in paths}}
    job = copy.deepcopy(old_job)
    job.update(label='adk-e2b-qat-setup16-stage-profile-20261019-v486',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf/inference_adk_qat_seeded_adk.py'),
            '--spec', str(PREP / 'run_spec_v486.json'), '--output', '{output}'],
        source_sha256=pins, decision=contract['policy'] + contract['why_expensive'] + contract['limits'])
    write(PREP / 'job_v486_CPU_pending.json', job)
    plan_path = PREP / 'CPU_plan_v485.json'
    plan = dict(plan=str(plan_path), work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/setup_stage_witness_v485',
        prepared=str(prepared), seed=config['native_pip_seed'], seed_manifest_sha256=old_spec['native_pip_seed_manifest_sha256'],
        observer_sha256=sha(observer), native_runner_sha256=sha(PREP / 'agent_runner.py'),
        native_setup_sha256=sha(PREP / 'container_setup.py'), source_sha256=pins)
    write(plan_path, plan)
    cpu = dict(label='e2b-loaded-setup-observer-CPU-v485', kind='cpu', gpus=[], cpu_threads=2,
        worker_threads=2, max_ram_gib=7, timeout_seconds=180,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf/inference_adk_setup_stage_witness.py'),
            '--plan', str(plan_path), '--output', '{output}/results'],
        source_sha256={**pins, str(plan_path): sha(plan_path)},
        decision='Four observer CPU regressions then actual frozen preload plus two real native async '
            'private setup forks for canonical#1 rich_3471 and#8 requests_7505. Verify native source bytes, '
            'all16 observed stages, gate boundaries, clean baseline trees and complete restoration; '
            'CPU2/7GiB/180s/no GPU/model/actor/grader. Required before loaded profiling.')
    write(PREP / 'CPU_job_v485.json', cpu)
    print(json.dumps(dict(prepared=True, sources=len(hashes), pins=len(pins), GPU_enqueued=False)))
