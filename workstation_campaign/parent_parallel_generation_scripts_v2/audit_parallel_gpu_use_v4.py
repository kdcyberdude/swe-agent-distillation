from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/orchestration'))
import qatservicev90_eval_parent_support_v1 as parent

def read(relative):
    data = (ROOT / relative).read_bytes()
    return data, hashlib.sha256(data).hexdigest()

owners = []
for relative in (
    'openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_001/original_owned.json',
    'openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV2_CPU1/task_07/original_owned.json',
):
    original = json.loads(read(relative)[0])
    actual = parent.identity(parent.Ops(), original['unit'], [original['cmdline']], invocation=original['invocation_id'])
    assert (actual['main_pid'], actual['main_start_ticks']) == (original['main_pid'], original['main_start_ticks'])
    owners.append(actual)

samples = []
for sample_index in range(7):
    started = datetime.now(timezone.utc).isoformat()
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,utilization.gpu,memory.used', '--format=csv,noheader,nounits'], text=True, timeout=8)
    ended = datetime.now(timezone.utc).isoformat()
    rows = []
    for line in raw.splitlines():
        index, uuid, name, utilization, memory = [part.strip() for part in line.split(',')]
        rows.append(dict(index=int(index), uuid=uuid, name=name, utilization_percent=int(utilization), memory_used_MiB=int(memory)))
    samples.append(dict(started_utc=started, ended_utc=ended, gpus=rows))
    if sample_index < 6:
        time.sleep(5)

attempts = []
for job, owner in zip(('AGENTICFP8REPEAT32K5090V1F01A01', 'AGENTICFP8COMP32KV107'), owners):
    folder = 'openscience_workstation_lab/experiments/' + job
    context_bytes, context_sha = read(folder + '/episode/context_requests.jsonl')
    contexts = [json.loads(line) for line in context_bytes.decode().splitlines()]
    violations = [row['segment_index'] for row in contexts if row['input_tokens'] + row['max_tokens'] > 32768 or len(row['input_token_ids']) != row['input_tokens']]
    assert contexts and not violations
    llm_bytes, llm_sha = read(folder + '/episode/llm_requests.jsonl')
    events = [json.loads(line) for line in llm_bytes.decode().splitlines()]
    completed = [row for row in events if row.get('event') == 'model_call_completed']
    usage = [row['usage'] for row in completed if row.get('usage')]
    assert all(row['prompt_tokens'] + row['completion_tokens'] <= 32768 for row in usage)
    context_controls = [{key: row.get(key) for key in ('segment_index', 'input_tokens', 'max_tokens', 'temperature', 'top_p', 'seed', 'history_mode')} for row in contexts]
    started_calls = [row for row in events if row.get('event') == 'model_call_started']
    forwarded = [{key: row.get('forwarded_parameters', {}).get(key) for key in ('temperature', 'top_p', 'seed')} for row in started_calls]
    if job.endswith('F01A01'):
        assert all(row == dict(temperature=1, top_p=0.95, seed=2026093000) for row in forwarded)
    server_bytes, server_sha = read(folder + '/server.log')
    server_lines = server_bytes.decode(errors='replace').splitlines()
    backend_lines = [line for line in server_lines if 'Selected CutlassFP8ScaledMMLinearKernel for Fp8PtpcOnlineLinearMethod' in line]
    assert backend_lines
    main_group = Path('/sys/fs/cgroup' + owner['control_group'])
    attempts.append(dict(job=job, original_owner=owner, context_log_read_sha256=context_sha, context_requests=len(contexts), context_controls=context_controls, context_budget_violations=violations, completed_calls=len(completed), completed_usage_calls=len(usage), max_observed_combined_tokens=max((row['prompt_tokens'] + row['completion_tokens'] for row in usage), default=None), llm_log_read_sha256=llm_sha, forwarded_sampler_controls=forwarded, server_log_read_sha256=server_sha, actual_backend_lines=backend_lines, parent_memory_current_bytes=int((main_group/'memory.current').read_text()), parent_memory_swap_current_bytes=int((main_group/'memory.swap.current').read_text()), quality_result_claimed=False))

workers = []
apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True, timeout=8)
for line in apps.splitlines():
    uuid, pid = [part.strip() for part in line.split(',')]
    gpu = next(row for row in samples[-1]['gpus'] if row['uuid'] == uuid)
    if gpu['index'] == 6:
        continue
    owner = owners[0] if gpu['index'] in (0,1,5) else owners[1]
    assert int(pid) in parent.Ops().cgroup_pids(owner['control_group'])
    workers.append(dict(gpu_index=gpu['index'], gpu_uuid=uuid, pid=int(pid), start_ticks=parent.Ops().start_ticks(int(pid)), invocation_id=owner['invocation_id']))
assert {row['gpu_index'] for row in workers} == set(range(6))
for owner in owners:
    actual = parent.identity(parent.Ops(), owner['unit'], [owner['cmdline']], invocation=owner['invocation_id'])
    assert actual == owner

actors = []
for cid in ('f5f44d03b27cca48c5a40f1978a4dd7456ee160f5fe292f025d258a2143e87f6', '2e10ee369c18af26aaa23b6bc643e545ac2c0c2aff22c0d98373a675a8a017da'):
    inspected = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=8))[0]
    assert inspected['Id'] == cid and inspected['State']['Running']
    pid = inspected['State']['Pid']
    group = Path('/proc/' + str(pid) + '/cgroup').read_text().strip().removeprefix('0::')
    actors.append(dict(full_container_id=cid, pid=pid, start_ticks=parent.Ops().start_ticks(pid), cgroup=group, memory_cap_bytes=inspected['HostConfig']['Memory'], memory_plus_swap_cap_bytes=inspected['HostConfig']['MemorySwap'], nano_cpu_cap=inspected['HostConfig']['NanoCpus'], memory_swap_current_bytes=int((Path('/sys/fs/cgroup'+group)/'memory.swap.current').read_text())))

means = {str(index): sum(next(row['utilization_percent'] for row in sample['gpus'] if row['index'] == index) for sample in samples)/len(samples) for index in range(6)}
proof = dict(utc=datetime.now(timezone.utc).isoformat(), kind='parallel_GPU_use_and_first_5090_backend_audit', samples=samples, sample_count=len(samples), sample_period_seconds=5, mean_observed_utilization_percent=means, attempts=attempts, original_worker_bindings=workers, actors=actors, aggregate_parent_plus_actor_cap=dict(cpu_threads=22, host_ram_gib=212, docker_slots=2), context_combined_limit_tokens=32768, unrelated_GPU6_untouched=True, measurement_scope='Seven equally spaced live samples over about30 seconds; observed utilization only, not whole-task average or quality/training qualification.')
out = ROOT / 'workstation_campaign/current_parallel_gpu_use_v4.json'
parent.create(out, proof)
print(json.dumps(dict(path=str(out), utc=proof['utc'], samples=len(samples), means=means, completed_calls=[row['completed_calls'] for row in attempts], combined_budget_violations=0)))
