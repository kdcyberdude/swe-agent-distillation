"""Read retained scalar memory observations; do not repair rejected work."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

BASE = Path(__file__).resolve().parents[2]
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
PREP = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def observe(kind, run_name, budget):
    spec = read(BASE / 'preparation' / kind / 'run_spec.json')
    record = Path(spec['records']) / run_name
    run = Path(spec['prepared']) / 'runs' / run_name
    window = read(run / 'performance/window.json')
    native = run / 'tmp' / Path(read(record / 'server_config.json')['native_server_log_path']).name
    payload = """import hashlib,json,pathlib
p=pathlib.Path('/native');raw=p.read_bytes()
terms=('Available KV cache memory:', 'GPU KV cache size:', 'Graph capturing finished',
       'CUDA graph memory profiling is enabled')
print(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
    memory_headers=[s for s in raw.decode(errors='replace').splitlines() if any(t in s for t in terms)])))
"""
    command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user=0:0',
        '--cpus=1', '--memory=128m', '--pids-limit=32',
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '--entrypoint=/usr/bin/python3',
        '--mount', f'type=bind,src={native},dst=/native,readonly', IMAGE, '-c', payload]
    startup = json.loads(subprocess.check_output(command, text=True, timeout=40))
    retained = list(record.glob('vllm_native*.log'))
    if retained:
        assert len(retained) == 1 and sha(retained[0]) == startup['sha256']
    boards = run / 'performance/boards.csv'
    by_gpu = {}
    with boards.open() as stream:
        for row in csv.DictReader(stream):
            if window['start_monotonic'] <= float(row['monotonic_seconds']) <= window['end_monotonic']:
                by_gpu.setdefault(row['uuid'], []).append(int(row['vram_used_bytes']))
    assert len(by_gpu) == 6
    board_memory = {uuid: dict(samples=len(values), min_GiB=min(values)/2**30,
        mean_GiB=statistics.mean(values)/2**30, max_GiB=max(values)/2**30)
        for uuid, values in by_gpu.items()}
    return dict(budget=budget, run=str(run), native_source=str(native), startup=startup,
        boards_source=str(boards), boards_sha256=sha(boards),
        window_source=str(run / 'performance/window.json'),
        window_sha256=sha(run / 'performance/window.json'), measured_VRAM=board_memory)


if __name__ == '__main__':
    output = PREP / 'memory_observation_v533.json'
    assert not output.exists()
    observations = [observe('prefill16384_v502_cache', '20261019T192529Z-09be7358', 16384),
        observe('native_prefill32768_v527', '20261019T203420Z-ca9bcdae', 32768)]
    result = dict(observations=observations, observer_sha256=sha(Path(__file__)),
        qualified_MFU_pct=None, rejection_preserved=True,
        scope='Read-only final native log and board-memory observations. DP0 KV log capacity '
        'does not establish all-rank absolute KV capacity. Board allocations include KV pools '
        'and cannot establish future activation/workspace headroom. Dynamic trajectories differ; '
        'no causal speedup, memory safety, repaired-work or quality claim. GPU6 excluded.')
    with output.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
