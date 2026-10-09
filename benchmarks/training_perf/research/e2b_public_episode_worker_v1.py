"""Prospective CPU collector child; parent owns actor, leases and120s deadline.

No Docker/CUDA work at import. A qualified actor/native proof is required before
an actual episode. Original collector/grader and synchronous capture are reused.
"""
import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from e2b_public_episode_v1 import collect_attempt, require
from e2b_full_cycle_learner_v1 import core, preflight, write
from e2b_chat_capture_v1 import Capture


def admission(packet, attempt):
    # Reuse the same failed-proof gate before importing the shared runner or
    # creating an environment. It also checks frozen callback source hashes.
    preflight(packet, {'actor_identity': packet['identity'], 'cycle_id': packet['cycle_id'], 'rollouts': []})
    require(type(attempt) is int and 0 <= attempt < 6 and len(packet['seeds']) == 6
            and len(set(packet['seeds'])) == 6 and all(type(seed) is int for seed in packet['seeds']),
            'Six separately seeded fresh attempts required')
    require(packet['task_id'] == 'fastapi_14301' and packet['collector_cores'] == [12, 13]
            and packet['episode_timeout_seconds'] == 120,
            'Prepared TRAIN task and parent120s CPU/Docker budget required')


def resident_matches(witness, identity):
    require(witness['kind'] == 'e2b_actor_resident_buffers_v1'
            and witness['worker_pid'] == identity['actor_worker_pid']
            and witness['adapter_sha256'] == identity['adapter_sha256']
            and witness['adapter_id'] == identity['adapter_id']
            and witness['adapter_projection_count'] == 50
            and witness['actual_adapter_bytes_loaded'] is True,
            'Frozen actual actor resident epoch differs')
    return True


def run(packet, attempt, output):
    admission(packet, attempt)
    require(set(os.sched_getaffinity(0)) <= {12, 13}, 'Exactly declared collector CPU cores required')
    from e2b_actor_density_v1 import inherited_leases
    inherited_leases((0, 2))
    api, identity = core(), packet['identity']
    gate_index = 0

    def actor_gate(actual_identity):
        nonlocal gate_index
        require(actual_identity == identity, 'Collector actor identity changed')
        body = {'method': 'e2b_resident_adapter_witness',
                'args': [packet['initial_adapter']['directory'], identity['adapter_sha256'], identity['adapter_id']],
                'kwargs': {}, 'timeout': 30}
        request = Request(packet['endpoint'].removesuffix('/v1') + '/collective_rpc',
                          data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=35) as response:
            raw = response.read().decode()
        path = output.parent / (output.name + f'-actor-gate{gate_index}.json')
        write(path, {'request': body, 'response_utf8': raw})
        gate_index += 1
        value = json.loads(raw)
        require(len(value['results']) == 1, 'Exactly one actual actor worker required')
        return resident_matches(value['results'][0], identity)

    def capture(directory):
        return Capture(run_dir=directory, endpoint=packet['endpoint'], identity=identity,
            seed=packet['seeds'][attempt], adapter_directory=packet['initial_adapter']['directory'],
            terminal_directory=packet['terminal_directory'], API_server_pid=packet['API_server_pid'],
            observer_sha256=packet['observer_sha256'], core=api)

    record = collect_attempt(task_id=packet['task_id'], attempt_index=attempt, identity=identity,
        cycle_id=packet['cycle_id'], seed=packet['seeds'][attempt], run_dir=output,
        endpoint=packet['endpoint'], capture_context=capture, actor_gate=actor_gate)
    # Original record stays immutable; parent retains the two external gate files
    # alongside it and incorporates their hashes into the prospective group.
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.packet.read_text()), args.attempt, args.output)


if __name__ == '__main__':
    main()
