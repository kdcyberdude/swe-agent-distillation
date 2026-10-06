"""Root launch of the frozen actual191 eager norm discriminator."""
import copy
import json
from pathlib import Path
import sys
from types import FunctionType

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_context32k13_parent_v1 as controls
import launch_actor93_native_literal_norm_two_case_parent_v1 as resource_checks

p = controls.p


def main():
    packet = G / 'reports/actor93_eager_actual_norm_pair_world3_replay_v4_CPU_candidate.json'
    template = G / 'configs/actor93_eager_actual_norm_pair_world3_replay_v4_manifest_template_v1.json'
    c = controls.checked(packet, 'df86f7fea7557c71df93f999351e01d20be6306d01fa84f25a0d8dcd0cdbb42d')
    m = copy.deepcopy(controls.checked(template, '482d038c4185cdc5ecf8f63a5831d6f6d4e486f01a0d731b54688e4293ad4eee'))
    m['source_sha256'] = dict(c['source_sha256'])
    controls.verify_pins(m['source_sha256'])
    for path in (packet, template, Path(__file__)):
        m['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    O = Path(m['resource_request']['artifact_root'])
    preflight = FunctionType(resource_checks.live_preflight.__code__,
        {**resource_checks.__dict__, 'O': O})
    resources = preflight(m)
    O.mkdir(mode=0o700)
    p.create(O / 'manifest.json', m)
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'CPU_candidate_sha256': p.sha(packet),
        'optimizer_steps': 0, 'scope': 'One load/three source-backed norm arms on191actual fresh samples; no historicalK6 admission.',
        **resources})
    owner = controls.launch_owned(m, O, lambda owner: None)
    print(json.dumps({'launched_once': True, 'unit': owner['unit'], 'main_pid': owner['main_pid'],
        'invocation_id': owner['invocation_id'], 'physical_gpu_indices': [2,3,4]}), flush=True)


if __name__ == '__main__':
    main()
