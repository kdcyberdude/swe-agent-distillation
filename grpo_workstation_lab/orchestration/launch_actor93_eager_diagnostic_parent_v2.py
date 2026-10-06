"""Root launch of the frozen fresh eager actor diagnostic."""
import copy
import json
import os
from pathlib import Path
import socket
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_context32k13_parent_v1 as controls
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease


def main():
    packet = G / 'reports/actor93_eager_diagnostic_CPU_candidate_v2.json'
    template = G / 'reports/actor93_eager_diagnostic_root_binding_template_v2.json'
    assert p.sha(packet) == '6f3bd2b49730c138c09909db48143981f3f2de496b860e39228158f0e925def0'
    assert p.sha(template) == '57e288f8652a5600ee1fe93513ea3fee95580b300721c45e4c46262d07fb4248'
    t = json.loads(template.read_text())
    m = copy.deepcopy(t['manifest_template'])
    controls.verify_pins(m['source_sha256'])
    O = Path(m['resource_request']['artifact_root'])
    assert not O.exists()
    cp = t['observer_config_copy']
    config = Path(cp['source']['path'])
    assert p.sha(config) == cp['source']['sha256']
    assert p.Ops().show(m['unit']).get('ActiveState') not in ('active', 'activating')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 8023))
    for directory in t['private_directories']:
        directory = Path(directory)
        directory.mkdir(mode=0o700)
        assert directory.stat().st_mode & 0o777 == 0o700
    target = Path(cp['target'])
    assert target.parent.is_dir()
    fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(config.read_bytes()); stream.flush(); os.fsync(stream.fileno())
    assert p.sha(target) == cp['source']['sha256']
    for path in (packet, template, target, Path(__file__)):
        m['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    p.create(O / 'manifest.json', m)
    active = json.loads(lease.STATE.read_text())['active_lab_jobs']
    p.create(O / 'parent_admission_v1.json', {
        'root_authorized_once': True, 'manifest_sha256': p.sha(O / 'manifest.json'),
        'CPU_candidate_sha256': p.sha(packet), 'optimizer_steps': 0,
        'actor_RAM_bound_GiB': 64, 'existing_active_leases': active,
        'scope': 'Two new actual neutral requests; eager math and historical prefix equality unqualified.'})
    owner = controls.launch_owned(m, O, lambda owner: None,
                                 allowed=t['owner_expected_allowed_cmdlines'])
    print(json.dumps({'launched_once': True, 'unit': owner['unit'],
        'main_pid': owner['main_pid'], 'invocation_id': owner['invocation_id']}), flush=True)


if __name__ == '__main__':
    main()
