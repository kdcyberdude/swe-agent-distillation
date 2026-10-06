"""Root launch of unchanged base actor with one frozen late hidden-row target."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import postupdate17_base_diagnostic_launcher_v1 as l
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease


def main():
    O = l.ARTIFACT
    cp = O / 'head_row_observer/config.json'
    os.environ['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG'] = str(cp)
    os.environ['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256'] = p.sha(cp)
    plan = l.plan()
    assert plan['argv'] == l.frozen.argv()
    assert plan['environment']['GRPO_LAB_CAPTURE_DIR'] == str(O / 'capture')
    assert plan['environment']['TMPDIR'] == '/tmp/grpo-p17diag-u1000'
    assert plan['optimizer_admission'] is False
    m = json.loads((G / 'experiments/POSTUPDATEBASE16DIAGV1/manifest.json').read_text())
    m.update(id=O.name, unit=l.UNIT, observer_initially_unarmed=True)
    m['resource_request']['artifact_root'] = str(O)
    m['source_sha256'].update(json.loads(cp.read_text())['source_sha256'])
    for source in (cp, Path(__file__)):
        m['source_sha256'][str(source.relative_to(R))] = p.sha(source)
    m['command'] = ['/usr/bin/env', '--chdir=' + str(R),
        'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG=' + str(cp),
        'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256=' + p.sha(cp),
        str(R / 'benchmarks/.venv/bin/python'),
        str(G / 'adapters/postupdate17_base_diagnostic_launcher_v1.py'), '--execute']
    p.create(O / 'parent_initial_prelaunch_failure_v1.json',
        {'error': 'Root initial inline caller used env instead of environment; no process launched',
         'smallest_fix': 'Use unchanged launcher plan environment field'})
    p.create(O / 'parent_CPU_namespace_checks_v1.json', {'status': 'PASS',
        'base93_argv_exact': True, 'arithmetic_unchanged': True,
        'new_private_tmp_and_capture_scope': True, 'optimizer_admission': False,
        'config_sha256': p.sha(cp)})
    p.create(O / 'manifest.json', m)
    assert json.loads(lease.STATE.read_text())['active_lab_jobs'] == []
    with socket.socket() as s:
        s.bind(('127.0.0.1', 8023))
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'aggregate_RAM_GiB': 80,
        'aggregate_CPU': 8, 'optimizer_steps': 0,
        'review_reuse': 'Unchanged observer review; namespace/config focused checks'})
    result = subprocess.run(['/usr/bin/python3', str(G / 'orchestration/lease_run_parallel_v1.py'),
        str(O / 'manifest.json')], capture_output=True, text=True, timeout=45)
    p.create(O / 'parent_launch_return_v1.json', {'returncode': result.returncode,
        'stdout': result.stdout, 'stderr': result.stderr})
    assert result.returncode == 0, result.stderr
    inner = json.loads((O / 'launch.json').read_text())
    allowed = [m['command'][4:], plan['argv'],
        [str(R / 'benchmarks/.venv/bin/python'), *plan['argv']]]
    owner = p.identity(p.Ops(), l.UNIT, allowed,
        invocation=p._returned_invocation(l.UNIT, inner['stderr']))
    owner['allowed_cmdlines'] = allowed
    p.create(O / 'parent_owned_v1.json', owner)
    print(json.dumps(owner), flush=True)


if __name__ == '__main__':
    main()
