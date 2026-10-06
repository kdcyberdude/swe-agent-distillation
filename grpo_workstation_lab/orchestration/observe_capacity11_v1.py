"""Root observation and one original six-worker receipt; no launch or signals."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
O = G / 'experiments/BF16CONTEXT32KBACKWARD11'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p


def main():
    owner = json.loads((O / 'parent_owned_v1.json').read_text())
    ops = p.Ops()
    props = ops.show(owner['unit'])
    counters = {phase: len(list(O.glob('rank_*_' + phase + '.json'))) for phase in (
        'model_loaded_awaiting_review', 'before_backward', 'after_model_forward',
        'before_loss_backward', 'result', 'failure')}
    active = props['ActiveState'] == 'active'
    workers = []
    if active:
        assert p.identity(ops, owner['unit'], owner['allowed_cmdlines'],
            invocation=owner['invocation_id'])['main_start_ticks'] == owner['main_start_ticks']
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
            '--format=csv,noheader'], text=True, timeout=8)
        uuids = json.loads((O / 'manifest.json').read_text())['resource_request']['gpu_uuids']
        members = ops.cgroup_pids(owner['control_group'])
        for rank, uuid in enumerate(uuids):
            rows = [line.split(',') for line in apps.splitlines() if line.split(',')[0].strip() == uuid]
            if len(rows) != 1:
                continue
            pid = int(rows[0][1])
            assert pid in members and pid != owner['main_pid']
            command = ops.cmdline(pid)
            assert command[-1] == str(G / 'adapters/qat_bf16_context32k_backward_v11.py')
            env = Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
            assert f'INVOCATION_ID={owner["invocation_id"]}'.encode() in env
            assert f'LOCAL_RANK={rank}'.encode() in env
            workers.append({'rank': rank, 'uuid': uuid, 'pid': pid,
                'start_ticks': ops.start_ticks(pid), 'cmdline': command})
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used',
        '--format=csv,noheader'], text=True, timeout=8)
    output = {'utc': datetime.now(timezone.utc).isoformat(), 'original_owner': owner,
        'unit': props, 'workers': workers, 'phases': counters, 'gpu_rows': rows,
        'combined_tokens': 32768, 'completed_K6_cycle': False}
    proof = O / 'parent_actual_six_workers_loading_v1.json'
    if len(workers) == 6 and not proof.exists():
        p.create(proof, output)
    print(json.dumps(output))


if __name__ == '__main__':
    main()
