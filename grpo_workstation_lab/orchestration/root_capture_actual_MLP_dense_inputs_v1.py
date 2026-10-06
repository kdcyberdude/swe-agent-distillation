"""Copy three verified readonly CPU operands for a held MLP component probe."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

import qatservicev90_eval_parent_support_v1 as owned

LAB = Path(__file__).resolve().parents[1]
SOURCE = LAB / 'experiments/RESUMBASESHARED1'
OUT = LAB / 'experiments/MLPDENSEACTUALCPUINPUTS1'


def link(path):
    return {'path': str(path), 'sha256': owned.sha(path)}


def load(path):
    return json.loads(path.read_text())


def main():
    owner = load(SOURCE / 'parent_owned_v1.json')
    if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != (
            474935, 5898448, 'a334c8a8bcc541b8bd5eb4697f9473e4'):
        raise RuntimeError('Exact original live creator required')
    ops = owned.Ops()
    def require_live():
        props = subprocess.check_output(['systemctl', '--user', 'show', owner['unit'],
            '-p', 'MainPID', '-p', 'InvocationID', '-p', 'ActiveState'], text=True)
        if (dict(line.split('=', 1) for line in props.splitlines()) != {
                'MainPID': str(owner['main_pid']), 'InvocationID': owner['invocation_id'], 'ActiveState': 'active'}
                or ops.start_ticks(owner['main_pid']) != owner['main_start_ticks']):
            raise RuntimeError('Actual creator epoch changed')
    require_live()
    ready = load(SOURCE / 'shared_backing_ready_v1.json')
    plan_path = Path(ready['plan']['path'])
    if ready['owner'] != owner or owned.sha(plan_path) != ready['plan']['sha256']:
        raise RuntimeError('Actual READY/plan binding changed')
    plan = load(plan_path); build_path = Path(ready['build_receipts']['dense']['path'])
    if owned.sha(build_path) != ready['build_receipts']['dense']['sha256']:
        raise RuntimeError('Actual dense creator receipt changed')
    expected = load(build_path)['raw_hashes']['tensor_sha256']
    names = ['text_model.layers.5.mlp.' + name + '_proj.weight' for name in ('gate', 'up', 'down')]
    if sum(plan['layout'][name][2] for name in names) != 693633024:
        raise RuntimeError('Only the actual three MLP operands may be copied')
    fd_link = ready['fd_links']['dense']
    fd = os.open(fd_link['path'], os.O_RDONLY)
    try:
        info = os.fstat(fd)
        if [info.st_dev, info.st_ino, info.st_size] != fd_link['fstat'] or fcntl.fcntl(fd, fcntl.F_GET_SEALS) != 15:
            raise RuntimeError('Exact fully sealed dense backing required')
        OUT.mkdir(mode=0o700)
        rows = {}
        for name in names:
            region, offset, length = plan['layout'][name]
            if region != 'dense': raise RuntimeError('CPU dense region required')
            path = OUT / (name.rsplit('.', 2)[-2] + '.bf16')
            digest = hashlib.sha256(); copied = 0
            with path.open('xb') as stream:
                while copied < length:
                    block = os.pread(fd, min(2**20, length - copied), offset + copied)
                    if not block: raise RuntimeError('Truncated original backing')
                    digest.update(block); stream.write(block); copied += len(block)
                stream.flush(); os.fsync(stream.fileno())
            if digest.hexdigest() != expected[name]:
                raise RuntimeError('Copied raw bytes differ from actual original creator')
            os.chmod(path, 0o444)
            rows[name] = {'path': str(path), 'sha256': digest.hexdigest(), 'bytes': copied,
                'descriptor': plan['descriptors'][name], 'source_layout': plan['layout'][name]}
        require_live()
        receipt = OUT / 'root_actual_readonly_CPU_MLP_inputs_v1.json'
        owned.create(receipt, {'kind': 'ROOT_actual_readonly_CPU_MLP_inputs_v1', 'UTC': datetime.now(timezone.utc).isoformat(),
            'original_live_owner': owner, 'source_READY': link(SOURCE / 'shared_backing_ready_v1.json'),
            'source_plan': ready['plan'], 'source_dense_creator': ready['build_receipts']['dense'],
            'fully_sealed_readonly_source': True, 'copied_operands': rows, 'total_bytes': 693633024,
            'copy_buffer_max_bytes': 2**20, 'source_sha256': owned.sha(Path(__file__)),
            'GPU_actions': 0, 'CUDA_initialized': False, 'FD_mutations': 0, 'campaign_counter_mutations': 0,
            'capacity_or_gradient_or_speed_qualified': False, 'future_component_only': True})
        print(json.dumps({'receipt': link(receipt), 'GPU_actions': 0, 'actual_dense_bytes': 693633024}), flush=True)
    finally:
        os.close(fd)


if __name__ == '__main__': main()
