"""Bounded native-event semantic probes on physical GPUs0 and2."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from gpu_queue import UUIDS

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extension', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if visible != [UUIDS[0],UUIDS[2]]:
        raise ValueError('Exactly the two leased physical UUIDs0 and2 required')
    folder = Path(__file__).resolve().parent
    sys.path.insert(0,str(folder/'research'))
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB,visible).values())
    a.output.mkdir(parents=True, exist_ok=False)
    parent = os.getpid()
    def child():
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) != 0 or os.getppid() != parent:
            os._exit(1)
    reports = []
    for physical, uuid in zip((0,2), visible):
        command = [sys.executable,str(folder/'small_sft62_native_query_probe.py'),
            '--extension',str(a.extension),'--output',str(a.output/f'gpu{physical}')]
        with (a.output/f'gpu{physical}.log').open('x') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),pass_fds=descriptors,preexec_fn=child)
        if result.returncode:
            raise RuntimeError('Native query semantic probe failed on physical'+str(physical))
        report = json.loads((a.output/f'gpu{physical}/result.json').read_text())
        if not report['passed'] or report['GPU_UUID'] != uuid:
            raise ValueError('Owned actual semantic result required')
        reports.append(report)
    (a.output/'result.json').write_text(json.dumps(dict(passed=True,reports=reports,
        scope='Both SM120/SM89 actual-query/context/GIL/lifetime probes; full model ledger and speed remain unqualified'),indent=2)+'\n')
