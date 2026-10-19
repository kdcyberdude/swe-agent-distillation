"""Two leased-device actual VJP screens, each bounded; no model execution."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--CPU-job',type=Path,required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if (json.loads((a.CPU_job/'receipt.json').read_text()).get('exit_code') != 0
            or not json.loads((a.CPU_job/'worker/result.json').read_text())['passed']):
        raise ValueError('Actual CPU reference/layout proofs required before CUDA')
    sys.path.insert(0,str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB,[UUIDS[i] for i in (0,2)]).values())
    rows = []
    for rank in (0,2):
        command = [sys.executable,str(HERE/'small_sft62_attention_probe.py'),'--fixture',str(a.fixture),
            '--output',str(a.output),'--rank',str(rank)]
        with (a.output/f'rank{rank}.log').open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=240,
                           check=True,pass_fds=descriptors)
        rows.append(json.loads((a.output/f'rank{rank}.probe.json').read_text()))
    (a.output/'result.json').write_text(json.dumps(dict(passed=all(row['complete'] for row in rows),
        ranks=rows,scope='Component-only actual numerical and backward-repeat evidence; backend support/numerical failures remain explicit. No model/MFU/quality qualification.'),indent=2)+'\n')
