"""Reuse the two-device lease for actual attention and missing fast RMS qualification."""
import argparse
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--CPU-job',type=Path,required=True)
    a = p.parse_args()
    folder = Path(__file__).parent
    sys.path.insert(0,str(folder/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB,[UUIDS[i] for i in (0,2)]).values())
    command = [sys.executable,str(folder/'small_sft62_attention_probe_run.py'),
        '--fixture',str(a.fixture),'--output',str(a.output),'--CPU-job',str(a.CPU_job)]
    subprocess.run(command,timeout=490,check=True,pass_fds=descriptors)
    with (a.output/'fast_RMS.log').open('x') as log:
        subprocess.run([sys.executable,str(folder/'small_sft62_fast_rms_actual.py'),
            '--fixture',str(a.fixture),'--output',str(a.output/'fast_RMS')],
            timeout=60,check=True,pass_fds=descriptors,stdout=log,stderr=subprocess.STDOUT)
