"""Root-only compact two-call probe; default dry never touches runtime state."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT/'grpo_workstation_lab'
sys.path[:0] = [str(LAB/'orchestration'),str(LAB/'adapters')]
import launch_postupdate27_parallel_parent_v1 as parallel
import resume_literal_FP32_counterexample_probe_v1 as probe

PACKET = LAB/'reports/resume_literal_FP32_counterexample_probe_v1_CPU_candidate.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute',action='store_true')
    parser.add_argument('--packet-sha'); args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'status':'CPU_default_dry_no_actions','id':probe.IDENT,'actual_GPU_launch_admitted':False,
            'optimizer_admission':False,'whole_K6_training_admission':False})); return
    parallel.require(bool(args.packet_sha),'Root must supply reviewed actual packet SHA')
    packet = parallel.parent.checked(PACKET,args.packet_sha)
    parallel.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and packet['optimizer_admission'] is False,'Focused CPU packet required')
    manifest = copy.deepcopy(packet['manifest_template'])
    manifest['source_sha256'][str(PACKET.relative_to(ROOT))] = args.packet_sha
    parallel.parent.verify_pins(manifest['source_sha256'])
    accounted = copy.deepcopy(manifest)
    accounted['resource_request']['host_ram_peak_gib_estimate'] += accounted['resource_request']['host_ram_reserve_gib']
    accounted['resource_request']['host_ram_reserve_gib'] = 0
    resources = parallel.resource_preflight([accounted])
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=8)
    parallel.require(not any(line.split(',')[0].strip() in manifest['resource_request']['gpu_uuids'] for line in apps.splitlines()),
        'Selected5090 GPU still has a compute process')
    for index, peak in zip([0,1,5],manifest['resource_request']['per_gpu_peak_vram_gib_estimate_by_index']):
        free = float(subprocess.check_output(['nvidia-smi','-i',str(index),'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True,timeout=8))/1024
        parallel.require(free >= peak+manifest['resource_request']['per_gpu_reserve_gib'],'Selected GPU reserve missing')
    parallel.create_private(probe.OUT); parallel.p.create(probe.OUT/'manifest.json',manifest)
    subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),str(LAB/'adapters/resume_literal_FP32_counterexample_probe_v1.py'),
        '--manifest',str(probe.OUT/'manifest.json'),'--preflight-only'],check=True,timeout=180,capture_output=True,text=True,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
    parallel.p.create(probe.OUT/'parent_admission_v1.json',{'root_authorized_once':True,
        'manifest_sha256':parallel.p.sha(probe.OUT/'manifest.json'),'diagnostic_only':True,'optimizer_admission':False,
        'whole_K6_training_admission':False,'original_checkpoint_not_copied':True,**resources})
    owner = parallel.parent.launch_owned(manifest,probe.OUT,lambda owner:None)
    print(json.dumps({'launched_once':True,'original_owner':owner,'resources':resources,'optimizer_admission':False}),flush=True)


if __name__ == '__main__': main()
