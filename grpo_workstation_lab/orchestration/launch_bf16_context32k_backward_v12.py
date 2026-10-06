"""Root-only exact admission and one six-GPU grouped-attention capacity attempt."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R/'grpo_workstation_lab'
O = G/'experiments/BF16CONTEXT32KBACKWARD12'
S = G/'experiments/BF16CONTEXT32KBACKWARD12TELEMETRY1'
sys.path.insert(0,str(G/'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load = lambda path: json.loads(path.read_text())


def launch(review_sha256):
    manifest, packet = load(O/'manifest.json'), load(O/'candidate_package.json')
    report_path = G/'reports/qat_bf16_context32k_backward_v3_independent_prelaunch_review_v1.json'
    report = load(report_path)
    assert p.sha(report_path) == review_sha256 and report['decision'] == 'approved'
    assert report['approval_marker'] == 'APPROVED_BF16_CONTEXT32K_BACKWARD_V3'
    assert report['manifest_sha256'] == packet['reviewed_prior_manifest_sha256'] and report['candidate_package_sha256'] == packet['reviewed_prior_package_sha256']
    assert report['root_launcher_sha256'] == packet['reviewed_prior_launcher_sha256']
    for relative, digest in packet['source_sha256'].items():
        assert p.sha(R/relative) == digest, relative
        archive = O/'candidate_sources'/relative
        assert p.sha(archive) == digest and not archive.stat().st_mode&0o222, relative
    model_proof = load(R/packet['model_full_hash_proof_path'])
    assert p.sha(R/packet['model_full_hash_proof_path']) == packet['model_full_hash_proof_sha256']
    model = R/model_proof['model_path']
    stat = model.stat()
    assert (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns) == (model_proof['device'],model_proof['inode'],model_proof['size_bytes'],model_proof['mtime_ns'])
    assert model_proof['actual_full_sha256'] == '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
    capacity_cleanup = load(G/'experiments/BF16CONTEXT32KBACKWARD11/parent_capacity_terminal_cleanup_v1.json')
    kernel_cleanup = load(G/'experiments/GROUPEDATTENTION32K_GPU4/parent_terminal_cleanup_v1.json')
    assert capacity_cleanup['leases_reconciled'] and kernel_cleanup['leases_reconciled'] and kernel_cleanup['primitive_only_passed']
    for item in capacity_cleanup['original_terminal_owners']:
        p.terminal_owned(p.Ops(),item['owner'])
    p.terminal_owned(p.Ops(),kernel_cleanup['original_owner'])
    assert not load(lease.STATE)['active_lab_jobs']
    priority = load(R/'workstation_campaign/parallel_plan_v1.json')['priority_policy']
    assert priority['exhaustive_repeats_deferred'] and not priority['verified_K6_cycle_complete']
    request = manifest['resource_request']
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=8)
    assert not any(uuid in apps for uuid in request['gpu_uuids'])
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=8)
    cards = {int(parts[0]):parts for line in raw.splitlines() if (parts:=[x.strip() for x in line.split(',')])}
    for index, uuid, peak in zip(request['physical_gpu_indices'],request['gpu_uuids'],request['per_gpu_peak_vram_gib_estimate_by_index']):
        assert cards[index][1] == uuid and float(cards[index][2])/1024 >= peak+request['per_gpu_reserve_gib']
    assert not subprocess.check_output(['docker','ps','-q','--no-trunc'],text=True,timeout=8).strip()
    for port in (8036,8037,29708,29709):
        with socket.socket() as sock: sock.bind(('127.0.0.1',port))
    memory = {line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.split()[1].isdigit()}
    total, available = memory['MemTotal']/1024**2, memory['MemAvailable']/1024**2
    assert os.cpu_count() >= 33 and total-32 >= 201 and available >= 201 and total-available <= 32
    assert shutil.disk_usage(R).free/1024**3 >= 104
    for ident in (manifest['id'],load(S/'manifest.json')['id']):
        props = p.Ops().show('grpo-lab-'+ident.lower()+'.service')
        assert props['ActiveState'] == 'inactive' and not props['InvocationID']
    focused_path = G/'reports/capacity11_CPU_gradient_memory_focused_second_look_v1.json'
    full_cleanup = load(G/'experiments/FULLATTENTION32K_GPU8/parent_terminal_cleanup_v1.json')
    assert full_cleanup['leases_reconciled'] and full_cleanup['primitive_comparison_complete']
    p.terminal_owned(p.Ops(),full_cleanup['original_owner'])
    for rank in range(6):
        row = load(G/f'experiments/FULLATTENTION32K_GPU8/rank_{rank}_result.json')
        assert row['status'] == 'full_attention_32768_comparison_complete'
        assert all(item['finite'] for item in row['errors'])
        assert (row['query_heads'],row['kv_heads'],row['head_dim'],row['query_tokens'],row['kv_tokens']) == (32,4,512,32768,32768)
    kernel_results = [load(G/f'experiments/GROUPEDATTENTION32K_GPU4/rank_{rank}_result.json') for rank in range(6)]
    assert all((row['query_heads'],row['kv_heads'],row['head_dim'],row['kv_tokens']) == (32,4,512,32768)
        and row['status'] == 'grouped_32k_KV_tile_forward_backward_pass' for row in kernel_results)
    assert load(G/'experiments/GROUPEDATTENTION32K_CPU4/author_CPU_controls_v1.json')['returncode'] == 0
    assert load(G/'experiments/NORM32K_CPU5/author_CPU_controls_v1.json')['returncode'] == 0
    assert load(G/'experiments/CPUACCUMULATEDATTENTION_CPU7/author_CPU_controls_v1.json')['returncode'] == 0
    assert load(G/'experiments/CPUACCUMULATEDATTENTION_CPU7/author_CPU_controls_v1.json')['returncode'] == 0
    assert load(G/'experiments/FULLATTENTION32K_GPU9/parent_terminal_cleanup_v1.json')['primitive_comparison_complete']
    p.create(O/'parent_focused_verification_v1.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'root_authorized_focused_delta':True,'manifest_sha256':p.sha(O/'manifest.json'),
        'candidate_package_sha256':p.sha(O/'candidate_package.json'),'root_launcher_sha256':p.sha(Path(__file__)),
        'source_sha256':manifest['source_sha256'],'actual_global_geometry_primitive_pass':True,
        'CPU_gradient_accumulation_algebra_pass':True,'CPU_gradient_accumulation_proof_sha256':p.sha(G/'experiments/CPUACCUMULATEDATTENTION_CPU7/author_CPU_controls_v1.json'),'CPU_gradient_accumulation_algebra_pass':True,'CPU_gradient_accumulation_proof_sha256':p.sha(G/'experiments/CPUACCUMULATEDATTENTION_CPU7/author_CPU_controls_v1.json'),'norm_CPU_outputs_gradients_pass':True,'norm_CPU_proof_sha256':p.sha(G/'experiments/NORM32K_CPU5/author_CPU_controls_v1.json'),
        'kernel_cleanup_sha256':p.sha(G/'experiments/GROUPEDATTENTION32K_GPU4/parent_terminal_cleanup_v1.json'),
        'reused_independent_review_sha256':review_sha256,'review_reuse_scope':'Existing review reused for unchanged loader/owner/resource/scorer/norm/32k/no-optimizer controls; substantive custom attention backward has separate focused independent source review and full32768 attention comparison. Fixed kernel comparison and actor numerical gates are not declared passed by this diagnostic authorization.',
        'custom_backward_review_required_after_unchanged_loader_before_new_attention':True,
        'actual_full_attention_comparison_complete':True,
        'user_instruction_path':'workstation_campaign/review_policy_v2.json','optimizer_steps':0})
    p.create(O/'parent_admission_v1.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'manifest_sha256':p.sha(O/'manifest.json'),'candidate_package_sha256':p.sha(O/'candidate_package.json'),
        'reviewed_prior_manifest_sha256':packet['reviewed_prior_manifest_sha256'],
        'focused_verification_sha256':p.sha(O/'parent_focused_verification_v1.json'),
        'custom_backward_review_path':str(focused_path.relative_to(R)),
        'custom_backward_review_admission_pending':True,
        'review_path':str(report_path.relative_to(R)),'review_sha256':review_sha256,
        'root_launcher_sha256':p.sha(Path(__file__)),'model_full_hash_proof_sha256':packet['model_full_hash_proof_sha256'],
        'capacity2_cleanup_sha256':p.sha(G/'experiments/BF16CONTEXT32KBACKWARD11/parent_capacity_terminal_cleanup_v1.json'),
        'kernel3_cleanup_sha256':p.sha(G/'experiments/GROUPEDATTENTION32K_GPU4/parent_terminal_cleanup_v1.json'),
        'source_and_readonly_archives':'match','gpu_rows':raw,'aggregate_CPU':33,'aggregate_RAM_GiB':201,
        'host_MemAvailable_GiB':available,'host_nonavailable_GiB':total-available,'host_reserved_GiB':32,
        'combined_tokens':32768,'optimizer_steps':0,'synthetic_capacity_only':True,'unrelated_GPU6_untouched':True})
    owned = []
    for folder in (O,S):
        path, current = folder/'manifest.json', load(folder/'manifest.json')
        argv = ['/usr/bin/python3',str(G/'orchestration/lease_run_parallel_v1.py'),str(path)]
        run = subprocess.run(argv,capture_output=True,text=True,timeout=45)
        p.create(folder/'parent_launch_return_v1.json',{'command':argv,'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        assert run.returncode == 0,run.stderr
        inner = load(folder/'launch.json')
        assert inner['argv'] == lease.systemd_command(current) and inner['returncode'] == 0
        assert inner['source_sha256'][str(path.relative_to(R))] == p.sha(path)
        command = current['command']
        if folder == O:
            start = command.index(str(R/'benchmarks/.venv/bin/torchrun'))
            allowed = [command[start:],[str(R/'benchmarks/.venv/bin/python'),*command[start:]]]
        else:
            allowed = [command]
        unit = 'grpo-lab-'+current['id'].lower()+'.service'
        owner = p.identity(p.Ops(),unit,allowed,invocation=p._returned_invocation(unit,inner['stderr']))
        assert str(owner['main_pid']) == json.loads(run.stdout)['main_pid_at_launch']
        owner['allowed_cmdlines'] = allowed
        p.create(folder/'parent_owned_v1.json',owner)
        raw_caps = subprocess.check_output(['systemctl','--user','show',unit,'-p','CPUQuotaPerSecUSec','-p','MemoryMax',
            '-p','MemorySwapMax','-p','RuntimeMaxUSec','-p','TimeoutStopUSec','-p','KillMode','-p','Restart'],text=True,timeout=8)
        caps = dict(line.split('=',1) for line in raw_caps.splitlines() if '=' in line)
        assert caps['CPUQuotaPerSecUSec'] == ('32s' if folder == O else '1s')
        assert caps['MemoryMax'] == str((200 if folder == O else 1)*1024**3) and caps['MemorySwapMax'] == '0'
        assert caps['RuntimeMaxUSec'].replace(' ','') == ('1h' if folder == O else '1h1min30s')
        assert caps['TimeoutStopUSec'].replace(' ','') == '1min30s'
        assert caps['KillMode'] == 'control-group' and caps['Restart'] == 'no'
        p.create(folder/'parent_effective_bounds_v1.json',{'utc':datetime.now(timezone.utc).isoformat(),'original_owner':owner,'effective_properties':caps})
        owned.append(owner)
    print(json.dumps({'launched_once':True,'owners':owned,'combined_tokens':32768,'optimizer_steps':0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--review-sha256',required=True)
    launch(parser.parse_args().review_sha256)
