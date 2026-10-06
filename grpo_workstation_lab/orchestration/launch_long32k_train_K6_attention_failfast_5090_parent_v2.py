"""Root-only conditional counterexample replay; default dry performs no actions."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_postupdate27_parallel_parent_v1 as parallel

ID = 'LONG32KTRAINK6ATTENTIONFAILFASTWORLD35090V2'
UNIT = 'grpo-lab-long32ktraink6attentionfailfastworld35090v2.service'
O = G / 'experiments' / ID
PACKET = G / 'reports/long32k_train_K6_attention_failfast_world3_5090_replay_v2_CPU_candidate.json'
EVIDENCE = G / 'experiments/LONG32KTRAINK6POSTCOMPACTIONCPU1/evidence_v1.json'
ENTRY = G / 'adapters/long32k_train_K6_attention_failfast_world3_5090_replay_v2.py'
REVIEW = G / 'reports/long32k_train_K6_postcompaction_replay_independent_CPU_source_review_v2.json'
p, require = parallel.p, parallel.require
ORIGINALS = (
    ('LONG32KTRAINK6COLLECT1', 'grpo-lab-long32ktraink6collect1.service', 589609, 5862969, '9a802679237842a4978512f7a9bcd386'),
    ('LONG32KSUMMARYACTOR2', 'grpo-lab-long32ksummaryactor2.service', 575127, 5743746, 'a20fd8087afd45aab933e2672414d876'))


def build(packet_sha):
    packet = parallel.parent.checked(PACKET, packet_sha)
    require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and packet['optimizer_admission'] is False and packet['whole_K6_training_admission'] is False,
        'Frozen conditional CPU source packet required')
    template = parallel.parent.checked(Path(packet['root_template_path']), packet['root_template_sha256'])
    manifest = copy.deepcopy(template['manifest'])
    require(manifest['id'] == ID and manifest['unit'] == UNIT
        and manifest['resource_request']['physical_gpu_indices'] == [0, 1, 5]
        and manifest['diagnostic_strategy'] == 'fixed_order_candidate26_first_counterexample_or_all_actions_pass',
        'Exact fixed-order TRAIN subset namespace required')
    pins = dict(packet['source_sha256'])
    pins[str(PACKET.relative_to(R))] = packet_sha
    require(pins.get(str(Path(__file__).relative_to(R))) == p.sha(Path(__file__)), 'Reviewed parent source changed')
    manifest['source_sha256'] = pins
    return manifest


def add_receipt(manifest, path, expected):
    path = Path(path).resolve()
    require(path.is_relative_to(R), 'Actual receipt escaped repository')
    value = parallel.parent.checked(path, expected)
    relative = str(path.relative_to(R))
    require(relative not in manifest['source_sha256'] or manifest['source_sha256'][relative] == expected,
        'Actual source receipt conflicts with frozen closure')
    manifest['source_sha256'][relative] = expected
    return value


def cleanup_gate(manifest, original, receipt_path, receipt_sha):
    name, unit, pid, ticks, invocation = original
    out = G / 'experiments' / name
    require(Path(receipt_path).resolve().parent == out, 'Original namespace cleanup receipt required')
    owner = parallel.load(out / 'parent_owned_v1.json')
    require((owner['unit'], owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) ==
        (unit, pid, ticks, invocation), 'Original admitted collector/actor owner changed')
    receipt = add_receipt(manifest, receipt_path, receipt_sha)
    require(receipt['original_owner'] == owner and receipt['lease_reconciled'] is True
        and receipt['all_original_workers_gone'] is True, 'Exact original cleanup and lease receipt required')
    terminal = p.terminal_owned(p.Ops(), owner)
    require(all(receipt['terminal'].get(key) == value for key, value in terminal.items()),
        'Saved original terminal proof differs from live terminal state')
    state = parallel.load(parallel.lease.STATE)
    matches = [row for row in state['leases'] if row.get('id') == name and row.get('unit') == unit
        and row.get('main_pid_at_launch') == str(pid)]
    require(len(matches) == 1 and (matches[0].get('ended') is True or matches[0].get('state_at_launch') == 'ended')
        and not any(row.get('id') == name for row in state['active_lab_jobs']),
        'Original collector/actor lease is not terminal and reconciled')
    for source in (out / 'parent_owned_v1.json', out / 'manifest.json'):
        add_receipt(manifest, source, p.sha(source))
    return {'original_owner': owner, 'cleanup_path': str(Path(receipt_path).resolve()),
        'cleanup_sha256': receipt_sha, 'actual_terminal': terminal, 'lease_ended': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--packet-sha', required=True)
    parser.add_argument('--evidence-sha')
    parser.add_argument('--cost-budget', type=Path)
    parser.add_argument('--cost-budget-sha')
    parser.add_argument('--review-sha')
    parser.add_argument('--collector-cleanup', type=Path)
    parser.add_argument('--collector-cleanup-sha')
    parser.add_argument('--actor-cleanup', type=Path)
    parser.add_argument('--actor-cleanup-sha')
    args = parser.parse_args(); manifest = build(args.packet_sha)
    if not args.execute:
        print(json.dumps({'status':'CPU_default_dry_no_actions','id':ID,'source_count':len(manifest['source_sha256']),
            'actual_evidence_sha256':None,'actual_root_budget_sha256':None,'actual_timeout_seconds':None,
            'launch_admitted':False,'optimizer_admission':False,'whole_K6_training_admission':False}))
        return
    require(all((args.evidence_sha,args.cost_budget,args.cost_budget_sha,args.review_sha,
        args.collector_cleanup,args.collector_cleanup_sha,args.actor_cleanup,args.actor_cleanup_sha)),
        'Actual evidence, root count budget, review and exact actor/collector cleanup SHAs required')
    require(not args.cost_budget.resolve().is_relative_to(O), 'Create-only output cannot contain the preexisting cost receipt')
    evidence = add_receipt(manifest, EVIDENCE, args.evidence_sha)
    for relative, expected in evidence['source_sha256'].items():
        require(relative not in manifest['source_sha256'] or manifest['source_sha256'][relative] == expected,
            'Actual six-rollout evidence conflicts with frozen source closure')
        manifest['source_sha256'][relative] = expected
    budget = add_receipt(manifest, args.cost_budget, args.cost_budget_sha)
    require(budget['root_authorized'] is True and budget['actual_evidence_sha256'] == args.evidence_sha
        and type(budget['admitted_timeout_seconds']) is int and budget['admitted_timeout_seconds'] > 0,
        'Actual count-based root budget required; no future or fixed timeout admitted')
    for spec in budget['measured_reference_proofs']: add_receipt(manifest, spec['path'], spec['sha256'])
    review = add_receipt(manifest, REVIEW, args.review_sha)
    require(review['parent_launcher_sha256'] == p.sha(Path(__file__)), 'Focused changed-parent review missing')
    amendment = manifest['root_resource_amendment']
    value = add_receipt(manifest, amendment['path'], amendment['sha256'])
    require(value['same_actual_owner_verified'] is True and value['GPU_model_math_or_protocol_changed'] is False
        and value['unchanged_zero_swap'] is True and value['after_actual_memory_max_bytes'] == 64*1024**3,
        'Unchanged measured controlled4090 actor resource amendment required')
    cleanup = [cleanup_gate(manifest, ORIGINALS[0], args.collector_cleanup, args.collector_cleanup_sha),
        cleanup_gate(manifest, ORIGINALS[1], args.actor_cleanup, args.actor_cleanup_sha)]
    manifest['actual_postcompaction_evidence'] = {'path':str(EVIDENCE),'sha256':args.evidence_sha}
    manifest['actual_count_based_runtime_budget'] = {'path':str(args.cost_budget.resolve()),'sha256':args.cost_budget_sha}
    manifest['independent_binding_review'] = {'path':str(REVIEW),'sha256':args.review_sha}
    manifest['resource_request']['timeout_seconds'] = budget['admitted_timeout_seconds']
    manifest['status'] = 'root_prepared_fixed_order_postcompaction_counterexample_diagnostic'
    parallel.parent.verify_pins(manifest['source_sha256'])
    accounted = copy.deepcopy(manifest)
    accounted['resource_request']['host_ram_peak_gib_estimate'] += accounted['resource_request']['host_ram_reserve_gib']
    accounted['resource_request']['host_ram_reserve_gib'] = 0
    resources = parallel.resource_preflight([accounted])
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=8)
    require(not any(line.split(',')[0].strip() in manifest['resource_request']['gpu_uuids'] for line in apps.splitlines()),
        'A selected5090 GPU still has a compute process')
    parallel.create_private(O); p.create(O / 'manifest.json', manifest)
    subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(ENTRY),'--manifest',str(O/'manifest.json'),'--preflight-only'],
        check=True,timeout=900,capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'',
            'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
    p.create(O/'parent_admission_v1.json',{'root_authorized_once':True,'manifest_sha256':p.sha(O/'manifest.json'),
        'diagnostic_only':True,'training_role_eligible':True,'optimizer_admission':False,
        'canonical_matched_policy_qualified':False,'whole_K6_training_admission':False,
        'summary_fidelity_qualification':'not_granted_by_numerical_diagnostic','prior_exact_cleanup':cleanup,**resources})
    owner = parallel.parent.launch_owned(manifest,O,lambda owner:None)
    print(json.dumps({'launched_once':True,'original_owner':owner,'resources':resources,
        'optimizer_admission':False,'whole_K6_training_admission':False}),flush=True)


if __name__ == '__main__':main()
