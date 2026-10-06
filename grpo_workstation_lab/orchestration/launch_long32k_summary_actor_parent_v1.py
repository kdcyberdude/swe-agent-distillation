"""Root-only fresh compiled93 actor for one base-only long validation episode."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G/'orchestration'), str(G/'adapters')]
import launch_postupdate27_parallel_parent_v1 as old
import long32k_summary_actor_v1 as actor

PACKET = G/'reports/long32k_summary_actor_v1_CPU_candidate.json'
load, require, p = old.load, old.require, old.p
NEW = ('adapters/long32k_summary_actor_v1.py', 'adapters/long32k_summary_tmp_v1.py',
       'adapters/long32k_summary_activation_site_v1/sitecustomize.py',
       'orchestration/launch_long32k_summary_actor_parent_v1.py',
       'tests/test_long32k_summary_actor_v1.py')


def source_candidate():
    entries, pins = old.sources_and_entries()
    c = copy.deepcopy(entries[0][1]); a = c['actor']
    a.update(id=actor.EXPERIMENT_ID, unit=actor.UNIT, entry=str(Path(actor.__file__)),
             argv=actor.argv(), root_command=['/usr/bin/env', '--chdir='+str(R),
             str(R/'benchmarks/.venv/bin/python'), str(Path(actor.__file__)), '--execute'],
             environment=actor.launch_env({}))
    a['resources'].update(timeout_seconds=7200)
    a['episode_requested_alias'] = actor.controls.MODEL
    a['frozen_compactor_alias'] = actor.controls.MODEL
    for relative in NEW: pins['grpo_workstation_lab/'+relative] = p.sha(G/relative)
    for name in ('actual_genuine_K6_engineering27_cycle_verified_v1.json',
                 'actual_engineering27_parallel_neutral_serving_verified_v1.json'):
        path=G/'reports'/name; pins[str(path.relative_to(R))]=p.sha(path)
    return entries, c, pins


def manifest(c, pins):
    a=c['actor']; out=G/'experiments'/a['id']
    return {'schema_version':1, 'id':a['id'], 'unit':a['unit'], 'command':a['root_command'],
        'resource_request':old.request(out,[0,1,5],8028,ram=80,cpu=8,timeout=7200),
        'source_sha256':pins, 'mode':'baseline_validation_compaction_diagnostic',
        'canonical_matched_policy_qualified':False, 'optimizer_admission':False,
        'episode_requested_alias':actor.controls.MODEL, 'frozen_compactor_alias':actor.controls.MODEL}


def selected_snapshot(c):
    if Path(sys.executable).parent == R/'benchmarks/.venv/bin':return old._selected_snapshot_native(c)
    raw=subprocess.check_output([str(R/'benchmarks/.venv/bin/python'),str(Path(__file__)),
        '--inspect-snapshot'],text=True,timeout=60,env={**os.environ,'CUDA_VISIBLE_DEVICES':'',
        'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
    return json.loads(raw)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true')
    ap.add_argument('--packet-sha');ap.add_argument('--inspect-snapshot',action='store_true');args=ap.parse_args()
    entries,c,pins=source_candidate();m=manifest(c,pins)
    if args.inspect_snapshot:
        require(not args.execute and Path(sys.executable).parent==R/'benchmarks/.venv/bin', 'CPU witness interpreter required')
        print(json.dumps(old._selected_snapshot_native(c)));return
    if not args.execute:
        print(json.dumps({'status':'CPU_default_dry_no_actions','source_count':len(pins),
            'manifest':{k:v for k,v in m.items() if k!='source_sha256'},'actor':c['actor'],
            'runtime_admission':False,'optimizer_admission':False}));return
    packet=old.parent.checked(PACKET,args.packet_sha or '')
    require(packet['CPU_checks_status']=='pass' and packet['CUDA_initialized'] is False, 'Focused CPU packet required')
    require(packet['source_sha256']==pins, 'Exact fresh source closure required')
    old.parent.verify_pins(pins); pins[str(PACKET.relative_to(R))]=p.sha(PACKET)
    cycle=load(G/'reports/actual_genuine_K6_engineering27_cycle_verified_v1.json')
    require(cycle['actual_all6_zero_step_restore_verified'] is True and cycle['actual_all6_saved_optimizer_step1_and_RNG_exact'] is True, 'Actual complete cycle required')
    export,actual=old.actual_export_gate(entries);pins.update(actual)
    m['adapter_tensor_sha256']=export['adapter_tensor_sha256']
    resources=old.resource_preflight([m]); a=c['actor'];allowed=[a['root_command'][2:],a['argv'],[str(R/'benchmarks/.venv/bin/python'),*a['argv']]]
    owner=old.launch(m,pins,resources,allowed=allowed)
    print(json.dumps({'launched_once':True,'original_owner':owner,'resources':resources,
        'episode_requested_alias':actor.controls.MODEL,'canonical_matched_policy_qualified':False}),flush=True)


if __name__=='__main__':main()
