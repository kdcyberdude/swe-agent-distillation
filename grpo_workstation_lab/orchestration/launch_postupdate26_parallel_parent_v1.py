"""Root-only phased engineering26 actors, neutral sync, and two concurrent pairs."""
import argparse
import copy
import importlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from types import FunctionType

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters')]
import launch_context32k13_parent_v1 as parent
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease

HANDOFF = G / 'reports/postupdate26_parallel_conditional_CPU_handoff_v2.json'
HANDOFF_SHA = 'b4a67eb510423434628d3a1ed0954b40a7e2882e077263e9cb1c7a4fc431ac84'
CPU_PACKET = G / 'reports/postupdate26_parallel_parent_CPU_candidate_v1.json'
PAIR_ENTRY = G / 'adapters/postupdate26_pair_entry_v1.py'
load, require = parent.load, parent.require


def sources_and_entries():
    h = parent.checked(HANDOFF, HANDOFF_SHA)
    require(h['canonical_matched_policy_qualified'] is False, 'Engineering scope required')
    entries, pins = [], {}
    for entry in h['actors']:
        c = parent.checked(Path(entry['CPU_candidate']['path']), entry['CPU_candidate']['sha256'])
        t = parent.checked(Path(entry['root_binding_template']['path']), entry['root_binding_template']['sha256'])
        require(c['canonical_matched_policy_qualified'] is False and c['mode'] == 'engineering_diagnostic_only', 'No canonical qualification allowed')
        for relative, value in t['source_sha256'].items():
            require(relative not in pins or pins[relative] == value, 'Source closure conflict')
            pins[relative] = value
        for receipt in (entry['CPU_candidate'], entry['root_binding_template']):
            pins[str(Path(receipt['path']).relative_to(R))] = receipt['sha256']
        entries.append((entry,c,t))
    for path in (HANDOFF, Path(__file__), PAIR_ENTRY, G/'orchestration/launch_context32k13_parent_v1.py', G/'orchestration/qatservicev90_eval_parent_support_v1.py', G/'orchestration/lease_run_parallel_v1.py', G/'inventory/hardware.json'):
        pins[str(path.relative_to(R))] = p.sha(path)
    parent.verify_pins(pins)
    require([entry[0]['hardware'] for entry in entries] == ['5090','4090'], 'Exact two hardware namespaces required')
    return entries, pins


def _actual_export_native(entries):
    import postupdate26_controls_v1 as controls
    export = controls.export_identity()
    receipts = []
    for _, c, _ in entries:
        actor = importlib.import_module(Path(c['actor']['entry']).stem)
        receipts.extend(actor.require_restored_export(export))
    require(len(receipts) == 12 and receipts[:6] == receipts[6:], 'Same all-six restore required by both actors')
    pins = {str(Path(row['path']).relative_to(R)):row['sha256'] for row in receipts[:6]}
    for name in ('adapter_config.json','adapter_manifest.json','training_state.json','adapter_model.safetensors'):
        path = controls.UPDATED / name; pins[str(path.relative_to(R))] = p.sha(path)
    return export, pins


def actual_export_gate(entries):
    if Path(sys.executable).parent==R/'benchmarks/.venv/bin':return _actual_export_native(entries)
    raw=subprocess.check_output([str(R/'benchmarks/.venv/bin/python'),str(Path(__file__)),'--inspect-export'],text=True,timeout=90,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
    export,pins=json.loads(raw);return export,pins


def request(artifact, indices=(), port=None, *, ram=2, cpu=1, docker=0, timeout=600, service=None):
    hardware = load(G/'inventory/hardware.json')['gpus']
    req = {'artifact_root':str(artifact),'gpu_uuids':[hardware[i]['uuid'] for i in indices], 'physical_gpu_indices':list(indices), 'ports':[] if port is None else [port], 'per_gpu_peak_vram_gib_estimate':1, 'per_gpu_reserve_gib':1, 'cpu_threads':cpu, 'host_ram_peak_gib_estimate':ram, 'host_ram_reserve_gib':0, 'docker_slots':docker, 'disk_free_min_gib':50,'disk_output_quota_gib':8,'timeout_seconds':timeout,'timeout_stop_seconds':90}
    if indices: req['per_gpu_peak_vram_gib_estimate_by_index'] = [hardware[i]['memory_total_mib']/1024*.75 for i in indices]
    if service: req['uses_live_service'] = service
    return req


def resource_preflight(manifests):
    live = [row for row in load(lease.STATE)['leases'] if p.Ops().show(row['unit']).get('ActiveState') in ('active','activating')]
    ram = sum(row.get('host_ram_peak_gib_estimate',0)+row.get('host_ram_reserve_gib',0) for row in live)
    cpu = sum(row.get('cpu_threads',0) for row in live); docker = sum(row.get('docker_slots',0) for row in live)
    mem = {line.split(':')[0]:int(line.split()[1])/1024**2 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
    add_ram = sum(m['resource_request']['host_ram_peak_gib_estimate'] for m in manifests)
    require(ram+add_ram <= mem['MemTotal']-32 and add_ram <= mem['MemAvailable'], 'Aggregate host memory does not fit')
    require(cpu+sum(m['resource_request']['cpu_threads'] for m in manifests) <= (os.cpu_count() or 1), 'Aggregate CPU does not fit')
    require(docker+sum(m['resource_request']['docker_slots'] for m in manifests) <= 2, 'Two Docker slots maximum')
    require(hasattr(os,'pidfd_open'), 'System Python pidfd support required')
    for m in manifests:
        req=m['resource_request']; require(not Path(req['artifact_root']).exists(), 'Create-only artifact root already exists')
        require(p.Ops().show(m['unit']).get('ActiveState') not in ('active','activating'), 'Target unit is live')
        require(shutil.disk_usage(G).free/1024**3 >= req['disk_free_min_gib']+req['disk_output_quota_gib'], 'Disk headroom missing')
        for row in live:
            require(not set(req['gpu_uuids'])&set(row['gpu_uuids']) and not set(req['ports'])&set(row['ports']), 'Live lease conflict')
        for port in req['ports']:
            with socket.socket() as sock: sock.bind(('127.0.0.1',port))
    return {'aggregate_RAM_GiB':ram+add_ram,'aggregate_CPU':cpu+sum(m['resource_request']['cpu_threads'] for m in manifests),'aggregate_Docker_slots':docker+sum(m['resource_request']['docker_slots'] for m in manifests),'MemAvailable_GiB':mem['MemAvailable']}


def create_private(path):
    path.mkdir(mode=0o700); require(path.stat().st_mode&0o777 == 0o700, 'Private directory mode differs')


def launch(m, pins, resources, callback=lambda owner:None, allowed=None):
    out=Path(m['resource_request']['artifact_root']);create_private(out)
    m['source_sha256']=pins
    p.create(out/'manifest.json',m)
    p.create(out/'parent_admission_v1.json', {'root_authorized_once':True,'manifest_sha256':p.sha(out/'manifest.json'),'mode':'engineering_diagnostic_only','canonical_matched_policy_qualified':False,'optimizer_admission':False,'source_sha256':pins,**resources})
    return parent.launch_owned(m,out,callback,allowed=allowed or [m['command']])


def actor_owner(c):
    out=G/'experiments'/c['actor']['id'];owner=load(out/'parent_owned_v1.json')
    now=p.identity(p.Ops(),owner['unit'],owner['allowed_cmdlines'],invocation=owner['invocation_id'])
    require(all(now[key]==owner[key] for key in ('main_pid','main_start_ticks','control_group')), 'Original actor changed')
    return owner


def _selected_snapshot_native(c):
    """Reuse unchanged selected-byte attestation with exact current unit/UUID/port bindings."""
    import vllm30_v2_natural14_live_witness_v1 as resident
    from server_worker_identity import _members,_process,_compute_map
    from real5_live_witness_v1 import _socket_owner
    from vllm30_v2_natural4_boot_clock_v1 import process_start_epoch_ns
    owner=actor_owner(c); a=c['actor']; actor=importlib.import_module(Path(a['entry']).stem)
    actor.verify_sources();out=actor.ARTIFACT
    config=load(out/'server_config.json');require(config['argv']==a['argv'] and config['canonical_matched_policy_qualified'] is False,'Actual frozen server config differs')
    props=p.Ops().show(owner['unit']);members=_members(Path('/sys/fs/cgroup')/owner['control_group'].lstrip('/'))
    compute=_compute_map(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=8))
    wall,boot,hz=time.time_ns(),time.clock_gettime_ns(7),os.sysconf('SC_CLK_TCK')
    processes={pid:_process(pid,Path('/proc')) for pid in members}
    for row in processes.values():row['start_time_ns']=process_start_epoch_ns(row['start_ticks'],wall_ns=wall,boottime_ns=boot,hz=hz)
    port=a['argv'][a['argv'].index('--port')+1]
    listener=_socket_owner(subprocess.check_output(['ss','-H','-ltnp',f'( sport = :{port} )'],text=True,timeout=8),host='127.0.0.1',port=int(port))
    require(listener==owner['main_pid'],'Exact actor socket owner differs')
    uuids=[load(G/'inventory/hardware.json')['gpus'][i]['uuid'] for i in a['resources']['physical_gpu_indices']]
    attest=FunctionType(resident.attest_pre.__code__,{**resident.__dict__,'UNIT':owner['unit'],'CGROUP':owner['control_group'],'UUIDS':tuple(uuids)},resident.attest_pre.__name__,resident.attest_pre.__defaults__)
    attest.__kwdefaults__=resident.attest_pre.__kwdefaults__
    selected=attest(properties=props,members=members,compute=compute,processes=processes,artifact=out,check_local=False,require_no_request=False,listener_owners={listener})
    installed=resident.check_small_source_pins(resident.VLLM_ROOT)
    for worker in selected['workers']:
        rank,pid=worker['pp_rank'],worker['pid'];row,digest=resident._json(out/'resident'/f'resident-pp{rank}-{pid}.json')
        checkpoint,tensors=resident._expected_selected(rank)
        require(digest==worker['resident_sha256'] and row['max_model_len']==32768 and row['checkpoint']==checkpoint and row['selected_tensors']==tensors and row['installed_source_sha256']==installed,'Actual selected base/source differs')
        scope,_=resident._json(out/'imports'/f'training-scope-{pid}.json')
        require(scope['invocation_id']==owner['invocation_id'] and scope['activation_capture_dir']==str(out/'capture') and scope['strict_capture_env_present'] is True and scope['max_model_len']==32768,'Actual strict activation scope differs')
    current=actor_owner(c);require(current==owner and _members(Path('/sys/fs/cgroup')/owner['control_group'].lstrip('/'))==members,'Actor changed during selected readout')
    return owner,selected


def selected_snapshot(c):
    if Path(sys.executable).parent==R/'benchmarks/.venv/bin':return _selected_snapshot_native(c)
    label='5090' if c['actor']['resources']['physical_gpu_indices']==[0,1,5] else '4090'
    raw=subprocess.check_output([str(R/'benchmarks/.venv/bin/python'),str(Path(__file__)),'--snapshot-candidate',label],text=True,timeout=45,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
    owner,selected=json.loads(raw);return owner,selected


def manifests_for(stage, entries, pins, export=None):
    manifests=[]
    for entry,c,t in entries:
        a=c['actor'];label=entry['hardware'];out=G/'experiments'/a['id']
        if stage=='actors':
            req=request(out,a['resources']['physical_gpu_indices'],int(a['argv'][a['argv'].index('--port')+1]),ram=80,cpu=8,timeout=7200)
            m={'id':a['id'],'unit':a['unit'],'command':a['root_command'],'resource_request':req}
        elif stage=='sync':
            s=c['sync_probe'];out=Path(s['manifest']).parent
            m={'id':s['id'],'unit':s['unit'],'command':s['root_command'],'resource_request':request(out,ram=2,cpu=1,timeout=600,service=a['unit'])}
        else:
            out=G/'experiments'/('POSTUPDATEPAIR26_'+label+'V1')
            ident=out.name
            commands=copy.deepcopy(c['validation']['commands'])
            for ordinal,row in enumerate(commands):
                args=row['argv'];args[args.index('--output-dir')+1]=str(out/row['arm']/f'attempt_{ordinal:02d}_seed_{row["seed"]}')
                if export:row['argv']=[export['adapter_tensor_sha256'] if x=='__ACTUAL_EXPORTED_ADAPTER_TENSOR_SHA256__' else x for x in row['argv']]
            command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=',str(R/'benchmarks/.venv/bin/python'),str(PAIR_ENTRY),'--manifest',str(out/'manifest.json')]
            m={'id':ident,'unit':'grpo-lab-'+ident.lower()+'.service','command':command,'resource_request':request(out,ram=12,cpu=4,docker=1,timeout=3600,service=a['unit']),'pair_commands':commands,'actor_CPU_candidate':entry['CPU_candidate'],'sync_result_path':str(Path(c['sync_probe']['manifest']).parent/'result.json'),'episode_timeout_seconds':1500}
        m.update(schema_version=1,mode='engineering_diagnostic_only',canonical_matched_policy_qualified=False,optimizer_admission=False,source_sha256=pins)
        manifests.append(m)
    return manifests


def sync_completed(entries, export):
    pins={}
    for _,c,_ in entries:
        path=Path(c['sync_probe']['manifest']).parent/'result.json';row=load(path)
        require(row['status']=='complete_all3PP_native_request_active_adapter_bytes_and_scores_verified' and row['adapter_loaded_and_selected_on_all3PP_verified'] is True and row['adapter_tensor_sha256']==export['adapter_tensor_sha256'] and row['request_count']==4,'Actual four-request/all3PP sync must pass')
        pins[str(path.relative_to(R))]=p.sha(path)
        for name,digest in row['receipt_sha256'].items():
            receipt=path.parent/name;require(p.sha(receipt)==digest,'Actual sync receipt changed');pins[str(receipt.relative_to(R))]=digest
        selected_snapshot(c)
    return pins


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=('actors','sync','pairs'),default='actors');parser.add_argument('--execute',action='store_true');parser.add_argument('--packet-sha');parser.add_argument('--snapshot-candidate',choices=('5090','4090'));parser.add_argument('--inspect-export',action='store_true');args=parser.parse_args()
    entries,pins=sources_and_entries()
    if args.inspect_export:
        require(not args.execute and not args.snapshot_candidate and Path(sys.executable).parent==R/'benchmarks/.venv/bin','Read-only export check needs benchmark Python')
        print(json.dumps(_actual_export_native(entries)));return
    if args.snapshot_candidate:
        require(not args.execute and Path(sys.executable).parent==R/'benchmarks/.venv/bin','Read-only witness needs benchmark Python')
        candidate=next(c for entry,c,_ in entries if entry['hardware']==args.snapshot_candidate)
        print(json.dumps(_selected_snapshot_native(candidate)));return
    if not args.execute:
        compact=[{key:value for key,value in manifest.items() if key!='source_sha256'} for manifest in manifests_for(args.stage,entries,pins)]
        print(json.dumps({'status':'CPU_default_dry_no_actions','stage':args.stage,'source_count':len(pins),'manifests':compact,'actual_export_required_only_on_execute':True,'runtime_admission':False,'optimizer_admission':False}));return
    packet=parent.checked(CPU_PACKET,args.packet_sha or '')
    require(packet['CUDA_initialized'] is False and packet['CPU_checks_status']=='pass','Frozen controller CPU gate required')
    parent.verify_pins(packet['source_sha256']);pins.update(packet['source_sha256']);pins[str(CPU_PACKET.relative_to(R))]=p.sha(CPU_PACKET)
    export,actual=actual_export_gate(entries);pins.update(actual)
    if args.stage=='pairs':pins.update(sync_completed(entries,export))
    manifests=manifests_for(args.stage,entries,pins,export);resources=resource_preflight(manifests);owners=[]
    try:
        for (_,c,t),m in zip(entries,manifests):
            if args.stage=='actors':
                a=c['actor'];served=a['argv'];allowed=[a['root_command'][2:],served,[str(R/'benchmarks/.venv/bin/python'),*served]]
                owner=launch(m,pins,resources,allowed=allowed)
            elif args.stage=='sync':
                owner,selected=selected_snapshot(c)
                probe=copy.deepcopy(t['sync_probe_manifest_template']);probe.update(root_authorized_once=True,original_service_owner=owner,workers=selected['workers'],server_config_sha256=p.sha(G/'experiments'/c['actor']['id']/'server_config.json'),adapter_tensor_sha256=export['adapter_tensor_sha256'],source_sha256=pins)
                # The lease manifest and probe admission are one file; the unchanged probe reads only its own bound fields.
                m.update(probe);m['command']=c['sync_probe']['root_command'];m['id']=c['sync_probe']['id'];m['unit']=c['sync_probe']['unit']
                owner=launch(m,pins,resources)
            else:
                actual_command=m['command'][2:]
                def bound(owner,m=m):
                    subprocess.run(['systemctl','--user','set-property','--runtime',m['unit'],'MemoryMax=4294967296','CPUQuota=200%'],check=True,capture_output=True,text=True,timeout=8)
                    text=subprocess.check_output(['systemctl','--user','show',m['unit'],'-p','MemoryMax','-p','MemorySwapMax','-p','CPUQuotaPerSecUSec','-p','KillMode','-p','Restart'],text=True,timeout=8)
                    props=dict(line.split('=',1) for line in text.splitlines() if '=' in line)
                    require(props.get('MemoryMax')=='4294967296' and props.get('MemorySwapMax')=='0' and props.get('CPUQuotaPerSecUSec')=='2s' and props.get('KillMode')=='control-group' and props.get('Restart')=='no','Actual pair process bounds differ')
                    p.create(Path(m['resource_request']['artifact_root'])/'parent_pair_effective_bounds_v1.json',{'original_owner':owner,'actual_properties':props,'process_MemoryMax_bytes':4294967296,'Docker_memory_limit_bytes':8589934592,'aggregate_RAM_reservation_GiB':12,'Docker_CPU_limit':2,'process_CPU_quota':2,'aggregate_CPU_reservation':4})
                owner=launch(m,pins,resources,callback=bound,allowed=[actual_command])
            owners.append((owner,Path(m['resource_request']['artifact_root'])))
    except BaseException:
        for owner,out in reversed(owners):parent.cleanup(owner,out)
        raise
    print(json.dumps({'launched_once':True,'stage':args.stage,'owners':[owner for owner,_ in owners],'mode':'engineering_diagnostic_only','canonical_matched_policy_qualified':False,'resources':resources}),flush=True)


if __name__=='__main__':main()
