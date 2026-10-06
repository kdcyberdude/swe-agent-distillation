"""Root-only fixed rows6:12; dry mode has no live-service or runtime actions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import FunctionType
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import launch_controlled_resum_4090_panel_parent_v1 as previous
import controlled_resum_4090_common_v2 as c
import controlled_resum_4090_panel_entry_v2 as entry
import controlled_resum_4090_capture_runner_v2 as runner
import read_controlled_resum_4090_panel_CPU_v1 as pilot
parent=previous.parent;parallel=previous.parallel
PACKET=LAB/'reports/controlled_resum_4090_panel_CPU_candidate_v2.json'
_SCOPE={**previous.__dict__,'c':c,'entry':entry,'runner':runner,'__file__':__file__}
c.require(previous.build.__code__.co_consts.count((3,3,3,4,4,4))==1,'Frozen queue check shape differs')
_build=FunctionType(previous.build.__code__.replace(co_consts=tuple(
    (8,8,8,19,19,19) if value==(3,3,3,4,4,4) else value for value in previous.build.__code__.co_consts)),_SCOPE)
ready_actor=FunctionType(previous.ready_actor.__code__,_SCOPE)
NEW=('adapters/controlled_resum_4090_common_v2.py','adapters/controlled_resum_4090_capture_runner_v2.py',
    'adapters/controlled_resum_4090_panel_entry_v2.py','orchestration/launch_controlled_resum_4090_panel_parent_v2.py',
    'tests/test_controlled_resum_4090_panel_v2.py')


def build():
    manifest=_build()
    for relative in (*NEW,'adapters/controlled_resum_4090_common_v1.py',
        'adapters/controlled_resum_4090_panel_entry_v1.py','adapters/controlled_resum_4090_capture_runner_v1.py',
        'orchestration/launch_controlled_resum_4090_panel_parent_v1.py',
        'orchestration/read_controlled_resum_4090_panel_CPU_v1.py'):
        manifest['source_sha256']['grpo_workstation_lab/'+relative]=c.digest(LAB/relative)
    manifest['fixed_original_worker_queue_slice']=[6,12]
    manifest['remaining_actor_runtime_required_seconds']=11580
    manifest['admission_requirements']=['prior_all_six_terminal_actual_cost_readout',
        'prior_exact_owned_pilot_lease_ended','same_original_warm_actor_64GiB',
        'fresh_bounded_actor_runtime_remaining_11580_seconds_or_verified_runtime_only_extension']
    return manifest


def check_pilot(report):
    c.require(report['kind']=='controlled_resum_4090_panel_CPU_readout_v1' and
        report['status']=='final_six_cell_readout' and report['planned_cells']==6 and
        report['terminal_cells']==6 and report['pending_cells']==0 and
        report['cost_denominator_is_all_six_planned_cells_when_terminal'] is True,
        'Initial six terminal actual measured-cost readout required')
    records=report['records']
    c.require([(x['order'],x['task_number'],x['arm']) for x in records]==[(i,task,arm) for i,(task,arm) in enumerate(pilot.ORDER)] and
        all(x['status'] in ('complete','timeout','error') for x in records),'Initial six order/terminal ledger differs')
    expected=sum(x['status'] in ('timeout','error') or (x['status']=='complete' and x['qualified_resolved'] is False)
        for x in records)
    c.require(expected==report['failure_cells_including_unresolved_complete'],'Failures must remain counted')
    c.require(all(x['actual_HTTP_cost']['cost_observation_complete'] is True for x in records),
        'All-six actual HTTP costs required')
    c.require(not any(x['status'] in ('timeout','error') for x in records),
        'Recorded execution/capture failure must be isolated before expansion')
    return expected


def runtime_guard(runtime_us,active_us,now_us,original_seconds,amendment,owner):
    c.require(type(runtime_us) is int and 0<runtime_us<2**63 and active_us>0,
        'Finite actual actor timer required')
    if runtime_us!=original_seconds*1000000:
        c.require(amendment is not None and amendment['original_owner']==owner and
            amendment['same_actual_owner_verified'] is True and
            amendment['kind']=='owned_warm_actor_runtime_only_amendment_v1' and
            amendment['unchanged_GPU_model_math_and_sampling'] is True and
            amendment['unchanged_memory_limits'] is True and amendment['original_user_deadline_changed'] is False and
            amendment['original_manifest_timeout_seconds']==original_seconds and
            amendment['effective_actual_runtime_max_seconds']*1000000==runtime_us,
            'Exact runtime-only amendment receipt required')
    remaining=(active_us+runtime_us-now_us)/1000000
    c.require(remaining>=11580,'Actor runtime remaining below11580s; root must apply and record a bounded runtime-only amendment first')
    return remaining


def admission(path,owner,runtime_amendment=None):
    path=path.resolve();c.require(path.parent==LAB/'reports','Actual cost readout must be a frozen lab report')
    report=c.load(path);failure_count=check_pilot(report);parent.verify_pins(report['source_sha256'])
    fresh=pilot.readout(final=True)
    for key in ('records','paired_triplets','pilot_wall_seconds','terminal_cells','pending_cells',
        'failure_cells_including_unresolved_complete','cost_denominator_is_all_six_planned_cells_when_terminal'):
        c.require(report[key]==fresh[key],'Actual final pilot readout changed: '+key)
    old_owner=c.load(pilot.PANEL/'parent_owned_v1.json');props=c.p.Ops().show(previous.c.PANEL_UNIT)
    c.require(props.get('ActiveState') in ('inactive','failed') and
        props.get('InvocationID') in ('',old_owner['invocation_id']) and
        not (Path('/sys/fs/cgroup')/old_owner['control_group'].lstrip('/')).exists(),
        'Original pilot must be terminal with empty original cgroup')
    state=c.load(parallel.lease.STATE)
    prior=[x for x in state['leases'] if x.get('id')==pilot.PANEL.name and x.get('unit')==previous.c.PANEL_UNIT
        and x.get('main_pid_at_launch')==str(old_owner['main_pid'])]
    c.require(len(prior)==1 and (prior[0].get('ended') is True or prior[0].get('state_at_launch')=='ended') and
        not any(x.get('id')==pilot.PANEL.name for x in state['active_lab_jobs']),'Exact original pilot lease must be ended')
    c.require((owner['main_pid'],owner['main_start_ticks'],owner['invocation_id'])==
        (492236,5156869,'ae3194523f2d445da9f5ea62d5c2c888'),'Same original warm4090 actor required')
    memory_path=c.ACTOR/'parent_actual_warm_memory_bound_amendment_v1.json';memory=c.load(memory_path)
    c.require(memory['original_owner']==owner and memory['same_actual_owner_verified'] is True and
        memory['GPU_model_math_or_protocol_changed'] is False and memory['after_actual_memory_max_bytes']==68719476736 and
        memory['unchanged_manifest_sha256']==c.digest(c.ACTOR/'manifest.json') and
        memory['unchanged_server_config_sha256']==c.digest(c.ACTOR/'server_config.json'),'Actual warm64GiB actor amendment required')
    group=Path('/sys/fs/cgroup')/owner['control_group'].lstrip('/')
    c.require((group/'memory.max').read_text().strip()=='68719476736' and
        (group/'memory.swap.max').read_text().strip()=='0','Actual actor64GiB/zero-swap bound differs')
    unit_path='/org/freedesktop/systemd1/unit/'+c.ACTOR_UNIT.replace('_','_5f').replace('-','_2d').replace('.','_2e')
    timer=subprocess.check_output(['busctl','--user','get-property','org.freedesktop.systemd1',unit_path,
        'org.freedesktop.systemd1.Service','RuntimeMaxUSec'],text=True,timeout=8).split()
    c.require(len(timer)==2 and timer[0]=='t','Actual UInt64 actor runtime required');runtime=int(timer[1])
    active=int(subprocess.check_output(['systemctl','--user','show',c.ACTOR_UNIT,
        '--property=ActiveEnterTimestampMonotonic','--value'],text=True,timeout=8).strip())
    actor_manifest=c.load(c.ACTOR/'manifest.json');amendment=None;pins={str(path.relative_to(ROOT)):c.digest(path),
        str(memory_path.relative_to(ROOT)):c.digest(memory_path)}
    if runtime_amendment is not None:
        runtime_amendment=runtime_amendment.resolve();c.require(runtime_amendment.is_relative_to(c.ACTOR),
            'Root actor runtime receipt path required');amendment=c.load(runtime_amendment)
        c.require(amendment['unchanged_manifest_sha256']==c.digest(c.ACTOR/'manifest.json') and
            amendment['unchanged_server_config_sha256']==c.digest(c.ACTOR/'server_config.json'),
            'Runtime-only amendment must preserve original actor source/config binding')
        pins[str(runtime_amendment.relative_to(ROOT))]=c.digest(runtime_amendment)
    remaining=runtime_guard(runtime,active,time.monotonic_ns()//1000,
        actor_manifest['resource_request']['timeout_seconds'],amendment,owner)
    actor_leases=[x for x in state['leases'] if x.get('id')==c.ACTOR.name and x.get('unit')==c.ACTOR_UNIT
        and not x.get('ended') and x.get('state_at_launch')!='ended']
    c.require(len(actor_leases)==1 and actor_leases[0]['host_ram_peak_gib_estimate']==64 and
        actor_leases[0].get('effective_timeout_seconds',actor_leases[0]['timeout_seconds'])*1000000==runtime,
        'Actual resource/runtime amendment must be reconciled in actor lease')
    return {'prior_readout_sha256':c.digest(path),'prior_failure_count_including_unresolved':failure_count,
        'prior_all_six_terminal_and_measured':True,'prior_exact_lease_ended':True,
        'actual_actor_MemoryMax_bytes':68719476736,'actual_actor_RuntimeMax_usec':runtime,
        'actual_actor_remaining_seconds_at_admission':remaining,'original_actor_owner':owner,
        'outcomes_not_used_to_select_next_six':True,'automatic_expansion':False},pins


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--packet-sha');parser.add_argument('--pilot-readout',type=Path)
    parser.add_argument('--actor-runtime-amendment',type=Path);args=parser.parse_args();manifest=build()
    if not args.execute:
        print(json.dumps({'status':'CPU_default_dry_no_actions','fixed_plan_slice':[6,12],
            'tasks':[8,19],'cells':6,'source_count':len(manifest['source_sha256']),
            'resource_request':manifest['resource_request'],'launch_admitted':False}));return
    packet=parent.checked(PACKET,args.packet_sha or '')
    c.require(packet['CPU_checks_passed']==3 and packet['CUDA_initialized'] is False and
        packet['source_sha256']==manifest['source_sha256'],'Exact new focused CPU source packet required')
    parent.verify_pins(packet['source_sha256']);c.require(args.pilot_readout is not None,'All-six actual measured readout required')
    owner,ready=ready_actor();gate,pins=admission(args.pilot_readout,owner,args.actor_runtime_amendment)
    manifest['source_sha256'].update(pins);manifest['source_sha256'][str(PACKET.relative_to(ROOT))]=c.digest(PACKET)
    manifest.update(original_actor_owner=owner,server_config_sha256=ready['server_config_sha256'],prior_pilot_actual_admission=gate)
    for name in ('manifest.json','parent_owned_v1.json','server_config.json'):
        path=c.ACTOR/name;manifest['source_sha256'][str(path.relative_to(ROOT))]=c.digest(path)
    resources=parallel.resource_preflight([manifest]);c.PANEL.mkdir(mode=0o700)
    c.p.create(c.PANEL/'actual_actor_startup_capacity_v1.json',ready);c.p.create(c.PANEL/'manifest.json',manifest)
    c.p.create(c.PANEL/'parent_admission_v1.json',{'root_authorized_once':True,
        'manifest_sha256':c.digest(c.PANEL/'manifest.json'),**resources,'prior_pilot_actual_admission':gate,
        'mode':'controlled_inference_only','automatic_expansion':False,'optimizer_admission':False})
    def bounds(owner):
        subprocess.run(['systemctl','--user','set-property','--runtime',c.PANEL_UNIT,'MemoryMax=4294967296','CPUQuota=200%'],
            check=True,capture_output=True,text=True,timeout=8)
        raw=subprocess.check_output(['systemctl','--user','show',c.PANEL_UNIT,'-p','MemoryMax','-p','MemorySwapMax',
            '-p','CPUQuotaPerSecUSec','-p','KillMode','-p','Restart'],text=True,timeout=8)
        props=dict(x.split('=',1) for x in raw.splitlines() if '=' in x)
        c.require(props.get('MemoryMax')=='4294967296' and props.get('MemorySwapMax')=='0' and
            props.get('CPUQuotaPerSecUSec')=='2s' and props.get('KillMode')=='control-group' and props.get('Restart')=='no',
            'Actual controller process bounds differ')
        c.p.create(c.PANEL/'parent_effective_bounds_v1.json',{'original_owner':owner,'actual_properties':props,
            'process_RAM_GiB':4,'process_CPU':2,'Docker_slots':1,'Docker_RAM_GiB':8,'Docker_CPU':2,
            'aggregate_RAM_GiB':12,'aggregate_CPU':4})
    owned=parent.launch_owned(manifest,c.PANEL,bounds,allowed=[manifest['command'][3:]])
    print(json.dumps({'launched':c.PANEL.name,'original_owner':owned,'episodes':6,'automatic_expansion':False}),flush=True)


if __name__=='__main__':main()
