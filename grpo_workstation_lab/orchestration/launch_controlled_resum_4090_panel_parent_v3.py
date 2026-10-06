"""Root-only final rows12:18; dry mode has no live-service or runtime actions."""
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import launch_controlled_resum_4090_panel_parent_v1 as original
import launch_controlled_resum_4090_panel_parent_v2 as previous
import controlled_resum_4090_common_v2 as prior_common
import controlled_resum_4090_common_v3 as c
import controlled_resum_4090_panel_entry_v3 as entry
import controlled_resum_4090_capture_runner_v3 as runner
import read_controlled_resum_4090_panels_CPU_v2 as readout
parent=previous.parent;parallel=previous.parallel
PACKET=LAB/'reports/controlled_resum_4090_panel_CPU_candidate_v3.json'
ORDER=[(8,'summary32k'),(8,'append262k'),(8,'recent32k'),
    (19,'append262k'),(19,'recent32k'),(19,'summary32k')]
pilot=SimpleNamespace(PANEL=prior_common.PANEL,ORDER=ORDER,
    readout=lambda **kwargs:readout.readout(2,**kwargs))
_build_scope={**original.__dict__,'c':c,'entry':entry,'runner':runner,'__file__':__file__}
c.require(original.build.__code__.co_consts.count((3,3,3,4,4,4))==1,'Frozen queue gate differs')
_build=FunctionType(original.build.__code__.replace(co_consts=tuple(
    (30,30,30,2,2,2) if value==(3,3,3,4,4,4) else value
    for value in original.build.__code__.co_consts)),_build_scope)
NEW=('adapters/controlled_resum_4090_common_v3.py','adapters/controlled_resum_4090_capture_runner_v3.py',
    'adapters/controlled_resum_4090_panel_entry_v3.py','orchestration/launch_controlled_resum_4090_panel_parent_v3.py',
    'tests/test_controlled_resum_4090_panel_v3.py')


def build():
    manifest=_build()
    for relative in (*NEW,*previous.NEW,'adapters/controlled_resum_4090_common_v1.py',
        'adapters/controlled_resum_4090_panel_entry_v1.py','adapters/controlled_resum_4090_capture_runner_v1.py',
        'orchestration/launch_controlled_resum_4090_panel_parent_v1.py',
        'orchestration/read_controlled_resum_4090_panel_CPU_v1.py',
        'orchestration/read_controlled_resum_4090_panels_CPU_v2.py'):
        manifest['source_sha256']['grpo_workstation_lab/'+relative]=c.digest(LAB/relative)
    manifest['fixed_original_worker_queue_slice']=[12,18]
    manifest['remaining_actor_runtime_required_seconds']=11580
    manifest['admission_requirements']=['PANEL2_all_six_terminal_actual_cost_readout',
        'PANEL2_exact_owned_lease_ended','same_original_warm_actor_64GiB',
        'fresh_bounded_actor_runtime_remaining_11580_seconds_or_verified_runtime_only_extension']
    return manifest


def check_pilot(report):
    c.require(report['kind']=='controlled_resum_4090_panel_CPU_readout_v2' and
        report['panel_number']==2 and report['status']=='final_six_cell_readout' and
        report['planned_cells']==6 and report['terminal_cells']==6 and report['pending_cells']==0 and
        report['cost_denominator_is_all_six_planned_cells_when_terminal'] is True,
        'PANEL2 six terminal actual measured-cost readout required')
    records=report['records']
    c.require([(x['order'],x['original_plan_order'],x['task_number'],x['arm']) for x in records]==
        [(i,i+6,task,arm) for i,(task,arm) in enumerate(ORDER)] and
        all(x['status'] in ('complete','timeout','error') for x in records),'PANEL2 fixed order or terminal ledger differs')
    expected=sum(x['status'] in ('timeout','error') or (x['status']=='complete' and x['qualified_resolved'] is False)
        for x in records)
    c.require(expected==report['failure_cells_including_unresolved_complete'],'Failures must remain counted')
    c.require(all(x['actual_HTTP_cost']['cost_observation_complete'] is True for x in records),'All-six actual HTTP costs required')
    c.require(not any(x['status'] in ('timeout','error') for x in records),
        'Recorded execution or capture failure must be isolated before final panel')
    return expected


_scope={**previous.__dict__,'c':c,'entry':entry,'runner':runner,'PACKET':PACKET,
    'build':build,'check_pilot':check_pilot,'pilot':pilot,
    'previous':SimpleNamespace(c=prior_common),'__file__':__file__}
runtime_guard=FunctionType(previous.runtime_guard.__code__,_scope,previous.runtime_guard.__name__,previous.runtime_guard.__defaults__)
_scope['runtime_guard']=runtime_guard
ready_actor=FunctionType(original.ready_actor.__code__,_build_scope)
_scope['ready_actor']=ready_actor
admission=FunctionType(previous.admission.__code__,_scope,previous.admission.__name__,previous.admission.__defaults__)
_scope['admission']=admission
_main=FunctionType(previous.main.__code__,_scope)


def main():
    if '--execute' in sys.argv or '--help' in sys.argv or '-h' in sys.argv:
        return _main()
    parser=previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--packet-sha')
    parser.add_argument('--pilot-readout',type=Path);parser.add_argument('--actor-runtime-amendment',type=Path)
    parser.parse_args();manifest=build()
    print(previous.json.dumps({'status':'CPU_default_dry_no_actions','fixed_plan_slice':[12,18],
        'tasks':[30,2],'cells':6,'source_count':len(manifest['source_sha256']),
        'resource_request':manifest['resource_request'],'launch_admitted':False}))


if __name__=='__main__':main()
