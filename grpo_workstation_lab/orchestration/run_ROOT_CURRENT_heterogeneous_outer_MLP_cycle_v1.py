"""Held ROOT-selected heterogeneous cycle; dry until all immutable inputs exist."""
import argparse
import ast
import copy
import json
import os
from pathlib import Path
import socket

import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common

LAB=common.L
UPDATE='RESUMNATIVEK6UPDATECURRENTHETEROOUTERMLP1'
FRESH='RESUMNATIVEK6RESTOREV6CURRENTHETEROOUTERMLP1'
PACKET={'path':str(LAB/'reports/native_CURRENT_heterogeneous_outer_MLP_v1_CPU_candidate.json'),
    'sha256':'0fbdbf34a06187238d55366ff9d119c698c0d6ddfc73008ad14cdeba8c9de670'}
PEER={'path':str(LAB/'reports/native_CURRENT_heterogeneous_outer_MLP_v1_independent_source_review.json'),
    'sha256':'9ae0e35dc9c363e4282fb667ca7362cf645bead6ec08cd80541bb7a9c441fba6'}
PLAN={'path':str(LAB/'reports/ROOT_native_CURRENT_heterogeneous_outer_MLP_exact_argv_CPU_plan_v2.json'),
    'sha256':'b4bd615b0052ec776719958ebd1b24e3a1b439559934ed2e5dbc5f616d28ad51'}
READOUT_PREPARATION={'path':str(LAB/'reports/ROOT_V8_connections_three_controls_CPU_readout_v1_CPU_preparation.json'),
    'sha256':'46ab2464f08c7a18140ceb8252177799463297230674b7d47c2f981439032cb3'}
TAIL_SOURCE={'path':str(LAB/'orchestration/run_ROOT_CURRENT_outer_MLP_cycle_v1.py'),
    'sha256':'7e24ed96207704bc459ec7485bdbc5ac95db8bf44d68f370dfe89c7072f72a72'}


def require_ports_free():
    # Same bind predicate as the existing parent; its full live preflight repeats.
    sockets=[]
    try:
        for port in (29853,29854):
            handle=socket.socket();sockets.append(handle);handle.bind(('127.0.0.1',port))
    finally:
        for handle in sockets:handle.close()


def current_boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def prepare(control_path,control_sha):
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','ROOT controller must hide CUDA')
    ref={'path':str(control_path.resolve()),'sha256':control_sha};control=common.checked(ref)
    common.require(control['kind']=='ROOT_CURRENT_heterogeneous_outer_MLP_exact_once_controller_v1'
        and control['controller_source']==common.link(Path(__file__))
        and control['unchanged_wait_command_source']==common.link(Path(common.__file__))
        and control['reused_cycle_tail_source']==TAIL_SOURCE
        and control['ROOT_explicitly_selected_configuration']=='heterogeneous32_8_outer_MLP_cudaMallocAsync'
        and control['ROOT_execution_authorized_once'] is True,'Exact explicit ROOT selection required; no automatic selection')
    common.require(control['source_packet']==PACKET and control['independent_review']==PEER
        and control['corrected_argv_plan']==PLAN and control['connections_readout_preparation']==READOUT_PREPARATION,
        'Exact frozen new sources and corrected original-fresh command plan required')
    packet,peer,plan,readout_preparation=(common.checked(item) for item in (PACKET,PEER,PLAN,READOUT_PREPARATION))
    common.require(packet['CPU_checks_status']=='pass' and packet['GPU_runtime_actions']==0
        and peer['kind']=='native_CURRENT_heterogeneous_outer_MLP_v1_independent_source_review'
        and peer['status']=='pass_CPU_source_scope_only' and peer['independent_review'] is True
        and peer['reviewed_packet']==PACKET and peer['source_sha256']==packet['source_sha256']
        and plan['source_packet']==PACKET and plan['source_peer']==PEER and plan['ports']==[29853,29854],
        'Exact source peer and corrected plan required')
    for name,digest in packet['new_source_sha256'].items():
        common.require(common.sha(common.R/name)==digest,'New controlled source changed: '+name)
    prior=common.checked(control['actual_outer_qualification'])
    common.require(prior['kind']=='ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1'
        and prior['status']=='pass' and prior['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True,
        'Actual passing full predecessor required BEFORE resource checks')
    import native_CURRENT_heterogeneous_outer_MLP_gate_v1 as gate
    gate.predecessor_evidence(control['actual_outer_qualification'])
    sequence=common.checked(control['actual_connections_closed'])
    readout=common.checked(control['actual_connections_readout'])
    common.require(sequence['kind']=='ROOT_actual_V8_connections_three_cold_controls_closed_v1' and sequence['status']=='pass'
        and sequence['preceding_qualification']==control['actual_outer_qualification']
        and [(row['arm'],row['expected_connections']) for row in sequence['arms']]==list(zip(('eight_before','thirtytwo','eight_after'),(8,32,8))),
        'Exact naturally closed three cold controls required')
    for row in sequence['arms']:
        closed=common.checked(row['closed'])
        common.require(closed['status']=='pass' and closed['lease']['ended'] is True,'Every cold arm must already be naturally closed')
    common.require(readout['kind']=='ROOT_V8_connections_three_controls_CPU_readout_v1' and readout['status']=='pass_metadata_analysis_only'
        and readout['inputs']['final_sequence']==control['actual_connections_closed'] and len(readout['rows'])==12
        and readout_preparation['CPU_checks_status']=='pass' and readout_preparation['GPU_runtime_actions']==0,
        'Hash-bound actual completed three-arm readout required')
    for name,digest in readout_preparation['source_sha256'].items():
        common.require(common.sha(name)==digest,'Bounded readout source/metadata changed: '+name)
    recipe=common.checked(control['runtime_recipe']);charged_start=common.checked(control['charged_start_anchor'])
    common.require(charged_start['kind']=='ROOT_actual_CURRENT_heterogeneous_outer_MLP_pre_recipe_charged_clock_anchor_v1'
        and charged_start['time_ns']>=sequence['complete']['time_ns']
        and charged_start['time_ns']>=Path(control['actual_connections_readout']['path']).stat().st_mtime_ns
        and Path(control['runtime_recipe']['path']).stat().st_mtime_ns>=charged_start['time_ns'],
        'NEW charged clock must follow actual cold closures/readout and precede recipe publication')
    basis=common.checked(plan['recipe_materialization']['basis'])
    expected=copy.deepcopy(plan['recipe_materialization']['descriptor_template'])
    expected['actual_predecessor_full_cycle']=control['actual_outer_qualification']
    common.require(recipe=={**basis,'heterogeneous_execution':expected},'Only exact separately reviewed execution descriptor may be appended')
    update,fresh=(LAB/'experiments'/name for name in (UPDATE,FRESH))
    common.require(not update.exists() and not fresh.exists(),'Both exact-once namespaces must be unused')
    update_argv,fresh_argv=(plan[key] for key in ('update_argv','original_fresh_argv'))
    common.require(update_argv[update_argv.index('--id')+1]==UPDATE and fresh_argv[fresh_argv.index('--id')+1]==FRESH
        and update_argv[update_argv.index('--runtime-manifest')+1]==control['runtime_recipe']['path']
        and fresh_argv[fresh_argv.index('--V6-review')+1]==str(LAB/'reports/PP1_three_actor_K6_v1_independent_source_review.json')
        and fresh_argv[fresh_argv.index('--V6-review-sha')+1]=='7156f7c4889b629d4aacba15151bd4d0a6f68c40500a10871aace3b0ee3ddbb2'
        and not any('ROOT_FILL_' in value for value in (*update_argv,*fresh_argv)),
        'Exact executable corrected actor-review argv required')
    common.require(charged_start['boot_id']==current_boot_id(),'Actual prephase clock must belong to current boot')
    require_ports_free()
    return ref,control,packet,plan,charged_start,update,fresh,update_argv,fresh_argv


# Exact old cycle tail, with only namespace and already-resolved plan bindings.
common.require(common.sha(TAIL_SOURCE['path'])==TAIL_SOURCE['sha256'],'Pinned original exact-once cycle tail changed')
_tree=ast.parse(Path(TAIL_SOURCE['path']).read_text())
_execute=next(node for node in _tree.body if isinstance(node,ast.FunctionDef) and node.name=='execute')
_start=next(i for i,node in enumerate(_execute.body) if isinstance(node,ast.Assign)
    and ast.unparse(node.targets[0])=='launch_path')
_execute.body[:_start]=ast.parse('control_ref,control,packet,plan,charged_start,update,fresh,update_argv,fresh_argv=prepare(control_path,control_sha)').body
_changes={'closures':0,'predecessor':0,'charged_end_fields':0}
for _index,_statement in enumerate(_execute.body):
    if isinstance(_statement,ast.Assign) and ast.unparse(_statement.targets[0])=='complete_path':
        # command_once has returned after preserving stdout/stderr/execution.
        _execute.body[_index:_index]=ast.parse('charged_end=common.anchor()').body
        break
for _node in ast.walk(_execute):
    if isinstance(_node,ast.Constant) and isinstance(_node.value,str):
        _node.value=_node.value.replace('CURRENT_outer_MLP','CURRENT_heterogeneous_outer_MLP').replace('native_CURRENT_outer_MLP','native_CURRENT_heterogeneous_outer_MLP')
    if isinstance(_node,ast.Subscript) and isinstance(_node.value,ast.Name) and isinstance(_node.slice,ast.Constant):
        if _node.value.id=='packet' and _node.slice.value in ('update_natural_closure','original_fresh_natural_closure'):
            _node.value.id='plan';_node.slice.value += '_argv';_changes['closures']+=1
        elif _node.value.id=='control' and _node.slice.value=='saved_eight_cycle_qualification':
            _node.slice.value='actual_outer_qualification';_changes['predecessor']+=1
    if isinstance(_node,ast.Dict) and any(isinstance(key,ast.Constant) and key.value=='all_GPU_phases_complete' for key in _node.keys):
        for _index,_key in enumerate(_node.keys):
            if isinstance(_key,ast.Constant) and _key.value in ('end_UTC','phase_end_clock_anchor'):
                _node.values[_index]=ast.parse("charged_end['UTC']" if _key.value=='end_UTC' else 'charged_end',mode='eval').body
                _changes['charged_end_fields']+=1
common.require(_changes=={'closures':2,'predecessor':1,'charged_end_fields':2},
    'Only corrected plan/predecessor bindings and post-command serialization end clock may alter the cycle tail')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_execute],type_ignores=[])),__file__,'exec'),globals())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--control',type=Path);parser.add_argument('--control-sha');args=parser.parse_args()
    if args.execute:
        common.require(args.control is not None and args.control_sha,'ROOT final typed frozen control required')
        execute(args.control,args.control_sha)
    else:print(json.dumps({'status':'CPU_dry_held_ROOT_selection_required','GPU_actions':0,'service_actions':0,'Torch_imported':False}))


if __name__=='__main__':main()
