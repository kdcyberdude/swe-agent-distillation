"""Closed three-arm connection metadata only; default dry, no traces or tensors."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import runpy
from types import SimpleNamespace

G = Path(__file__).resolve().parents[1]
ROOT = G.parent
FINAL = G / 'reports/ROOT_actual_V8_connections_three_cold_controls_closed_v1.json'
CONTROL = {'path': str(G / 'reports/ROOT_V8_connections_after_outer_MLP_controller_recipe_v1.json'),
    'sha256': '4457e9a98e8cc407d58f4969371625abd023b8d8456463efb6a59607f6db1178'}
OVERLAP = G / 'reports/ROOT_V8_8_vs_32_overlap_CPU_readout_v1.py'
OVERLAP_SHA = '76ed5a75d70e329c107c69b0ec1675dd850499407b0427d62826a6028179324a'
RANK_VALIDATOR = G / 'orchestration/launch_ROOT_V8_thirtytwo_stream_six_async_v1.py'
RANK_VALIDATOR_SHA = '900789c4b9089bc3eebfb374f99ba558203eff84bfd85f4c6360ba3156d0b3af'
ARMS = ('eight_before', 'thirtytwo', 'eight_after')
CONNECTIONS = (8, 32, 8)
IDS = ('V8CONNECTIONSSIXASYNC8BEFOREV1', 'V8CONNECTIONSSIXASYNC32V1', 'V8CONNECTIONSSIXASYNC8AFTERV1')
PORTS = (29855, 29856, 29857)
UUIDS = ('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011')
ALLOCATOR = 'backend:cudaMallocAsync'


def require(condition, message='Exact closed metadata required'):
    if not condition: raise ValueError(message)


def source(ref):
    path = Path(ref['path'])
    require(path.suffix == '.py' and path.stat().st_size <= 2**20, 'Small Python source only')
    require(hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256'], 'Source hash changed')


source({'path': str(OVERLAP), 'sha256': OVERLAP_SHA})
_reused = runpy.run_path(str(OVERLAP))
checked, census, PREDICATE = (_reused[key] for key in ('checked', 'census', 'PREDICATE'))
# Reuse the exact pure parent validator, without importing its live operations.
source({'path': str(RANK_VALIDATOR), 'sha256': RANK_VALIDATOR_SHA})
_tree = ast.parse(RANK_VALIDATOR.read_text())
_scope = {'c': SimpleNamespace(require=require), 'leaf': SimpleNamespace(CASES=('global', 'local'), ORDER=ARMS)}
_function = next(node for node in _tree.body if isinstance(node, ast.FunctionDef) and node.name == 'validate_component_rank')
exec(compile(ast.Module(body=[_function], type_ignores=[]), str(RANK_VALIDATOR), 'exec'), _scope)
validate_component_rank = _scope['validate_component_rank']


def normalized(pins):
    return {str((Path(name) if Path(name).is_absolute() else ROOT / name).relative_to(ROOT)): digest
        for name, digest in pins.items()}


def controls():
    control = checked(CONTROL)
    require(control['kind'] == 'ROOT_connections_after_outer_MLP_exact_once_v1'
        and tuple(control['arms']) == ARMS and tuple(control['expected_compute_connections']) == CONNECTIONS
        and control['expected_copy_connections'] == 8)
    for key in ('controller_source', 'parent_source'): source(control[key])
    preparation, review, focused = (checked(control[key]) for key in ('parent_preparation', 'worker_review', 'parent_focused_checks'))
    packet = checked(preparation['worker_preparation'])
    require(preparation['CPU_checks_status'] == packet['CPU_checks_status'] == 'pass'
        and preparation['CUDA_initialized'] is packet['CUDA_initialized'] is False
        and preparation['GPU_runtime_actions'] == packet['GPU_runtime_actions'] == 0
        and review['kind'] == 'V8_connections_fixed_six_async_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet'] == preparation['worker_preparation']
        and review['source_sha256'] == packet['source_sha256']
        and focused['status'] == 'pass' and focused['preparation'] == control['parent_preparation'])
    return control, preparation


def load_arm(item, index, control, preparation, preceding):
    arm, connections, ident, port = ARMS[index], CONNECTIONS[index], IDS[index], PORTS[index]
    environment = {'CUDA_DEVICE_MAX_CONNECTIONS': str(connections), 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}
    output = G / 'experiments' / ident
    require(item['arm'] == arm and item['expected_connections'] == connections
        and item['closed']['path'] == str(output / 'root_actual_component_closed_v1.json'))
    closed, execution = checked(item['closed']), checked(item['execution'])
    require(closed['status'] == 'pass' and closed['GPU6_touched'] is False and closed['lease']['ended'] is True
        and len(closed['ranks']) == 6 and execution['returncode'] == 0
        and execution['start']['monotonic_ns'] < execution['end']['monotonic_ns'])
    command = execution['argv']
    require(control['parent_source']['path'] in command
        and command[command.index('--arm')+1] == arm
        and command[command.index('--expected-connections')+1] == str(connections)
        and command[command.index('--preceding-qualification-sha')+1] == preceding['sha256'])
    owner, manifest, terminal, result = (checked(closed[key]) for key in ('owner', 'manifest', 'terminal', 'results'))
    require(manifest['kind'] == 'ROOT_V8_connections_fixed_six_async_manifest_v1'
        and manifest['id'] == ident and manifest['unit'] == owner['unit'] == 'grpo-lab-'+ident.lower()+'.service'
        and manifest['connection_arm'] == result['connection_arm'] == arm
        and manifest['CUDA_connection_environment_before_Torch_required'] == result['CUDA_connection_environment_before_Torch'] == environment
        and manifest['preceding_closed_full_cycle_qualification'] == {**preceding, 'pending_CPU_only': False}
        and manifest['CPU_preparation'] == control['parent_preparation']
        and manifest['worker_preparation'] == preparation['worker_preparation']
        and manifest['worker_independent_review'] == control['worker_review'])
    sources = normalized(manifest['source_sha256'])
    require(all(sources.get(name) == digest for name,digest in normalized(preparation['source_sha256']).items())
        and sources[str(Path(control['parent_source']['path']).relative_to(ROOT))] == control['parent_source']['sha256'],
        'Immutable manifest must retain the exact already-verified source map')
    require(all(name+'='+value in manifest['command'] for name,value in environment.items())
        and all(name+'='+ALLOCATOR in manifest['command'] for name in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF')))
    resources = manifest['resource_request']
    require(resources['physical_gpu_indices'] == list(range(6)) and resources['gpu_uuids'] == list(UUIDS)
        and resources['ports'] == [port] and resources['host_ram_peak_gib_estimate'] == 48
        and resources['host_ram_reserve_gib'] == 16 and resources['per_gpu_peak_vram_gib_estimate_by_index'] == [13]*6
        and resources['per_gpu_reserve_gib'] == 2 and resources['timeout_seconds'] == 900
        and resources['cpu_threads'] == 24 and resources['disk_output_quota_gib'] == 24)
    require(terminal['owner'] == owner and terminal['terminal']['state'] == 'inactive'
        and terminal['outcome'] == {'Result':'success','ExecMainStatus':'0'} and terminal['selected_GPU_contexts_gone'] is True
        and closed['lease']['id'] == ident and closed['lease']['unit'] == owner['unit']
        and closed['lease']['main_pid_at_launch'] == str(owner['main_pid'])
        and closed['lease']['terminal_proof'] == closed['terminal']['path']
        and closed['lease']['terminal_proof_sha256'] == closed['terminal']['sha256'])
    require(result['kind'] == 'V8_connections_fixed_six_async_component_result_v1' and result['strict_component_pass'] is True
        and result['optimizer_steps'] == 0 and result['full_model_loaded'] is False
        and result['manifest_sha256'] == closed['manifest']['sha256']
        and (result['main_pid'],result['main_start_ticks'],result['invocation_id']) ==
            (owner['main_pid'],owner['main_start_ticks'],owner['invocation_id'])
        and result['artifact_bytes'] <= 24*2**30
        and result['rank_result_paths'] == [str(output/f'rank-{rank}.json') for rank in range(6)]
        and result['actual_owned_memory']['peak_bytes'] <= 48*2**30
        and result['actual_owned_memory']['max_bytes'] == 64*2**30)
    rows=[]
    for rank, ref in enumerate(closed['ranks']):
        require(ref['path'] == str(output / f'rank-{rank}.json'))
        row=checked(ref); validate_component_rank(row)
        require(row['kind'] == 'V8_connections_fixed_six_async_rank_result_v1'
            and row['rank'] == row['physical_index'] == rank and row['GPU_uuid'] == UUIDS[rank]
            and row['GPU_name'] == 'NVIDIA GeForce RTX '+('5090' if rank in (0,1,5) else '4090')
            and row['source_sha256'] == manifest['source_sha256'] and row['strict_component_pass'] is True
            and row['manifest_sha256'] == closed['manifest']['sha256'] and row['invocation_id'] == owner['invocation_id']
            and row['main_pid'] == owner['main_pid'] and row['main_start_ticks'] == owner['main_start_ticks']
            and row['connection_arm'] == arm and row['CUDA_connection_environment_before_Torch'] == environment
            and row['allocator_backend'] == 'cudaMallocAsync'
            and row['allocator_import_environment'] == {name:ALLOCATOR for name in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF')})
        rows.append(row)
    require(len({(row['worker_pid'],row['worker_start_ticks']) for row in rows}) == 6)
    return {'closed':closed,'owner':owner,'execution':execution,'result':result,'rows':rows}


def timed(case):
    result={}
    for phase in ARMS:
        run=case['runs'][phase]; timing=run['timing']
        require(timing['deterministic_algorithms'] is True and timing['deterministic_warn_only'] is False)
        require(all(math.isfinite(timing[key]) and timing[key]>0 for key in ('forward_wall_seconds','backward_wall_seconds')))
        require(run['actual_owned_memory']['peak_bytes'] <= 48*2**30 and run['actual_owned_memory']['max_bytes'] == 64*2**30)
        require(set(run['tensor_sha256']) == {'forward','dQ','dK','dV'}
            and all(len(value)==64 and all(char in '0123456789abcdef' for char in value) for value in run['tensor_sha256'].values())
            and len(run['raw_tensors']['sha256'])==64 and run['raw_tensors']['bytes']>0,
            'Saved raw artifact/hash metadata required; payload remains unopened')
        result[phase]={**timing,'FW_plus_BW_wall_seconds':timing['forward_wall_seconds']+timing['backward_wall_seconds'],
            'phase_clock':{'start':run['start'],'end':run['end']}}
    mean=(result['eight_before']['backward_wall_seconds']+result['eight_after']['backward_wall_seconds'])/2
    return {'runs':result,'inner_BW_C32_over_mean_B8':result['thirtytwo']['backward_wall_seconds']/mean}


def run(sequence_sha):
    require(isinstance(sequence_sha,str) and len(sequence_sha)==64,'ROOT final immutable sequence SHA required')
    sequence=checked({'path':str(FINAL),'sha256':sequence_sha})
    require(sequence['kind']=='ROOT_actual_V8_connections_three_cold_controls_closed_v1' and sequence['status']=='pass'
        and sequence['control']==CONTROL and len(sequence['arms'])==3 and sequence['complete']['monotonic_ns']>0)
    control,preparation=controls(); preceding=sequence['preceding_qualification']; prior=checked(preceding)
    require(prior['kind']=='ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1' and prior['status']=='pass'
        and prior['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True)
    arms=[load_arm(item,i,control,preparation,preceding) for i,item in enumerate(sequence['arms'])]
    require(len({(arm['owner']['main_pid'],arm['owner']['main_start_ticks'],arm['owner']['invocation_id']) for arm in arms})==3,
        'Three separate cold process epochs required')
    require(all(arms[i]['execution']['end']['monotonic_ns'] <= arms[i+1]['execution']['start']['monotonic_ns'] for i in (0,1))
        and arms[-1]['execution']['end']['monotonic_ns'] <= sequence['complete']['monotonic_ns'])
    rows=[]; summaries=[]; validated=[]
    # All complete owner/source/raw/cap checks precede operator-summary reads.
    for rank in range(6):
        for case in ('global','local'):
            cases=[arm['rows'][rank]['cases'][case] for arm in arms]
            require(all(x['input_sha256']==cases[0]['input_sha256'] and x['case']==cases[0]['case'] for x in cases))
            require(set(cases[0]['input_sha256'])=={'Q','K','V','upstream'}
                and all(len(value)==64 for value in cases[0]['input_sha256'].values()))
            require(cases[0]['case']=={'dimension':512 if case=='global' else 256,'kv_heads':4 if case=='global' else 16,
                'length':8767,'query_heads':32,'window':None if case=='global' else 1024})
            times=[timed(x) for x in cases]
            require(all(x['runs'][p]['tensor_sha256']==cases[0]['runs']['eight_before']['tensor_sha256']
                and set(x['runs'][p]['tensor_sha256'])=={'forward','dQ','dK','dV'} for x in cases for p in ARMS))
            for index,x in enumerate(cases):
                profile=x['profiles']['32']; spec=profile['operator_summary']
                require(profile['timing_excluded_from_BCB'] is profile['strict_bytes_pass'] is True
                    and set(profile['checks_against_eight_after']) == {'forward','dQ','dK','dV'}
                    and all(check['raw_bytes_exact'] is check['exact_equal'] is True for check in profile['checks_against_eight_after'].values())
                    and spec['path']==str(G/'experiments'/IDS[index]/f'rank-{rank}'/case/'operators-32.json')
                    and spec['bytes']<=8*2**20 and max(profile['GPU_peak'].values())<=12*2**30)
            validated.append((rank,case,cases,times))
    for rank,case,cases,times in validated:
        overlap=[]
        for x in cases:
            spec=x['profiles']['32']['operator_summary']
            overlap.append(census(checked(spec,8*2**20)));summaries.append(spec)
        base=sum(x['runs']['thirtytwo']['backward_wall_seconds'] for x in (times[0],times[2]))/2
        candidate=times[1]['runs']['thirtytwo']['backward_wall_seconds']
        rows.append({'physical_index':rank,'GPU_name':arms[0]['rows'][rank]['GPU_name'],'case':case,
            'cold_connection_arm_timed_inner_B8_C32_B8':dict(zip(ARMS,times)),
            'cold_connection_arm_untimed_C32_kernel_census':dict(zip(ARMS,overlap)),
            'cold32_C32_BW_over_mean_cold8_C32_BW':candidate/base,
            'cold32_C32_BW_reduction_vs_mean_cold8_percent':100*(1-candidate/base),
            'same_selected_symbols':all(x['symbols']==overlap[0]['symbols'] for x in overlap),
            'C32_max_kernel_activity_overlap_by_requested_connections':dict(zip(ARMS,[x['max_reported_kernel_activity_overlap'] for x in overlap]))})
    return {'kind':'ROOT_V8_connections_three_controls_CPU_readout_v1','status':'pass_metadata_analysis_only',
        'inputs':{'final_sequence':{'path':str(FINAL),'sha256':sequence_sha},'control':CONTROL,'operator_summaries':summaries},
        'rows':rows,'cold_control_complete_parent_clocks':[{ 'arm':ARMS[i],'requested_environment':
            {'CUDA_DEVICE_MAX_CONNECTIONS':str(CONNECTIONS[i]),'CUDA_DEVICE_MAX_COPY_CONNECTIONS':'8'},
            'start':arm['execution']['start'],'end':arm['execution']['end'],
            'elapsed_seconds':(arm['execution']['end']['monotonic_ns']-arm['execution']['start']['monotonic_ns'])/1e9,
            'clock_scope':'Entire fresh component parent command including setup, FW/BW/profile, teardown and exact lease closure',
            'actual_owned_memory':arm['result']['actual_owned_memory'],'artifact_bytes':arm['result']['artifact_bytes']}
            for i,arm in enumerate(arms)],
        'exact_symbol_predicate':list(PREDICATE),'runtime_actions':0,'trace_or_tensor_payload_reads':0,
        'full_model_promotion':False,'limits':['One cold8/cold32/cold8 sequence; separate inner8/32/8 timings retained, no repeat confidence interval.',
            'Requested pre-Torch connection environment is attested; actual internal hardware queue mapping is unobserved.',
            'Selected CUDA activity overlap/requested grids are not resident CTAs, SM occupancy, MFU or useful FLOPs.',
            'Untimed profiles do not replace timed FW/BW/API intervals; initial H2D and inspection excluded.',
            'No full-model speed, production, optimized32k capacity or whole-cycle physical-floor claim.']}


def markdown(result):
    lines=['# Three cold connection controls','', 'Metadata-only comparison of requested compute connections8/32/8, fixed COPY8 and unchanged cudaMallocAsync.', '',
        '| GPU | case | cold32 C32 BW / mean cold8 C32 BW | C32 activity max overlap before/32/after |','|---|---|---:|---|']
    for row in result['rows']:
        overlap=row['C32_max_kernel_activity_overlap_by_requested_connections']
        lines.append(f"| {row['physical_index']} {row['GPU_name']} | {row['case']} | {row['cold32_C32_BW_over_mean_cold8_C32_BW']:.4f} | {'/'.join(str(overlap[p]) for p in ARMS)} |")
    return '\n'.join(lines+['','']+result['limits'])+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');parser.add_argument('--sequence-sha')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps({'CPU_dry_only':True,'ROOT_final_sequence_SHA_required':True,'runtime_actions':0}));return
    result=run(args.sequence_sha); output=Path(__file__).with_suffix('.json'); md=output.with_suffix('.md')
    with output.open('x') as handle:json.dump(result,handle,indent=2,sort_keys=True);handle.write('\n')
    with md.open('x') as handle:handle.write(markdown(result))
    print(json.dumps({'path':str(output),'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'markdown':str(md)}))


if __name__=='__main__':main()
