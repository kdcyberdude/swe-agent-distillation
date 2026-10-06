"""Seal additive one-layer-cache22 CPU packets; no execution admission is created."""
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT/'grpo_workstation_lab'
REPORTS = LAB/'reports'
sys.path.insert(0, str(LAB/'adapters'))
import qat_recomputed_serial_update_v22 as update
import qat_actor_native_marlin_linear_v4 as native


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def link(path): return {'path': str(path), 'sha256': sha(path)}
def publish(name, data):
    path = REPORTS/name
    with path.open('x') as stream: json.dump(data, stream, sort_keys=True, indent=2); stream.write('\n')
    return path
def read(name): return json.loads((REPORTS/name).read_text())


def namespace(value):
    for old, new in (('qat_recomputed_serial_update_v19', 'qat_recomputed_serial_update_v22'),
        ('k6_restore_only_v19', 'k6_restore_only_v22'), ('qat_bf16_recomputed_policy_v19', 'qat_bf16_recomputed_policy_v22'),
        ('qat_bf16_context32k_backward_v15', 'qat_bf16_context32k_backward_v18'),
        ('BF16CONTEXT32KBACKWARD15', 'BF16CONTEXT32KBACKWARD18'),
        ('bf16context32kbackward15', 'bf16context32kbackward18'),
        ('K6MATCHEDCASTUPDATE19', 'K6MATCHEDCASTUPDATE22'), ('K6RESTOREONLY19', 'K6RESTOREONLY22'),
        ('k6_matched_cast19', 'k6_matched_cast22'), ('admissions_v19', 'admissions_v22')):
        value = value.replace(old, new)
    return value


def rebound(value):
    if isinstance(value, str): return namespace(value)
    if isinstance(value, list): return [rebound(item) for item in value]
    if isinstance(value, dict):
        # Source closure is merged separately. It retains prior immutable files.
        return {namespace(k): rebound(v) for k,v in value.items() if k not in ('source_sha256', 'exact_source_sha256')}
    return value


def refresh_links(value):
    if isinstance(value, dict):
        if set(value)=={'path', 'sha256'} and value['path'] is not None:
            path = Path(value['path'])
            if not path.is_absolute(): path = ROOT/path
            if path.exists(): value['sha256'] = sha(path)
        else:
            for item in value.values(): refresh_links(item)
    elif isinstance(value, list):
        for item in value: refresh_links(item)


def main():
    runtime_path = REPORTS/'k6_matched_cast22_actual_runtime_contract_CPU_v1.json'
    runtime = json.loads(runtime_path.read_text())
    assert all(runtime.get(k)==v for k,v in update.CONTRACT.items())
    assert runtime['maximum_segment_tokens']==32768 and runtime['backward_only'] is False
    pins = {}
    for name in ('qat_recomputed_serial_update_v19_CPU_candidate.json', 'qat_bf16_context32k_backward_v15_CPU_candidate.json'):
        old = read(name)
        for relative, expected in old['source_sha256'].items():
            assert relative not in pins or pins[relative]==expected
            assert sha(ROOT/relative)==expected, relative
            pins[relative] = expected
        pins[str((REPORTS/name).relative_to(ROOT))] = sha(REPORTS/name)
    new_paths = [Path(__file__), runtime_path,
        LAB/'adapters/qat_actor_native_marlin_linear_v4.py', LAB/'adapters/qat_bf16_recomputed_policy_v22.py',
        LAB/'adapters/qat_recomputed_serial_update_v22.py', LAB/'adapters/k6_restore_only_v22.py',
        LAB/'adapters/qat_bf16_context32k_backward_v18.py', LAB/'tests/test_qat_actor_native_marlin_linear_v4.py',
        LAB/'tests/test_k6_matched_cast22_bindings.py', LAB/'tests/test_qat_bf16_context32k_backward_v18.py']
    for prefix in ('qat_actor_native_marlin_linear_v4', 'k6_matched_cast22_bindings', 'qat_bf16_context32k_backward_v18'):
        for suffix in ('stdout', 'stderr'): new_paths.append(REPORTS/(prefix+'_CPU.'+suffix))
    for path in new_paths: pins[str(path.resolve().relative_to(ROOT))] = sha(path)
    helper = publish('qat_actor_native_marlin_linear_v4_CPU_candidate.json', {
        'kind':'qat_actor_native_marlin_linear_v4_CPU_candidate', 'status':'CPU3_pass_actual_component6_pending_root',
        'helper':link(LAB/'adapters/qat_actor_native_marlin_linear_v4.py'), 'factory':link(LAB/'adapters/qat_bf16_recomputed_policy_v22.py'),
        'CPU_checks':{'passed':3, 'seconds':.125, 'CUDA_initialized':False,
            'stdout':link(REPORTS/'qat_actor_native_marlin_linear_v4_CPU.stdout'),
            'stderr':link(REPORTS/'qat_actor_native_marlin_linear_v4_CPU.stderr')},
        'source_sha256':dict(pins), 'native19_forward_and_input_VJP_AST_exact':True,
        'CPU_cache_scope':'one_current_layer', 'CPU_limit_bytes':native.CPU_LIMIT_BYTES,
        'GPU_limit_bytes':native.GPU_LAYER_LIMIT_BYTES, 'full6_CPU_persistent_limit_gib':6*native.CPU_LIMIT_BYTES/1024**3,
        'CPU_cache_transition_test':'0→1→0; preceding-layer storage weakref dies on eviction',
        'parameter_scope':{'keys':1053,'BF16_trainables':220,'native_bases':410,'QKV_groups':60,'gate_up_groups':60},
        'prior_native_math_review_reused':link(REPORTS/'qat_actor_native_marlin_linear_v1_independent_CPU_source_review_v1.json'),
        'optimizer_admission':False, 'actual_fullmodel_BW_verified':False})
    pins[str(helper.relative_to(ROOT))] = sha(helper)
    packets = []
    for old_name, new_name, count, seconds in (
        ('qat_recomputed_serial_update_v19_CPU_candidate.json','qat_recomputed_serial_update_v22_CPU_candidate.json',5,.589),
        ('k6_restore_only_v19_CPU_candidate.json','k6_restore_only_v22_CPU_candidate.json',5,.589),
        ('qat_bf16_context32k_backward_v15_CPU_candidate.json','qat_bf16_context32k_backward_v18_CPU_candidate.json',4,.222)):
        value = rebound(read(old_name))
        value.update(source_sha256=dict(pins), source_count=len(pins), runtime_contract=runtime,
            CPU_guards_passed=count, CPU_elapsed_seconds=seconds, CUDA_initialized=False,
            optimizer_admission=False, status='conditional_CPU_pass_cache22_native19_numerical_failure_preserved_no_optimizer',
            source_delta='Native19 arithmetic/forward/inputVJP unchanged; packed CPU cache evicts preceding layer before next-layer staging. CPU/GPU current-layer bound306561024B. No logical Mgeometry overlay.',
            norm_author_CPU_candidate=link(helper), norm_CPU_candidate=link(helper),
            native_CPU_cache_scope='one_current_layer', native_CPU_limit_bytes=306561024)
        if 'contract' in value: value['contract'] = update.CONTRACT
        if 'conditional_release' in value:
            value['conditional_release']='Unchanged fixed .02/.1 all-action numerical admission; native19 failures remain. Actualall6factory22 full32768BW required; one update/export/all6restore follows only after allrequired root gates.'
        if count==4:
            value.update(CPU_stdout=link(REPORTS/'qat_bf16_context32k_backward_v18_CPU.stdout'),
                CPU_stderr=link(REPORTS/'qat_bf16_context32k_backward_v18_CPU.stderr'), proposed_not_reserved_port=29756)
            value['resource_request_template']['ports']=[29756]
            value['resource_request_template'].update(per_gpu_peak_vram_gib_estimate=27,
                per_gpu_peak_vram_gib_estimate_by_index=[27,27,23,23,23,27], per_gpu_reserve_gib=.4)
        else:
            value.update(CPU_stdout=link(REPORTS/'k6_matched_cast22_bindings_CPU.stdout'),
                CPU_stderr=link(REPORTS/'k6_matched_cast22_bindings_CPU.stderr'))
        refresh_links(value)
        p=publish(new_name,value); pins[str(p.relative_to(ROOT))]=sha(p);packets.append(p)
    root = rebound(read('qat_bf16_context32k_backward_v15_root_template_v1.json'))
    manifest = root['manifest_template']; resource = packets[2] and json.loads(packets[2].read_text())['resource_request_template']
    manifest.update(source_sha256=dict(pins), resource_request=resource, training_runtime_contract=runtime,
        update_runtime_contract_path=str(runtime_path), admission='Root-authorized synthetic full32768 backward diagnostic only; numerical failure preserved, zero optimizer. Cache lifecycle source/CPU plus component6 evidence; root owner/review/resource gates mandatory.',
        repairs='Native19 unchangedFW/VJP; evict one-layer CPU cache. No geometry/norm/operator math change.',
        scope='Actual32768 combined context fullpolicy diagnostic; P16384/A16384/world6. No optimizer, no numerical gate override.',
        serving_parity_qualified=False, GRPO_update_qualified=False)
    command=manifest['command'];command[command.index('--master-port')+1]='29756'
    manifest['original_owner_scope']='Exact originalowner/all6/noSwap32CPU200GiB3600+90 caps beforeCUDA; numerical admission is not implied.'
    root.update(CPU_candidate=link(packets[2]), created_units_leases_or_registry=False,
        status='CPU4_and_cacheCPU3_pass_root_synthetic32768_admission_pending')
    refresh_links(root)
    bw_template=publish('qat_bf16_context32k_backward_v18_root_template_v1.json',root)
    pins[str(bw_template.relative_to(ROOT))]=sha(bw_template)
    update_root = rebound(read('k6_matched_cast19_root_binding_template_v1.json'))
    update_root.update(actual_runtime_contract=runtime, exact_source_sha256=dict(pins),
        update_source_record=link(packets[0]), restore_CPU_packet=link(packets[1]),
        proposed_ports_not_reserved={'update':29757,'restore':29758}, optimizer_admission=False,
        status='conditional_cache22_CPU_pass_native19_numerical_failure_preserved')
    for key, port in (('update_command_argv',29757),('restore_command_argv',29758)):
        command=update_root[key];command[command.index('--master-port')+1]=str(port)
    for admission in update_root['admission_registry_template']['admissions'].values():
        admission['runtime_contract']=runtime;admission['source_sha256']=dict(pins)
    update_root['execution_review_template']['runtime_contract']=runtime
    update_root['execution_review_template']['source_sha256']=dict(pins)
    refresh_links(update_root)
    update_template=publish('k6_matched_cast22_root_binding_template_v1.json',update_root)
    pins[str(update_template.relative_to(ROOT))]=sha(update_template)
    for relative, expected in pins.items(): assert sha(ROOT/relative)==expected,relative
    handoff=publish('k6_matched_cast22_conditional_CPU_handoff_v1.json', {
        'kind':'k6_matched_cast22_conditional_CPU_handoff_v1','status':'cacheCPU3_update_restoreCPU5_BWCPU4_pass_no_optimizer_admission',
        'source_packets':{p.name:link(p) for p in [runtime_path,helper,*packets,bw_template,update_template]},
        'source_sha256':pins,'source_count':len(pins),'optimizer_admission':False,'root_authorized':False,
        'native19_numerical_failure_preserved':link(REPORTS/'actual_matched_cast_native_marlin_two_case_world3_5090_v1_verified_readout_v1.json'),
        'cache_delta_only':True,'actual32768_backward_pending':True,
        'postupdate22_preparation_pending':True})
    print(json.dumps({'handoff':link(handoff),'BW18_template':link(bw_template),'BW18_candidate':link(packets[2]),'helper':link(helper)},sort_keys=True))


if __name__=='__main__': main()
