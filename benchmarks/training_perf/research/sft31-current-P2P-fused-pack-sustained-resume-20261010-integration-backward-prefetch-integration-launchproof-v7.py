"""Bounded physical __main__ ordering proof; admission uses declared CPU collaborators."""
import ast
import builtins
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
from io import StringIO
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS

H = Path(__file__).resolve().parent
P = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
READY = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
COMPONENT = 'sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-'
ROOT = H.parents[2]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def pin(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


class PreGPUStop(Exception):
    pass


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (115, 115))
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(H/(P+'NEVER_CREATED_V7_LAUNCH_PYC'))
    opened = {}
    def audit(event, args):
        if event == 'import':
            assert not args[0].startswith(('torch','transformers','triton','numpy','safetensors'))
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(args[0]).resolve(); mode = args[1]
        if not path.is_file():
            return
        if isinstance(mode, str) and any(flag in mode for flag in ('w','a','+')):
            assert path == H / (P + 'integration-launchproof-v7.json')
            return
        assert path.suffix in ('.py','.json','.md') or str(path) == '/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)] = opened.get(str(path),0) + path.stat().st_size
        assert sum(opened.values()) <= 32 * 2**20
    sys.addaudithook(audit)
    prepare = load(H/(P+'prepare-v7.py'), 'held_backward_V7_prepare')
    worker = prepare.worker
    plan7 = prepare.build('integration')
    prior = worker.read(H/(P+'prepare-integration-v6.json'))
    metadata_keys = {'schema','prepared_utc','job_label','source_check','source_preparation_verification',
        'source_sha256','root_binding','held_commands','future_queue_schema'}
    assert set(plan7) == set(prior) and all(plan7[key] == value for key,value in prior.items() if key not in metadata_keys)
    assert worker._v6_guard == worker._v6._v6_guard
    assert worker.EARNED_FIELD_CHANGES == worker._v6.EARNED_FIELD_CHANGES
    assert worker.counts(6) == worker._v6.counts(6)
    pristine = worker.read(worker.pristine.AP)
    cb = worker.load(H/(worker.CB+'worker-v1.py'), 'pinned_combined_admission_metadata_provider')
    cb_earned = worker.read(cb.AP)
    ready_plan = worker.read(H/(READY+'prepare-integration-v4.json'))
    initial_argv = list(sys.argv)
    def launch(version, held):
        path = H/(P+f'worker-v{version}.py')
        namespace = {'__name__':'__main__','__file__':str(path)}
        state = dict(admission_calls=0, admission_returns=0, backward_guard_calls=0,
            route_constructions=0, source_sha_collaborator_calls=0, prerequisite_calls=0)
        def configure(ns):
            ap = ns['APS']['integration']; prep_path = ns['PREPS']['integration']
            root_ref = dict(path=str(H/(P+f'NEVER_CREATED_launch_fixture_review_v{version}.json')),
                bytes=1, sha256='f'*64, source_review_passed=True, all_qualification_held=True,
                current_MLP_prerequisites=held['current_MLP_prerequisites'],
                combined_actual_prerequisites=held['combined_actual_prerequisites'],
                backward_prefetch_prerequisites=held['backward_prefetch_prerequisites'],
                reviewed_source_sha256=held['source_sha256'])
            registry = {**held['source_sha256'], str(prep_path):'a'*64, root_ref['path']:root_ref['sha256']}
            admitted = deepcopy(held)
            admitted.update(default_off=False,dispatch_allowed=True,root_source_admission=root_ref,source_sha256=registry)
            for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch'):
                admitted[key].update(root_admitted=True,source_review_passed=True)
            def read(p):
                p = Path(p).resolve()
                if p == prep_path: return deepcopy(held)
                if p == ap: return deepcopy(admitted)
                if p == H/(READY+'prepare-integration-v4.json'): return deepcopy(ready_plan)
                raise AssertionError('Undeclared admission metadata collaborator: '+str(p))
            def sha(p):
                name = str(Path(p).resolve()); state['source_sha_collaborator_calls'] += 1
                if name == str(H/(READY+'prepare-integration-v4.json')):
                    return '45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320'
                assert name in registry, name
                return registry[name]
            def pinned(ref, label):
                state['prerequisite_calls'] += 1
                if ref == root_ref: return root_ref
                if ref == held['current_MLP_prerequisites']['runtime']:
                    return dict(runtime_metadata_closure_passed=True, qualification={'source_only':False})
                if ref == held['current_MLP_prerequisites']['finite']:
                    return dict(passed=True,tensor_integrity_passed=True,gates={'source_only':True},
                        job_label=pristine['job_label'],actual_runtime_metadata_closure=held['current_MLP_prerequisites']['runtime'],
                        qualification={'source_only':False})
                raise AssertionError('Undeclared pristine prerequisite collaborator: '+label)
            def combined_pinned(ref, label):
                state['prerequisite_calls'] += 1
                if ref == held['combined_actual_prerequisites']['runtime']:
                    return dict(combined_source_and_runtime_closure_passed=True,runtime_metadata_closure_passed=True,
                        packing_fusion_fill_all6_passed=True,P2_runtime_order_all6_passed=True,qualification={'source_only':False})
                if ref == held['combined_actual_prerequisites']['finite']:
                    return dict(tensor_integrity_passed=True,actual_productive_updates=1,qualification={'source_only':False})
                raise AssertionError('Undeclared combined prerequisite collaborator: '+label)
            saved_load = ns['load']
            def private_load(p, name):
                if Path(p).resolve() == H/(ns['CB']+'worker-v1.py'):
                    return NS(AP=cb.AP, admission=lambda path:deepcopy(cb_earned),base=NS(pinned=combined_pinned))
                return saved_load(p,name)
            ns.update(read=read,sha=sha,load=private_load,
                pristine=NS(AP=worker.pristine.AP,admission=lambda path:deepcopy(pristine),
                    worker=NS(base=NS(pinned_record=pinned))))
            actual_admission = ns['admission']
            def checked_admission(p):
                state['admission_calls'] += 1
                result = actual_admission(p)
                state['admission_returns'] += 1
                assert result == admitted
                return result
            ns['admission'] = checked_admission
            if 'validate_backward_transition' in ns:
                actual_guard = ns['validate_backward_transition']
                def guard(*args, **kwargs):
                    state['backward_guard_calls'] += 1
                    return actual_guard(*args, **kwargs)
                ns['validate_backward_transition'] = guard
            def stop(plan, output):
                state['route_constructions'] += 1
                assert state['admission_returns'] == 1
                raise PreGPUStop('Full physical CLI admission returned; GPU/model construction excluded')
            ns['build_route'] = stop
        def controlled_exec(code, globals_=None, locals_=None):
            ns = namespace if globals_ is None else globals_
            if version == 6 and code.co_filename.endswith(':whole_V5_earned_binding_inverse'):
                # Split only at the original last inline CLI. Order is identical:
                # definitions, CLI, then the physical late guard after return.
                text = ns['_v6_source']; tree = ast.parse(text); entry = ast.get_source_segment(text,tree.body[-1])
                definitions = ns['_v5'].seams.change(text,((entry,'# Source-control fixture split before unchanged inline CLI.'),))
                builtins.exec(compile(definitions,code.co_filename+':control_definitions','exec'),ns)
                configure(ns)
                return builtins.exec(compile(entry,code.co_filename+':control_CLI','exec'),ns)
            if version == 7 and code.co_filename.endswith(':deferred_original_CLI'):
                configure(ns)
            return builtins.exec(code,ns) if locals_ is None else builtins.exec(code,ns,locals_)
        namespace['exec'] = controlled_exec
        sys.argv = [str(path),'--run','--plan',str(H/(P+f'admitted-integration-v{version}.json')),
            '--mode','candidate','--output',str(H/'NEVER_CREATED_launch_output')]
        try:
            builtins.exec(compile(path.read_text(),str(path),'exec'),namespace)
        except (NameError,PreGPUStop) as error:
            state.update(exception_type=type(error).__name__,exception=str(error))
        else:
            raise AssertionError('Expected retained failure or pre-GPU sentinel')
        finally:
            sys.argv = initial_argv
        return state
    old = launch(6,prior)
    assert old['exception_type'] == 'NameError' and 'validate_backward_transition' in old['exception']
    assert old['admission_calls'] == 1 and old['admission_returns'] == old['route_constructions'] == old['backward_guard_calls'] == 0
    repaired = launch(7,plan7)
    assert repaired['exception_type'] == 'PreGPUStop' and repaired['admission_calls'] == repaired['admission_returns'] == repaired['backward_guard_calls'] == repaired['route_constructions'] == 1
    output = StringIO(); path = H/(P+'worker-v7.py'); sys.argv = [str(path)]
    try:
        with redirect_stdout(output): builtins.exec(compile(path.read_text(),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
    finally:
        sys.argv = initial_argv
    assert json.loads(output.getvalue()) == dict(default_off=True,framework_GPU_calls=0)
    # Exercise only the changed composition seam's normal readiness and cleanup;
    # the frozen numerical/component controls are retained, not rerun.
    ready = load(H/(READY+'proof-v4.py'),'V7_reused_Ready_fixture')
    old_proof = load(H/(P+'proof-v5.py'),'V7_reused_reverse_fixture')
    component = load(H/(COMPONENT+'proof-v1.py'),'V7_reused_reverse_protocol')
    fake = load(H/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','V7_metadata_stream_fixture')
    geometry = worker.read(H/'sft31-packed-layer-owner-full-v1-plan.json')
    original = load(H/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','V7_original_owner')
    nested = old_proof.nested_source(worker,ready,component)
    contexts = {kind:nested(worker,plan7,kind,fake,geometry,original) for kind in ('success','after_ready_failure')}
    assert not any(name.startswith(('torch','transformers','triton','numpy','safetensors')) for name in sys.modules)
    prior_proof = worker.read(H/(P+'proof-v6.json'))
    assert pin(H/(P+'proof-v6.json'))['sha256'] == '28cf2f070929ab8f01d47b1845021c7f5737afd724576ce1a829d85fcd3df8aa'
    gates = dict(physical_V6_missing_guard_control_before_training=True,
        physical_V7_main_full_actual_admission_then_preGPU_sentinel=True,
        original_CLI_parser_and_single_run_entry_preserved=True, import_and_default_off_CLI_pass=True,
        byte_identical_V6_earned_reverse_guard_before_entry=True, all_earned_math_binding_collective_counts_unchanged=True,
        protected_V6_PREP_workload_exact_outside_names=True, Ready_full_context_normal_readiness=True,
        Ready_full_context_primary_failure_owned_cleanup=True, previous_numerical_lifetime_component_controls_reused=True,
        no_actual_source_admission_GPU_runtime_archive_payload_or_queue=True)
    source_pins = {str(H/(P+suffix)):pin(H/(P+suffix)) for suffix in
        ('worker-v7.py','controller-v7.py','prepare-v7.py','integration-launchproof-v7.py','guide-v7.md','resource-failure-decision-v6.json')}
    result = dict(schema='backward_prefetch_V7_physical_entry_source_launchproof_v1',passed=True,gates=gates,
        source_only=True,default_off=True,dispatch_allowed=False,framework_imports=0,GPU_calls=0,queue_calls=0,
        actual_source_admission_executed=False,actual_job_runtime_reads=0,checkpoint_payload_reads=0,archive_trace_reads=0,
        completed_utc=datetime.now(timezone.utc).isoformat(),source_pins=source_pins,
        retained_V6_launch_control=old,repaired_V7_physical_launch=repaired,context_checks=contexts,
        reused_V6_proof=pin(H/(P+'proof-v6.json')),qualification=prior_proof['qualification'],
        mathematical_tensor_source_sha256=prior_proof['rendered_training_source_sha256'],
        exact_GF_tensor_core_sha256=prior_proof['exact_GF_tensor_core_sha256'],
        resource_receipt=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=4<<30,
            wall_hard_seconds=120,source_metadata_open_logical_bytes=sum(opened.values()),
            wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        scope='Physical script __main__ and complete actual admission function with strict declared metadata/SHA/prerequisite collaborators; current source hashing, root admission and GPU/model construction are explicitly excluded. Same original inline CLI deferred until the unchanged earned guard exists. No prior whole numerical fixtures repeated.')
    target = H/(P+'integration-launchproof-v7.json')
    assert not target.exists(); target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True,gates=len(gates),proof=pin(target),resource=result['resource_receipt'])))


if __name__ == '__main__':
    main()
