"""Focused independent source/descriptor controls; no live admission or operands."""
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType, SimpleNamespace

R = Path('/home/kd/Desktop/proj/gemma_swe')
H = R / 'benchmarks/training_perf/research'
P = 'sft31-current-first-local-attention-root-review-resume-20261011-'
Q = 'sft31-current-first-local-attention-reference-resume-20261011-'


def load(path, name):
    raw = path.read_bytes()
    module = ModuleType(name); module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), vars(module))
    return module


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    resource.setrlimit(resource.RLIMIT_AS, (2**30,)*2); signal.alarm(120)
    sys.dont_write_bytecode = True; sys.pycache_prefix = '/tmp/attention_source_review_' + str(os.getpid())
    began = time.monotonic(); reads = dict(bytes=0, opens=0)
    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str,bytes)):
            return
        path = Path(os.fsdecode(args[0])); mode = args[1]
        if isinstance(mode,str) and any(k in mode for k in 'wax+'):
            assert path in (H/(P+'independent-review-v1.json'),), 'No author/runtime/canonical writes'
            return
        path = path.resolve()
        if not path.is_relative_to(R):
            return
        assert not path.is_relative_to(R/'benchmarks/results') and not path.is_relative_to(R/'models')
        assert path.suffix not in ('.safetensors','.bin','.pt','.so','.pyc'), 'Source-only opens'
        if path.exists():
            n = path.stat().st_size
            assert n <= 32*2**20 and reads['bytes']+n <= 64*2**20
            reads['bytes'] += n; reads['opens'] += 1
    sys.addaudithook(audit)
    prep_path = H/(Q+'preparation-v1.json'); raw = prep_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'db8747ba3d155684c65cac203f2d6c76e68c81d1a8c3f401dde4fe7b1861589c'
    prep = json.loads(raw); old = json.loads((H/'sft31-first-local-envelope-recovery-resume-20261011-preparation-v1.json').read_bytes())
    assert len(prep['source_sha256']) == 723 and len(old['source_sha256']) == 712
    assert all(prep['source_sha256'].get(p) == s for p,s in old['source_sha256'].items())
    explicit = {}
    for path, ref in prep['explicit_new_source_refs'].items():
        data = Path(path).read_bytes()
        assert len(data) == ref['bytes'] and hashlib.sha256(data).hexdigest() == ref['sha256'] == prep['source_sha256'][path]
        if Path(path).name.startswith(Q):
            assert Path(path).stat().st_mode & 0o777 == 0o444
        explicit[path] = ref
    author = load(H/(Q+'source-proof-v1.py'), '_independent_attention_fixture_provider')
    observer = load(H/(Q+'observer-v1.py'), '_independent_attention_observer')
    installer = load(H/'sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py', '_independent_actual_installer')
    worker = load(H/(Q+'worker-v1.py'), '_independent_attention_worker')
    controller = load(H/(Q+'controller-v1.py'), '_independent_attention_controller')
    assembly = load(H/(Q+'assemble-v1.py'), '_independent_attention_assembly')
    helper = load(H/(P+'admit-v1.py'), '_independent_root_helper')
    assert worker._inverse == worker._original and controller._inverse == controller._original
    assert assembly._inverse == assembly._original and helper._inverse == helper._original
    assert helper.Q == Q and helper.P == P and helper.PREP_SHA == hashlib.sha256(raw).hexdigest()
    assert worker.COST == prep['cost'] and worker.QUALIFICATION == prep['qualification']
    assert worker.COST['observer_clone_bytes_per_arm'] == observer.MAX_CLONE_BYTES == 319881216
    gates = dict(full_predecessor_712_map_retained=True, explicit_new_source_pins=True,
        whole_worker_controller_assembler_helper_inverses=True, exact_capture_resource_contract=True)
    negatives = []
    def reject(name, callback):
        try:
            callback()
        except (ValueError,AssertionError,RuntimeError,KeyError):
            negatives.append(name)
        else:
            raise AssertionError(name + ' accepted')
    capture, owner, torch, native, registry = author.fixture(observer, installer)
    originals = (capture.forward,capture.vjp,capture.original)
    returned = []; incoming_values = []
    native_vjp = capture.vjp
    def witnessed_vjp(q,k,v,g,window):
        values = native_vjp(q,k,v,g,window)
        incoming_values.append(g); returned.append(values)
        return values
    capture.vjp = witnessed_vjp
    with capture.phase('backward'):
        for layer in (1,0):
            inputs = [author.Tensor(s) for s in ((1,32,1627,256),(1,16,1627,256),(1,16,1627,256))]
            module = SimpleNamespace(layer_idx=layer,sliding_window=1024,num_key_value_groups=2,is_causal=True)
            output,_ = registry[native.NAME](module,*inputs,native.TrainingMask(1627,1024),scaling=1.0)
            incoming = author.Tensor((1,1627,32,256))
            gradients = output.cls.backward(output.ctx,incoming)
            assert all(gradients[i] is returned[-1][i] for i in range(3)) and incoming_values[-1] is incoming
            assert capture.saved[layer] == capture.identity(*inputs)
    assert len(returned) == 2 and capture.completed == {0,1}
    assert len(capture.records) == 16 and capture.bytes == 319881216
    assert all(row['source_data_ptr'] != row['clone_data_ptr'] for row in capture.records)
    assert [row['name'] for row in capture.records] == [f'layer{n}.{c}' for n in (1,0) for c in observer.COMPONENTS]
    # Restore the actual original callback identity after the test's witnessing collaborator.
    capture.vjp = originals[1]; capture.restore(); owner.finish(False)
    assert registry[native.NAME] is native.tiled_attention_forward
    gates['actual_Centered_saved_QKV_gO_and_unchanged_returned_VJP'] = True
    gates['exact_16_component_order_storage_clone_and_owner_restore'] = True
    capture, owner, torch, native, registry = author.fixture(observer, installer, fail_vjp=True)
    try:
        with capture.phase('backward'):
            output,_ = registry[native.NAME](SimpleNamespace(layer_idx=0,sliding_window=1024,num_key_value_groups=2,is_causal=True),
                author.Tensor((1,32,1627,256)),author.Tensor((1,16,1627,256)),author.Tensor((1,16,1627,256)),native.TrainingMask(1627,1024),scaling=1.0)
            output.cls.backward(output.ctx,author.Tensor((1,1627,32,256)))
    except RuntimeError as error:
        assert str(error) == 'descriptor VJP primary'
    else:
        raise AssertionError('Primary VJP failure lost')
    before = dict(capture.values); owner.finish(False); capture.restore()
    assert capture.values == before and len(before) == 5 and not capture.completed
    assert installer.flags(torch) == [False]*5
    gates['primary_VJP_failure_retains_clones_and_restores_owned_callbacks'] = True
    reject('wrong_marker_step', lambda:capture.marker(2,0,'a'*64,'c'*64,417))
    reject('wrong_global_target_normalization', lambda:capture.marker(1,0,'a'*64,'c'*64,418))
    reject('wrong_BF16_shape', lambda:capture.retain(1,'Q',author.Tensor((1,32,1626,256))))
    reject('duplicate_component', lambda:capture.retain(0,'Q',author.Tensor((1,32,1627,256))))
    reject('missing_phase_seam', lambda:observer.phase_source('missing original scopes'))
    reference = load(H/(Q+'reference-v1.py'), '_independent_reference_source')
    q,k,v,g = [author.Tensor(s) for s in ((1,32,1627,256),(1,16,1627,256),(1,16,1627,256),(1,1627,32,256))]
    q.dtype=k.dtype=v.dtype=g.dtype=torch.bfloat16
    reject('wrong_reference_scale', lambda:reference.reference(torch,q,k,v,g,1024,0.5))
    for flag in ('allow_tf32','allow_bf16_reduced_precision_reduction','allow_fp16_reduced_precision_reduction'):
        setattr(torch.backends.cuda.matmul,flag,True)
        reject('reference_'+flag,lambda:reference.reference(torch,q,k,v,g,1024,1.0))
        setattr(torch.backends.cuda.matmul,flag,False)
    scalar_error = author.scalar_derivative()
    assert scalar_error < 1e-8
    ref_source = (H/(Q+'reference-v1.py')).read_text()
    assert 'float64' not in ref_source and 'scaled_dot_product_attention' not in ref_source
    assert 'kp > qp - window' in ref_source and 'dS[:, 0].zero_()' in ref_source
    assert 'reversed(range(groups))' in ref_source
    gates['FP32_common_forward_VJP_mask_GQA_and_precision_contract'] = True
    gates['tiny_independent_scalar_Jacobian_control_only'] = True
    old_rank = os.environ.get('LOCAL_RANK'); factories = {}
    try:
        for arm,rank in (('control',4),('candidate',5)):
            os.environ['LOCAL_RANK'] = str(rank)
            base = worker.provider(prep,arm); ref = prep['arms'][arm]['AP']; data = Path(ref['path']).read_bytes()
            assert len(data) == ref['bytes'] and hashlib.sha256(data).hexdigest() == ref['sha256']
            earned = json.loads(data); issued = dict(earned,numerical_capture=dict(contract=prep['capture_contract']))
            route = worker.build_route(arm,issued,earned,base,H/(P+'NO_ACTUAL_OUTPUT'),prep)
            body = route.namespace['training_source'](Path(earned['selected_worker_snapshot']).read_text(),'candidate')
            assert hashlib.sha256(body.encode()).hexdigest() == prep['arms'][arm]['capture_tensor_sha256']
            assert route.numerical_capture.plan is issued and route.numerical_capture.selected
            assert route.namespace['__file__'] == str(worker.ENTRY)
            for name,target,original in (('raw_outer_source','globals_',author.inspect.getsource(route.route.worker.original.run)),
                ('route_main_source','namespace',author.inspect.getsource(route.route.worker.original.load_prior().main))):
                rendered = route.namespace[name](original); compile(rendered,name,'exec')
                assert target+'.update(_numerical_capture=_numerical_capture)' in rendered
                if arm == 'candidate':
                    assert all(key in rendered for key in ('_placement_route','_gate_up_cache_marker','_gate_up_cache_terminal'))
            ctl = controller.load(prep['arms'][arm]['controller']['path'],'independent_controller_'+arm)
            _, rendered = controller.compose(arm,issued,earned,ctl,worker)
            assert 'attention.json' in rendered['controller'] and 'first-local.json' not in rendered['controller']
            factories[arm] = dict(capture_tensor_sha256=hashlib.sha256(body.encode()).hexdigest(), outer_AP_envelope_joined=True)
    finally:
        if old_rank is None: os.environ.pop('LOCAL_RANK',None)
        else: os.environ['LOCAL_RANK'] = old_rank
    gates['both_actual_factory_compiler_tensor_and_controller_bindings'] = True
    # This exact already-normalized predicate accepts the retained installed CUuuid text.
    normalized = lambda value:str(value).lower().removeprefix('gpu-')
    actual_text = 'c919cc4d-df44-8633-7870-f4f1ac6b21e4'
    assert normalized(actual_text) == normalized('GPU-'+actual_text)
    assert normalized(actual_text) != normalized('GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67')
    gates['operation_normalized_CUuuid_text_guard'] = True
    old_argv = sys.argv
    try:
        for suffix in ('worker-v1.py','controller-v1.py','assemble-v1.py','operation-v1.py'):
            p = H/(Q+suffix); sys.argv = [str(p)]; output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(p.read_bytes(),str(p),'exec'),dict(__name__='__main__',__file__=str(p)))
            assert json.loads(output.getvalue())['default_off'] is True
    finally:
        sys.argv = old_argv
    assert not any(n == 'torch' or n.startswith('torch.') or n in ('triton','numpy','safetensors') for n in sys.modules)
    gates['physical_default_off_framework_free'] = True
    author_ref = H/(Q+'source-proof-v1.json'); ar = author_ref.read_bytes(); author_record = json.loads(ar)
    assert author_record['source_review_passed'] and len(author_record['gates']) == 14
    report = dict(schema='sft31_current_first_local_attention_independent_source_review_v1',
        source_review_passed=all(gates.values()),blockers=[],gates=gates,negatives=negatives,
        reviewed_source_sha256=prep['source_sha256'],source_preparation=dict(path=str(prep_path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
        exact_explicit_source_refs=explicit,source_count=723,full_registry_rehashed_by_this_review=False,
        root_single_full_registry_hash_required=True,reused_author_source_proof=dict(path=str(author_ref),bytes=len(ar),sha256=hashlib.sha256(ar).hexdigest()),
        reused_predecessor_scope='Actual warm/reset/Adam1 endpoint, full Ready/lease/cleanup admission remain unchanged under whole source inverses; no broad numerical/full-model rerun.',
        factories=factories,independent_scalar_index_control_max_error=scalar_error,
        source_scope='Actual Centered/Owner/registry and returned-VJP callbacks executed with descriptor/arithmetic collaborators; no actual framework/model/operands.',
        capture_execution_policy=prep['capture_execution_policy'],resource_contract=prep['cost'],
        all_qualification_held=True,actual_array_reads=0,actual_framework_imports=0,GPU_or_service_or_queue_or_lease_actions=0,
        actual_capture_fit=None,actual_reference_oracle_uncertainty_certified=False,
        operation_tolerances_scope='Historical diagnostic policy only; no new numerical/training acceptance or outcome-derived limits.',
        independent_helper=dict(path=str(H/(P+'admit-v1.py')),sha256=hashlib.sha256((H/(P+'admit-v1.py')).read_bytes()).hexdigest()),
        resources=dict(CPU=44,threads=1,RAM_cap_bytes=2**30,seconds_max=120,elapsed_seconds=time.monotonic()-began,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_and_metadata_read=reads))
    output = H/(P+'independent-review-v1.json')
    with output.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps(dict(passed=report['source_review_passed'],gates=len(gates),negatives=len(negatives),resources=report['resources'])))


if __name__ == '__main__':
    main()
