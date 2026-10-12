"""Bounded CPU-only construction/proof for the48-update scheduling integration."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'e2b-astra-gpu-gradient-validation-resume-20261011'
BASE = HERE / 'e2b-sft-av-cache48-resume-20261008-av-admitted-plan-v3.json'
BASE_SHA = '794fb251b653d3d3b8475546ef34acd0baacbc60bd19b1d7052727b5fa9684e1'
REFERENCE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache48_resume_20261008_av_v3_r48/worker/result.json'
READS = {}
AUDITED_READ_BYTES = 0


def audit(event, args):
    global AUDITED_READ_BYTES
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    mode = args[1] or ''
    if str(path).startswith(str(ROOT) + '/') and not any(c in mode for c in 'wax+'):
        if '/models/' in str(path) or path.suffix in ('.safetensors', '.npy', '.npz', '.pt', '.so'):
            raise ValueError('No actual model/tensor/framework library reads')
        if path.exists():
            AUDITED_READ_BYTES += path.stat().st_size
            if AUDITED_READ_BYTES > 64*2**20:
                raise ValueError('Audited64MiB source/metadata bound')


def raw(path, expected=None):
    path = Path(path)
    assert path.suffix in ('.py', '.json', '.cu', '.cpp', '.h') and '/models/' not in str(path)
    size = path.stat().st_size
    assert sum(READS.values()) + size <= 64*2**20
    READS[str(path)] = READS.get(str(path), 0) + size
    value = path.read_bytes()
    assert expected is None or hashlib.sha256(value).hexdigest() == expected, str(path)
    return value


def digest(path):
    return hashlib.sha256(raw(path)).hexdigest()


def module(suffix):
    path = HERE / (PREFIX + suffix)
    value = importlib.util.module_from_spec(importlib.util.spec_from_file_location('_proof' + suffix.replace('-', '_'), path))
    exec(compile(raw(path), str(path), 'exec'), value.__dict__)
    return value


def write(suffix, value):
    (HERE / (PREFIX + suffix)).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def synthetic(plan):
    path = HERE / 'e2b-astra-25pct-sustained-resume-20261011-prepare-proof-v1.py'
    source = raw(path).decode()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'synthetic')
    source = ast.get_source_segment(source, fn)
    for before, after in [('182163126983196672','20240347442577408'), ('19759680','2195520'), ('336888','37432'),
                          ('432','48'), ('433','49'), ('640.0','72.0'), ('660.0','88.0'),
                          ('original_SFT_source_forks=0','original_SFT_source_forks=1'),
                          ("plan['sustained_controller']", "plan['gradient_controller']")]:
        source = re.sub(r'\b'+before+r'\b', after, source) if before in ('432', '433') else source.replace(before, after)
    namespace = dict(hashlib=hashlib, json=json)
    exec(compile(source, 'synthetic48_metadata', 'exec'), namespace)
    return namespace['synthetic'](plan)


def main():
    sys.dont_write_bytecode = True
    sys.addaudithook(audit)
    os.sched_setaffinity(0, {43})
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s preparation bound')))
    signal.alarm(120)
    started = time.monotonic()
    worker, integration, reader, controller = [module(s) for s in ('-worker-v1.py','-integration-v1.py','-reader-v1.py','-controller-v1.py')]
    base = json.loads(raw(BASE, BASE_SHA))
    reference_raw = raw(REFERENCE)
    reference = json.loads(reference_raw)
    widths = [v['width'] for v in reference['per_rank'][0]['checkpoint_cache']['attention_av_cache']['records'][:35]]
    assert widths.count(256) == 28 and widths.count(512) == 7
    checked = {}
    for path, expected in base['source_sha256'].items():
        p = Path(path)
        if p.suffix in ('.py','.cu','.cpp','.h') and '/models/' not in path and p.name != 'gpu_queue.py':
            raw(p, expected)
            checked[path] = expected
    sft = raw(base['sft_worker']).decode()
    rendered_sft = integration.training_source(sft)
    rendered_wrappers = {base[key]:integration.sha_text(integration.witness_source(raw(base[key]).decode())) for key in ('softmax_entry','norm_entry','composition_entry')}
    rendered_pilot = worker.pilot_main(raw(worker.PILOT).decode())
    rendered_cache = worker.fork_source(raw(base['cache_source']).decode())
    plan = copy.deepcopy(base)
    plan.pop('root_source_admission')
    plan.update(schema='e2b_gradient_validation_transfer_batching48_PREP_v1', default_off=True, dispatch_admitted=False,
                hold_reason='Root source/runtime/isolated-six-GPU admission required; numerical and endpoint quality held',
                cache_entry=str(worker.__file__), gradient_controller=str(controller.__file__), sustained_layer_widths=widths,
                decision='Screen exact48-update gradient validation transfer batching against retained currentAV48; preserve objective/arithmetic/hash/counts/caps; no new quality calls',
                qualification_scope='Short exact-arithmetic scheduling screen; numerical attention, payload endpoint, sustainedMFU and quality remain held',
                current_control_reference=dict(job=str(REFERENCE.parent.parent),result_sha256=hashlib.sha256(reference_raw).hexdigest()))
    plan['evaluation_budget'] = dict(updates=48,changing_global_batches=6,warmup_passes=1,physical_ranks=6,
                                     child_timeout_seconds=200,external_timeout_seconds=240,new_heldout_forward_calls=0,complete_six_batch_cycles=8,arms=1)
    plan['quality_policy'].update(reuse_requires='Separate exact endpoint state/payload and current absolute-numerical admission required; this metadata reader never promotes quality',
                                  automatic_reuse=False, broader_quality='HELD',new_heldout_calls=0)
    plan['stop_rules'] = ['Stop on source, namespace, missing/nonfinite gradient, cache/count or30/23GiB cap failure.',
                          'Retain first local exact-arithmetic diagnostic difference for investigation; no automatic quality inheritance.',
                          'Stop the candidate screen if slower; require controlled sustained>=600s confirmation with margin before25%MFU claim.',
                          'No model/objective/cache selector/norm reduction/clip/Adam arithmetic changes; all per-update gradient hashes remain.']
    candidate_path = HERE / (PREFIX + '-candidate-v2.py')
    plan['gradient_validation'] = dict(candidate=str(candidate_path),candidate_sha256=digest(candidate_path),
        rendered_sft_sha256=integration.sha_text(rendered_sft),rendered_wrapper_sha256=rendered_wrappers,
        rendered_pilot_main_sha256=integration.sha_text(rendered_pilot), rendered_cache_sha256=integration.sha_text(rendered_cache),
        exact_namespace=integration.TARGET_NAME,expected_forks_per_rank=1,every_update_hash_preserved=True,
        temporary_gradient_bytes=10715136,actual_peak_memory_required=True,
        source_proof=dict(path=str(HERE/(PREFIX+'-source-proof-v2.json')),sha256=digest(HERE/(PREFIX+'-source-proof-v2.json'))),
        reference_result=dict(path=str(REFERENCE),sha256=hashlib.sha256(reference_raw).hexdigest()))
    for path in [Path(m.__file__) for m in (worker,integration,reader,controller)]+[candidate_path,Path(__file__),reader.BASE,HERE/(PREFIX+'-proof-v2.py')]:
        plan['source_sha256'][str(path.resolve())] = digest(path)
    plan['source_sha256'][str(BASE)] = BASE_SHA
    plan['source_sha256'][str(HERE/(PREFIX+'-source-proof-v2.json'))] = plan['gradient_validation']['source_proof']['sha256']
    write('-PREP-v1.json', plan)
    manifest = dict(label='e2b_astra_gradient_validation_48_resume_20261011_v1',kind='performance',gpus=list(range(6)),
                    cpu_threads=26,worker_threads=4,max_ram_gib=208,timeout_seconds=240,
                    max_gpu_memory_mib=plan['resources']['max_gpu_memory_mib'],environment={},diagnostic_timing=False,
                    default_off=True,dispatch_allowed=False,hold_reason=plan['hold_reason'],automatic_promotion=False,
                    decision=plan['decision'],command=[str(ROOT/'benchmarks/.venv/bin/python'),str(controller.__file__),
                    '--run','--plan',str(worker.ADMITTED),'--output','{output}'],source_sha256=plan['source_sha256'])
    write('-manifest-PREP-v1.json', manifest)
    write('-reader-PREP-v1.json', dict(schema='e2b_gradient48_count_route_reader_PREP_v1',default_off=True,dispatch_allowed=False,
        reader=str(reader.__file__),reader_sha256=digest(reader.__file__),metadata_paths={},metadata_sha256={},root_source_runtime_gate=None,
        metadata_read_limit_bytes=64*2**20,CPU_threads=1,RAM_GiB=.5,timeout_seconds=120,automatic_promotion=False,
        hold_reason='Root must pin actual terminal named metadata and verify closed source archive/all-six runtime/declared namespace source changes'))
    verify, derivation = reader.derived_verify()
    args = synthetic(plan)
    accepted = verify(*args)
    assert accepted['updates'] == 48 and not accepted['automatic_promotion']
    mutations = [
        ('wrong Adam step',args[0]['per_rank'][0]['rows'][-1],'optimizer_step',47),
        ('source fork hidden',args[1][0],'original_SFT_source_forks',0),
        ('missing AV replay',args[1][0]['attention_av_cache']['counts'],'reused_calls',1714),
        ('wrong memory cap',args[1][2],'peak_reserved_GPU_bytes',24*2**30),
        ('owned child survives',args[3],'owned_process_group_closed',False),
        ('warm optimizer reset',args[0]['per_rank'][0]['rows'][9],'optimizer_step',1),
        ('replay inflatedMFU',args[0]['measured_loop'],'estimated_mfu_pct_of_nominal_dense_bf16',90),
    ]
    rejected = []
    for label, obj, key, value in mutations:
        old = obj[key];obj[key] = value
        try:
            verify(*args)
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError(label)
        finally:
            obj[key] = old
    exact = reader.compare_rows(reference, reference)
    assert exact['all294_rows_exact']
    modified = copy.deepcopy(reference)
    modified['per_rank'][2]['rows'][3]['gradient_sha256'] = '0'*64
    assert reader.compare_rows(reference,modified)['differences_by_field']['gradient_sha256'] == 1
    summary = integration.Route(plan, lambda *_:None).summary()
    summary['calls'] = 1
    values = dict(result=copy.deepcopy(args[0]))
    values['result']['source_sha256'] = plan['gradient_validation']['rendered_sft_sha256']
    python_route = [(plan[key], name) for key, name in (
        ('softmax_entry','_e2b_av_cache_selected_softmax'),('norm_entry','_e2b_softmax_resource_selected_norm'),
        ('norm_kernel','_e2b_fused_norm_sft_kernel'),('composition_entry','_e2b_fused_norm_sft_composition'),
        ('compact_wrapper','_e2b_compact_pointer_compact'),('pointer_wrapper','_e2b_compact_pointer_pointer'),
        ('sft_worker','_e2b_pointer_product_sealed_sft'))]
    loaded_records = []
    for path, name in python_route:
        is_sft, is_witness = path == plan['sft_worker'], path in rendered_wrappers
        loaded_records.append(dict(path=path,namespace=name,original_sha256=plan['source_sha256'][path],
            rendered_sha256=plan['gradient_validation']['rendered_sft_sha256'] if is_sft else rendered_wrappers.get(path,plan['source_sha256'][path]),
            declared_change='gradient_scheduling_and_source_metadata' if is_sft else 'source_fork_witness_only' if is_witness else 'none'))
    for _ in range(2):
        for name, path in plan['native_libraries'].items():
            loaded_records.append(dict(path=path,namespace=name,original_sha256=plan['source_sha256'][path],rendered_sha256=plan['source_sha256'][path],declared_change='none'))
    for rank in range(6):
        for row in values['result']['per_rank'][rank]['rows']:
            row['gradient_sha256'] = 'a'*64
        values[f'gradient{rank}'] = dict(rank=rank,completed=True,loader_hooks_restored=True,plan_sha256='test-plan',
            entry_sha256=plan['source_sha256'][plan['cache_entry']],gradient_validation_scheduling_fork=summary,
            rendered_pilot_main_sha256=plan['gradient_validation']['rendered_pilot_main_sha256'],loaded=loaded_records)
        for role in ('cache','softmax','norm','composition'):
            values[f'{role}{rank}'] = dict(rank=rank,completed=True,original_SFT_source_forks=1,gradient_validation_scheduling_fork=summary,plan_sha256='test-plan')
        values[f'softmax{rank}'].update(original_extension_restored=True,original_selected_norm_delegations=1,
            backward_arithmetic_native=True,cached_forward_arithmetic_native=True,entry_sha256=plan['source_sha256'][plan['softmax_entry']])
        values[f'norm{rank}'].update(original_norm_method_restored=True,original_composition_delegations=1,
            heldout_no_grad_uses_original_norm=True,unscaled512_uses_original_norm=True,entry_sha256=plan['source_sha256'][plan['norm_entry']])
        values[f'composition{rank}'].update(original_SFT_delegations=1,pointer_products_enabled_in_both_arms=True,
            compact_backward_enabled=True,entry_source_sha256=plan['source_sha256'][plan['composition_entry']])
    assert reader.verify_route(values,plan,'test-plan') == summary
    for label,obj,key,value in [
        ('hidden scheduling fork',values['cache0'],'original_SFT_source_forks',0),
        ('loader hook survives',values['gradient1'],'loader_hooks_restored',False),
        ('false result source',values['result'],'source_sha256','wrong'),
        ('missing perupdate hash',values['result']['per_rank'][2]['rows'][2],'gradient_sha256',None),
        ('norm hook survives',values['norm3'],'original_norm_method_restored',False),
        ('wrong final namespace witness',loaded_records[6],'namespace','_e2b_compact_sealed_sft'),
    ]:
        old = obj[key];obj[key] = value
        try:
            reader.verify_route(values,plan,'test-plan')
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError(label)
        finally:
            obj[key] = old
    # Exercise the real path+namespace dispatch machinery without importing the
    # transformed training program or any actual framework.
    route_plan = copy.deepcopy(plan)
    fake_source = 'test_namespace = __name__\n'
    route_plan['gradient_validation']['rendered_sft_sha256'] = integration.sha_text(fake_source)
    route = integration.Route(route_plan, lambda *_:SimpleNamespace())
    saved_transform = integration.training_source
    integration.training_source = lambda _:fake_source
    try:
        try:
            route.load(plan['sft_worker'], '_e2b_compact_sealed_sft')
        except ValueError:
            rejected.append('wrong final SFT namespace')
        else:
            raise AssertionError('Wrong namespace admitted')
        loaded = route.load(plan['sft_worker'], integration.TARGET_NAME)
        assert loaded.test_namespace == integration.TARGET_NAME and route.calls == 1
        try:
            route.load(plan['sft_worker'], integration.TARGET_NAME)
        except ValueError:
            rejected.append('duplicate final SFT namespace')
        else:
            raise AssertionError('Duplicate final load admitted')
        route.restore()
    finally:
        integration.training_source = saved_transform
        sys.modules.pop(integration.TARGET_NAME, None)
    # Metadata-shaped stand-in exercises binary-extension passthrough without
    # opening any real native library or importing a framework.
    standin = HERE / (PREFIX + '-synthetic-library-standin.json')
    standin.write_text('{}\n')
    try:
        tiny_plan = dict(source_sha256={str(standin):digest(standin)},native_libraries={'standin':str(standin)},
                         softmax_entry='unused1',norm_entry='unused2',composition_entry='unused3')
        sentinel = SimpleNamespace()
        passthrough = integration.Route(tiny_plan, lambda path,name:sentinel)
        assert passthrough.load(str(standin),'standin') is sentinel
        assert passthrough.loaded[0]['declared_change'] == 'none'
    finally:
        standin.unlink()
    default_off = []
    saved_argv = sys.argv
    try:
        for target in (worker,controller,reader):
            sys.argv = [target.__file__]
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                target.main()
            default_off.append(json.loads(stream.getvalue()))
        for target, prep_path in ((worker,worker.PREP),(controller,worker.PREP),(reader,HERE/(PREFIX+'-reader-PREP-v1.json'))):
            sys.argv = [target.__file__,'--run','--plan',str(prep_path),'--output',str(HERE/(PREFIX+'-must-not-exist'))]
            try:
                target.main()
            except ValueError:
                pass
            else:
                raise AssertionError('PREP admitted physical runtime')
        assert not (HERE/(PREFIX+'-must-not-exist')).exists()
    finally:
        sys.argv = saved_argv
    assert '--' in controller.command(worker.ADMITTED, Path('/tmp/provided-output'))
    assert not any(key in sys.modules for key in ('torch','numpy','safetensors','transformers'))
    proof=dict(status='GRADIENT48_INTEGRATION_SOURCE_AND_SYNTHETIC_PROOF_PASS_NOT_DISPATCHED',
               actual_namespace_contract=integration.TARGET_NAME,source_pins_checked=len(checked),
               source_read_bytes=sum(READS.values()),source_read_inventory=READS,source_limit_bytes=64*2**20,
               audited_source_metadata_read_bytes=AUDITED_READ_BYTES,
               original_SFT_inverse_exact=True,metadata_wrapper_inverse_exact=True,cache_count_inverse_exact=True,
               reader_derivation=derivation,synthetic_count_pass=True,rejected_mutations=rejected,
               actual_namespace_driver_synthetic_test=True,default_off_entries=default_off,physical_PREP_rejection_count=3,
               synthetic_nested_route_witness_checks=True,native_extension_passthrough_standin_test=True,
               retained294_row_reference_selfcheck=True,first_local_gradient_difference_detected=True,
               framework_imports=0,GPU_calls=0,payload_reads=0,queue_calls=0,runtime_admission=False,automatic_promotion=False,
               CPU=dict(affinity=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    write('-integration-source-proof-v1.json',proof)
    print(json.dumps({k:proof[k] for k in ('status','source_read_bytes','rejected_mutations','CPU')}))


if __name__ == '__main__':
    main()
