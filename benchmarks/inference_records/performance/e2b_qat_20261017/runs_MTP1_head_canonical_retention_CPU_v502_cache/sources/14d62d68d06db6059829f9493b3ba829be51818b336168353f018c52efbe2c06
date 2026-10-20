"""Freeze two bounded native MTP1 nested-head witnesses and their CPU closure."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent
CODE = ROOT / 'benchmarks/training_perf'
PLAN = HERE / 'MTP1_head_canonical_route_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/MTP1_head_canonical_route_v502_cache')
sys.path.insert(0, str(CODE))
from gpu_queue import validate


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


def derive(old, new, pairs):
    text = old.read_text()
    changes = []
    for before, after in pairs:
        count = text.count(before)
        assert count > 0, before
        text = text.replace(before, after)
        changes.append(dict(before=before, after=after, count=count))
    ast.parse(text)
    with new.open('x') as stream:
        stream.write(text)
    return dict(source=str(old), source_sha256=sha(old), target=str(new),
        target_sha256=sha(new), replacements=changes)


def main():
    routing = read(PLAN / 'CPU_nested_head_routing.json')
    assert routing['passed'] and routing['native_dictionary_draft_override_excluded']
    test_log = Path('/tmp/gemma-mtp1-head-canonical-tests.log')
    assert '9 passed' in test_log.read_text()
    shutil.copyfile(test_log, PLAN / 'CPU_observer_tests.log')
    closure = HERE / 'close_MTP1_head_canonical_route_v502_cache.py'
    wrapper = CODE / 'inference_adk_qat_mtp1_head_canonical_close.py'
    head_check = """                head = phase['head_route']
                assert head['passed'] and not head['observer_active']
                assert head['target_head_dtype']=='torch.float32'
                assert head['draft_head_dtype']==head['target_dtype']==head['target_head_weight_dtype']=='torch.bfloat16'
                assert head['canonical_head_weight_verified'] and head['target_and_draft_weight_storage_pointers_unchanged']
                assert head['target_only_dictionary_override']==dict(head_dtype='float32',text_config=dict(head_dtype='float32'))
                assert head['native_target_calls']>0 and head['arithmetic_replaced'] is False
                canonical=head['canonical_checkpoint_head']
                assert canonical['verified'] and canonical['bytes']==805306368
                assert canonical['checkpoint_key']=='model.language_model.embed_tokens.weight'
                assert len(canonical['sha256'])==64
                frame=head['first_native_target_call']
                assert frame['hidden_dtype']==frame['weight_dtype']=='torch.bfloat16'
                assert frame['output_dtype']=='torch.float32' and frame['finite']
                assert frame['input_shape'][1]==1536 and frame['output_shape']==[frame['input_shape'][0],262144]
"""
    derivations = [derive(HERE / 'close_MTP1_M32_v502_cache.py', closure, [
        ('MTP1_M32_current_v502_cache', 'MTP1_head_canonical_route_v502_cache'),
        ('runs_MTP1_M32_paired_', 'runs_MTP1_head_canonical_paired_'),
        ("            raw.append(dict(path=str(path)", "            copy(path,record/'raw_step_work'/path.relative_to(output/'step_work'))\n            raw.append(dict(path=str(path)"),
        ("            assert result['draft_tokens']==1", "            assert result['head_dtype_override']==dict(head_dtype='float32',text_config=dict(head_dtype='float32'))\n            assert result['head_operation_git_commit']=='e2344645c6cd333a5bce086295576b57b99469d7'\n            assert result['full_quality_qualified'] is False\n            assert result['draft_tokens']==1"),
        ("                validate_runtime(phase['runtime'],draft_tokens=1)\n", "                validate_runtime(phase['runtime'],draft_tokens=1)\n" + head_check),
        ('original_receipt=receipt,source_pins_verified=', 'canonical_head_bytes_and_target_route_verified=passed,original_receipt=receipt,source_pins_verified=')]),
        derive(CODE / 'inference_adk_qat_mtp1_prefill_close.py', wrapper, [
            ('close_MTP1_M32_v502_cache.py', 'close_MTP1_head_canonical_route_v502_cache.py')])]
    write(PLAN / 'closure_derivations.json', dict(passed=True, derivations=derivations,
        original_native_runtime_sampling_cache_stop_and_target_work_checks_preserved=True,
        actual_target_FP32_draft_BF16_storage_and_finite_tensor_checks_added=True))
    prior = HERE / 'MTP1_M32_current_v502_cache'
    capture = RUNTIME / 'input'
    capture.mkdir(parents=True)
    reference = Path(read(prior / 'sm120_spec.json')['reference'])
    settings = read(reference / 'witness.json')
    old_capture = Path(read(prior / 'sm120_spec.json')['capture'])
    source = old_capture / settings['requests_file']
    assert sha(source) == settings['requests_sha256']
    inputs = {settings['requests_file']: source,
        'CPU_nested_head_routing.json': PLAN / 'CPU_nested_head_routing.json',
        'head_operation_admission.json': RUNTIME.parent / 'head_FP32_native_MTP2_v765/input/head_operation_admission.json'}
    retained = PLAN / 'input_sources'
    retained.mkdir()
    for name, source in inputs.items():
        shutil.copyfile(source, capture / name)
        shutil.copyfile(source, retained / name)
        assert sha(capture / name) == sha(retained / name) == sha(source)
    policy = ('Two actual native MTP1/M32 joint witnesses, one each on physicalGPU0and2, '
        '4CPU/24GiBqueue/22GiBDocker/420souter and380schild each; noGPU6. The native dictionary '
        'sets head_dtype=float32 at both outer and text_config levels; actual target forward must '
        'return FP32 from the original BF16 tied weights/hidden states, with separate BF16 draft, exact canonical BF16 head bytes before and after each phase, '
        'unchanged storage and native arithmetic. Six exact-source CPU configuration controls and '
        'nine observer/inverse/actual-checkpoint-byte controls pass; original independent all-vocabulary FP64 head operation '
        'proofs remain. Preserve original five sampling/cap/stop controls in native and M32 phases, '
        'all10 responses, APC reset/hits, actual native1 standard verifier, V2/uni/async/eager, '
        'B12/P8192/.65memory/32768ceiling, immutable actor input/checkpoint/assistant and full '
        'cache/cursor/target-FLOP accounting. No productionB128/graphs, full frozen quality, '
        'ADK task accuracy, performance or MFU promotion. Retain both terminal outcomes before '
        'CPU1/8GiB/300s independent closure; no retries until pass or reference/floor changes.')
    (PLAN / 'README.md').write_text('# Native MTP1 nested FP32 target-head routing\n\n' + policy + '\n')
    common = [Path(__file__), closure, wrapper,
        *[CODE / name for name in ['inference_adk_qat_mtp1_head_canonical_worker.py',
            'inference_adk_qat_mtp1_head_canonical_witness.py', 'test_inference_adk_qat_mtp1_head_canonical_route.py']],
        *[path for path in PLAN.rglob('*') if path.is_file()]]
    added = {str(path): sha(path) for path in common}
    recipes = {}
    for arch in ('sm120', 'sm89'):
        spec = deepcopy(read(prior / f'{arch}_spec.json'))
        spec.update(capture=str(capture), work=str(RUNTIME / arch), container=f'e2b-MTP1-head-canonical-{arch}-v502-cache')
        for filename, digest in spec['source_sha256'].items():
            assert sha(Path(filename)) == digest, filename
        spec['source_sha256'].update(added)
        write(PLAN / f'{arch}_spec.json', spec)
        job = deepcopy(read(prior / f'{arch}_job.json'))
        job.update(label=f'adk-e2b-qat-MTP1-head-canonical-{arch}-20261020-v502-cache',
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_mtp1_head_canonical_witness.py'),
                '--spec', str(PLAN / f'{arch}_spec.json'), '--output', '{output}'], decision=policy)
        job['source_sha256'].update(added)
        job['source_sha256'][str(PLAN / f'{arch}_spec.json')] = sha(PLAN / f'{arch}_spec.json')
        job['runtime_inputs_sha256'].update({str(capture / name): sha(capture / name) for name in inputs})
        validate(job)
        write(PLAN / f'{arch}_job.json', job)
        recipes[arch] = job
    cpu = deepcopy(read(prior / 'CPU_closure_job.json'))
    cpu.update(label='adk-e2b-qat-MTP1-head-canonical-closure-CPU-20261020-v502-cache',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(wrapper), '--output', '{output}'], decision=policy,
        source_sha256={**cpu['source_sha256'], **added,
            **{filename: digest for job in recipes.values() for filename, digest in job['source_sha256'].items()},
            **{str(PLAN / f'{arch}_job.json'): sha(PLAN / f'{arch}_job.json') for arch in recipes}})
    validate(cpu)
    write(PLAN / 'CPU_closure_job.json', cpu)
    assert shutil.disk_usage(RUNTIME).free > 24 * 2**30
    print(json.dumps(dict(prepared=True, GPU_jobs_submitted=False, observer_tests=9,
        configuration_cases=6, source_pins={arch: len(job['source_sha256']) for arch, job in recipes.items()})))


if __name__ == '__main__':
    main()
