"""Derive the original FP64/graph probe for the isolated SM120 bulk variant."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    parent = CODE / 'inference_adk_qat_marlin_launch_probe.py'
    original = parent.read_text()
    controller = '''import inference_adk_qat_marlin_operation_run as runtime
import inspect


def run(spec, output, **kwargs):
    if spec['gpu'] != 0:
        raise ValueError('Bulk prototype admits physicalGPU0/SM120 only')
    source = inspect.getsource(runtime.run)
    assert source.count('timeout=380') == 1
    changed = source.replace('timeout=380', 'timeout=140')
    assert changed.replace('timeout=140', 'timeout=380') == source
    namespace = dict(vars(runtime))
    exec(compile(changed, '<bounded-bulk-operation-host>', 'exec'), namespace)
    namespace['run'](spec, output, **kwargs)'''
    before_control = '''                abi = custom(0)
                if not torch.equal(abi.view(torch.int16), control.view(torch.int16)):
                    save_file(dict(native=control.cpu(), ABI=abi.cpu()), output / 'first_ABI_failure.safetensors')
                    raise AssertionError('Default adapter must reproduce every public native output word')'''
    after_control = '''                abi = custom(0).clone()
                public_words_exact = torch.equal(abi.view(torch.int16), control.view(torch.int16))
                bulk = custom(1)
                if not torch.equal(abi.view(torch.int16), bulk.view(torch.int16)):
                    save_file(dict(compiled_cp_async=abi.cpu(), bulk_B=bulk.cpu()),
                        output / 'first_transport_failure.safetensors')
                    raise AssertionError('Transport-only variant must reproduce every compiled-control word')
                del bulk'''
    scope_start = "        scope='Same actual BF16 operands and original W4/group32 weights. Native compiled kernels, '"
    start = original.index(scope_start)
    end = original.index("qualification.')", start) + len("qualification.')")
    old_scope = original[start:end]
    new_scope = '''        scope='Original actual BF16 inputs and signedW4/group32 weights/scales, native dequantization '
              'and FP32 MMA/non-atomic reduction. Compiled cp.async and bulk_B must match every '
              'output word; public-native word identity is descriptive and both compiled variants '
              'must independently pass unchanged FP64/native tolerances. Every graph output word '
              'matches its own eager result.12cases atM128/8192,64actual rows/all columns versus '
              'the original FP64 inputs. Ten rotated warm/256MiB-evicted eager/graph samples. '
              'SM120 only; no new model, ADK MFU, intermediate geometry or task-quality qualification.')'''
    edits = [
        ('"""Actual-QAT operation screen for two existing native128-thread launch families."""',
         '"""Transport-only SM120 Marlin screen using original FP64 and graph gates."""'),
        ('from inference_adk_qat_marlin_operation_run import run', controller),
        ('assert (prop.major, prop.minor) in ((12, 0), (8, 9))', 'assert (prop.major, prop.minor) == (12, 0)'),
        ('assert prop.multi_processor_count == (170 if prop.major == 12 else 128)', 'assert prop.multi_processor_count == 170'),
        ('inference_adk_qat_marlin_launch.cpp', 'inference_adk_qat_marlin_bulk.cu'),
        ('modes = dict(native_M64_K64_N128_1CTA=1, native_M48_K64_N128_2CTAs=2)',
         'modes = dict(compiled_cp_async=0, bulk_B=1)'),
        (before_control, after_control),
        ('native_ABI_all_output_words_exact=True,',
         'compiled_control_public_native_words_exact=public_words_exact, transport_all_output_words_exact=True,'),
        (old_scope, new_scope),
    ]
    derived, proof = original, []
    for before, after in edits:
        assert before in derived
        proof.append(dict(before=before, after=after, count=derived.count(before)))
        derived = derived.replace(before, after)
    restored = derived
    for row in reversed(proof):
        assert restored.count(row['after']) == row['count']
        restored = restored.replace(row['after'], row['before'])
    assert restored == original
    ast.parse(derived)
    target = CODE / 'inference_adk_qat_marlin_bulk_probe.py'
    with target.open('x') as stream:
        stream.write(derived)
    with (HERE / 'probe_derivation_v385.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=True, exact_inverse=True,
            parent_sha256=sha(parent), derived_sha256=sha(target), edits=proof,
            scope='Reuse original actual-input/FP64/finite/native-RMS/graph/timing gates. '
                'Add strict all-word bulk/compiled-control equality. Native-to-compiled word identity '
                'is descriptive because compiler/launch can differ; numerical gates stay mandatory. '
                'Only GPU0,140s child bound. No GPU execution in preparation.'), indent=2) + '\n')
    print(json.dumps(dict(prepared=True, numerical_gate_unchanged=True, GPU_executed=False)))
