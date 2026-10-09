"""Create-only stdlib source/admission proof; no framework or fixture tensors."""
import ast
import builtins
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    begin = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [38, 39]
    worker = HERE / 'sft31_deterministic_attention_resume_20261008.py'
    preparation = HERE / 'sft31-deterministic-attention-resume-20261008-preparation-v1.json'
    original = ast.parse((HERE / 'sft31_sdpa_replay_v1.py').read_text())
    source = ast.parse(worker.read_text())
    prepared = json.loads(preparation.read_text())
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def function(tree, name):
        return next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)

    def calls(tree, attribute):
        return [x for x in ast.walk(tree) if isinstance(x, ast.Call)
            and isinstance(x.func, ast.Attribute) and x.func.attr == attribute]

    for name in ('restore_layout', 'difference'):
        check(name + '_AST_exact_original', ast.dump(function(source, name)) == ast.dump(function(original, name)))
    check('actual_attention_apply_AST_exact', len(calls(source, 'apply')) == 1
        and ast.dump(calls(source, 'apply')[0]) == ast.dump(calls(original, 'apply')[0]))
    check('both_backward_calls_AST_exact', len(calls(source, 'grad')) == 2
        and all(ast.dump(x) == ast.dump(calls(original, 'grad')[0]) for x in calls(source, 'grad')))
    check('no_FunctionEvent_table_stack_decoding', not any(calls(source, name)
        for name in ('events', 'key_averages', 'export_stacks', 'table')))
    check('no_new_backend_or_precision_implementation', not any(calls(source, name)
        for name in ('scaled_dot_product_attention', 'bmm', 'matmul', 'mm')))
    check('preparation_dispatch_false', prepared['dispatch_allowed'] is False)
    reference = json.loads((HERE / 'sft31-selected-sdpa-reference-plan-v1.json').read_text())
    retained = json.loads((HERE / 'sft31-sdpa-replay-plan-v1.json').read_text())
    check('FP64_policy_exact_original', prepared['numerical_policy']['unchanged_policy'] == reference['policy'])
    check('actual_global_fixture_only', all(c['actual_configuration']['window'] is None
        and c['actual_configuration']['groups'] == 8
        and c['actual_operand_layouts']['Q']['shape'][1:] == [32, c['tokens'], 512] for c in prepared['cases']))
    namespace = runpy.run_path(str(worker), run_name='source_test_only')

    class Trace:
        def __init__(self, events, size=100):
            self.events, self.size = events, size

        def stat(self):
            return type('Stat', (), {'st_size': self.size})()

        def read_text(self):
            return json.dumps({'traceEvents': self.events})

    def event(grid=(1, 4, 1)):
        return {'cat': 'kernel', 'name': 'fmha_cutlassB_f32_original', 'args': {'grid': list(grid)}}

    for tokens, count in ((1024, 8), (2047, 16)):
        result = namespace['kernel_provenance'](Trace([event()] * count), tokens)
        check('raw_grid_proof_T' + str(tokens), result['num_splits_key_from_actual_grid_and_pinned_source'] == 1)
    for label, trace in [('split16', Trace([event((16, 4, 1))] * 8)),
            ('wrong_heads', Trace([event((1, 8, 1))] * 8)), ('missing_kernel', Trace([])),
            ('wrong_count', Trace([event()] * 7)), ('oversized', Trace([], 8 * 2 ** 20 + 1))]:
        try:
            namespace['kernel_provenance'](trace, 1024)
        except AssertionError:
            checks.append('reject_' + label)
        else:
            raise AssertionError(label)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name.split('.')[0] not in ('torch', 'numpy', 'safetensors', 'transformers'), name
        return original_import(name, *args, **kwargs)

    with tempfile.TemporaryDirectory(prefix='sft31-det-source-') as temporary:
        target = Path(temporary) / 'unused'
        output, old_argv = io.StringIO(), sys.argv
        try:
            builtins.__import__, sys.argv = guarded_import, [str(worker), '--output', str(target)]
            with contextlib.redirect_stdout(output):
                namespace['main']()
        finally:
            builtins.__import__, sys.argv = original_import, old_argv
        check('default_off_no_output_no_Torch', not target.exists() and json.loads(output.getvalue())['torch_imported'] is False)
    plan = {'schema': 'sft31_deterministic_attention_operation_resume_20261008_v1',
        'dispatch_allowed': False, 'preparation': str(preparation), 'preparation_sha256': sha(preparation),
        'cases': prepared['cases'], 'sequence': ['deterministic', 'deterministic'],
        'policy': reference['policy'], 'fixture_sha256': prepared['inherited_fixture_sha256'],
        'budget': prepared['future_root_job_budget'], 'source_sha256': {**prepared['source_sha256'],
            str(worker): sha(worker), str(preparation): sha(preparation), str(Path(__file__).resolve()): sha(Path(__file__)),
            **{c['metadata']: retained['source_sha256'][c['metadata']] for c in prepared['cases']},
            str(HERE / 'e2b_actor_density_v1.py'): sha(HERE / 'e2b_actor_density_v1.py'),
            str(HERE / 'sft31_attention_tail_audit_v1.py'): sha(HERE / 'sft31_attention_tail_audit_v1.py')},
        'scope': 'Original attention8 imported implementation unchanged; new driver sequence/sourcefork explicit. No original full-SFT execution claim.',
        'prior_strict_failures_preserved': True, 'numerical_promotion': False, 'training_quality': 'UNMEASURED'}
    plan_path = HERE / 'sft31-deterministic-attention-resume-20261008-operation-plan-preparation-v2.json'
    try:
        with tempfile.TemporaryDirectory(prefix='sft31-det-plan-') as temporary:
            path = Path(temporary) / 'test.json'
            path.write_text(json.dumps(plan))
            try:
                namespace['admitted'](path)
            except AssertionError as error:
                check('unadmitted_run_rejects_before_Torch', str(error) == 'Root admission is required before --run')
            else:
                raise AssertionError('False plan admitted')
            positive = {**plan, 'dispatch_allowed': True}
            path.write_text(json.dumps(positive))
            check('admitted_schema_without_framework', namespace['admitted'](path)['sequence'] == ['deterministic', 'deterministic'])
            for field, value in [('sequence', ['default', 'deterministic']), ('policy', {}), ('cases', []), ('budget', {}), ('fixture_sha256', {})]:
                path.write_text(json.dumps({**positive, field: value}))
                try:
                    namespace['admitted'](path)
                except AssertionError:
                    checks.append('reject_changed_' + field)
                else:
                    raise AssertionError(field)
            for label, pins in [('missing_metadata_pin', {k: v for k, v in plan['source_sha256'].items()
                    if k != plan['cases'][0]['metadata']}), ('changed_metadata_pin',
                    {**plan['source_sha256'], plan['cases'][0]['metadata']: '0' * 64})]:
                path.write_text(json.dumps({**positive, 'source_sha256': pins}))
                try:
                    namespace['admitted'](path)
                except (AssertionError, KeyError):
                    checks.append('reject_' + label)
                else:
                    raise AssertionError(label)
    finally:
        check('no_framework_imported_in_proof', all(n not in sys.modules for n in ('torch', 'numpy', 'transformers', 'safetensors')))
    write(plan_path, plan)
    report = {'schema': 'sft31_deterministic_attention_source_cpu_proof_resume_20261008_v1',
        'status': 'PASS_SOURCE_ONLY', 'checks': checks, 'worker_sha256': sha(worker), 'proof_source_sha256': sha(Path(__file__)),
        'preparation_sha256': sha(preparation), 'operation_plan_sha256': sha(plan_path),
        'unadmitted_v1_draft_superseded': 'Initial source proof omitted explicit metadata-file pins; v2 inherits exact old replay metadata pins and checks actual layouts. Earlier draft files retained, never dispatched.',
        'scope': 'Source/AST/default-off/admission/synthetic raw-grid proof only. No tensors, framework or backend execution. Actual CUDA repeatability, memory and FP64 report remain future root-admitted measurements.',
        'resources': {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - begin,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'Torch_imported': False, 'tensor_bulk_reads': 0, 'GPU_calls': 0}}
    assert report['resources']['wall_seconds'] <= 120 and report['resources']['peak_RSS_bytes'] <= 2 * 2 ** 30
    report_path = HERE / 'sft31-deterministic-attention-resume-20261008-operation-cpu-proof-v2.json'
    write(report_path, report)
    manifest = {'label': 'sft31_deterministic_attention_resume_20261008_gpu3_v1', 'kind': 'diagnostic', 'gpus': [3],
        'cpu_threads': 2, 'worker_threads': 2, 'max_ram_gib': 4, 'max_gpu_memory_mib': {'3': 8192}, 'timeout_seconds': 120,
        'command': [str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--plan', str(plan_path), '--output', '{output}', '--run'],
        'source_sha256': {**plan['source_sha256'], str(plan_path): sha(plan_path), str(report_path): sha(report_path)},
        'dispatch_allowed': False, 'decision': 'Preparation only; worker refuses unadmitted plan. Two strict deterministic EFFICIENT repeats per retained global input; preserved strict FP64 failures and no quality/numerical/speed promotion.'}
    manifest_path = HERE / 'sft31-deterministic-attention-resume-20261008-operation-manifest-preparation-v2.json'
    write(manifest_path, manifest)
    print(json.dumps({'checks_passed': len(checks), 'worker_sha256': sha(worker), 'operation_plan_sha256': sha(plan_path),
        'CPU_proof_sha256': sha(report_path), 'manifest_preparation_sha256': sha(manifest_path), 'resources': report['resources']}))


if __name__ == '__main__':
    main()
