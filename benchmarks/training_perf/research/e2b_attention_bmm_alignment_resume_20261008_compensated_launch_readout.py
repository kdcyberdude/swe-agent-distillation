"""Strict actual launch audit, reusable represented F64 binding and compiled metadata."""
import ast
import json
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_compensated16_readout as previous
import e2b_attention_bmm_alignment_resume_20261008_compensated_launch as worker

JOB = worker.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_head0_compensated_launch_resume_20261008_gpu1_v1'
ARMS = ('Neumaier_32x64_w4_control', 'Neumaier_64x64_w4', 'Neumaier_64x64_w8')


def assess(output):
    original = worker.original
    raw = Path(previous.__file__).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'assess')
    code = ast.get_source_segment(raw, node)
    for before, after in (
        ('compensated16-admitted-plan-v1.json', 'compensated-launch-admitted-plan-v1.json'),
        ('compensated16-manifest-v1.json', 'compensated-launch-manifest-v1.json'),
        ('worker.previous.previous.plan_contract(prep, plan)', 'worker.previous.previous.previous.plan_contract(prep, plan)'),
        ("'e2b_attention_bmm_alignment_resume_20261008_compensated16.py')}",
         "'e2b_attention_bmm_alignment_resume_20261008_compensated16.py', 'e2b_attention_bmm_alignment_resume_20261008_compensated_launch.py')}"),
        ('len(inventory) == 15 and len(files) == 14', 'len(inventory) == 16 and len(files) == 15'),
        ('e2b_attention_bmm_alignment_compensated16_operation_v1', 'e2b_attention_bmm_alignment_compensated_launch_operation_v1'),
        ('ACTUAL_NEUMAIER_AV_DQ_PASS_K16_STOPPED_SLOWER', 'ACTUAL_NEUMAIER64_W4_AV_DQ_GATES_PASS_HEAD0'),
    ):
        original.require(code.count(before) == 1, 'Frozen Neumaier audit seam changed: ' + before)
        code = code.replace(before, after, 1)
    namespace = {**vars(previous), 'worker': worker, 'JOB': JOB, 'ARMS': ARMS, '__file__': str(Path(__file__).resolve())}
    base_path = output.with_name(output.stem + '-source-audit.json')
    exec(compile(code, __file__ + ':same-strict-launch-source-audit', 'exec'), namespace)
    namespace['assess'](base_path)
    result = original.read(base_path)
    runtime = original.read(JOB / 'worker/operation-result.json')
    plan = original.read(JOB / 'worker/executed-plan.json')
    cases = {row['name']: row for row in original.capture_cases(plan)}
    references, reference_bytes = {}, 0
    for row in runtime['cases']:
        case, ref = cases[row['name']], row['retained_F64_reference']
        path = JOB / 'worker' / (row['name'] + '-represented-F64-reference.npy')
        original.require(ref['path'] == str(path) and original.sha(path) == ref['sha256']
            and ref['dtype'] == 'float64' and ref['shape'] == [7437,512] and ref['actual_fixture'] == case['proof']
            and ref['represented_A_sha256'] == case['tensors']['A']['payload_sha256']
            and ref['represented_B_sha256'] == case['tensors']['B']['payload_sha256']
            and ref['Torch_git'] == runtime['Torch_git'], 'Exact actual represented F64 reference binding')
        with path.open('rb') as stream:
            original.require(stream.read(6) == b'\x93NUMPY', 'Actual NPY magic')
            version = stream.read(2)
            original.require(version in (b'\x01\x00', b'\x02\x00', b'\x03\x00'), 'Known non-pickle array header')
            count = int.from_bytes(stream.read(2 if version == b'\x01\x00' else 4), 'little')
            original.require(0 < count <= 65536, 'Bounded reference array header')
            header = ast.literal_eval(stream.read(count).decode('utf-8').strip())
            original.require(header == dict(descr='<f8', fortran_order=False, shape=(7437,512))
                and path.stat().st_size == stream.tell() + 8 * 7437 * 512, 'Complete represented FP64 array payload')
        reference_bytes += path.stat().st_size
        references[row['name']] = ref
        original.require(row['numerical']['Neumaier_64x64_w4']['coordinate_and_each_row_gates_pass'] is True,
                         'Actual faster launch passes unchanged strict operation gates')
    original.require(reference_bytes <= plan['policy']['F64_reference_archive_cap_bytes'] == 64 * 2**20, 'Original reusable reference cost cap')
    compiled_path = JOB / 'worker/compiled-kernel-metadata.json'
    compiled = original.read(compiled_path)
    original.require(set(compiled) == {'32x64-w4','64x64-w4','64x64-w8'}, 'Every actually launched Neumaier configuration retained')
    for name, metadata in compiled.items():
        original.require(metadata['n_regs'] >= 0 and metadata['n_spills'] >= 0 and metadata['shared_bytes'] >= 0
            and metadata['target_arch'] == 120 and metadata['num_warps'] == int(name[-1])
            and metadata['source_path'] == str(Path(worker.previous.__file__))
            and metadata['source_sha256'] == plan['source_sha256'][metadata['source_path']]
            and metadata['PTX_bytes'] > 0 and metadata['cubin_bytes'] > 0
            and all(len(metadata[key]) == 64 and all(c in '0123456789abcdef' for c in metadata[key])
                for key in ('compiler_hash','PTX_sha256','cubin_sha256')), 'Source-bound actual compiled/load resource and binary-hash records')
    result.update(schema='e2b_attention_actual_compensated_launch_readout_v1',
        status='ACTUAL_NEUMAIER64_W4_AV_DQ_GATES_PASS_HEAD0', retained_F64_references=references,
        retained_F64_reference_bytes=reference_bytes, reference_header_SHA_and_operand_binding_verified=True,
        reference_source='Fresh shared F64 Torch mm on same captured represented inputs, finite-checked by the archived executed source.',
        independent_reference_array_recompute=False, compiled_kernel_metadata=compiled,
        compiled_kernel_metadata_sha256=original.sha(compiled_path), binary_hash_independent_recompute=False,
        compiled_metadata_recorded_outside_timing=True, only_captured_actual_head0_qualified=True,
        broader_head_geometry_training_qualification=False, declared_source_audit=dict(path=str(base_path), sha256=original.sha(base_path)))
    original.write(output, result)
    print(json.dumps(dict(status=result['status'], retained_F64_reference_bytes=reference_bytes,
                          actual_owned_unique_files=result['actual_owned_unique_files'])))


if __name__ == '__main__':
    parser = previous.previous.previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    assess(parser.parse_args().output)
