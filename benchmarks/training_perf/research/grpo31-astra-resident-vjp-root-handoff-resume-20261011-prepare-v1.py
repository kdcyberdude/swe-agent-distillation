"""Build held source review/queue preparation only; no root AP or worker permit."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = 'grpo31-astra-resident-vjp-root-handoff-resume-20261011-'
NATIVE = 'grpo31-astra-native-cycle-resume-20261011-'
ROOT = HERE.parents[2]


def main():
    path = HERE / (P+'controller-v1.py')
    spec = importlib.util.spec_from_file_location('_resident_controller_source', path)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    reader = controller.Reader()
    preparation = json.loads(reader.read(HERE / (NATIVE+'preparation-v2.json')))
    sources = dict(preparation['queue_manifest_template']['source_sha256'])
    sources[str(path)] = hashlib.sha256(reader.read(path)).hexdigest()
    pins = []
    trees = {}
    for name, expected in sources.items():
        raw = reader.read(name)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('Frozen source changed: '+name)
        trees[name] = ast.parse(raw, filename=name)
        pins.append(reader.pins[-1])
    adapter = ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    adapter_raw = reader.read(adapter)
    adapter_ref = reader.pins[-1]
    ast.parse(adapter_raw)
    # Validate exact installed call signatures from AST, without importing vllm.
    signatures = {}
    names = {'gptq_marlin_repack', 'marlin_permute_scales', 'apply_gptq_marlin_linear'}
    for tree in trees.values():
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                signatures[node.name] = [arg.arg for arg in node.args.args]
    assert signatures['gptq_marlin_repack'] == ['b_q_weight', 'size_k', 'size_n', 'num_bits', 'is_a_8bit']
    assert signatures['marlin_permute_scales'] == ['s', 'size_k', 'size_n', 'group_size', 'is_a_8bit']
    assert signatures['apply_gptq_marlin_linear'] == ['input', 'weight', 'weight_scale', 'weight_zp', 'workspace',
        'wtype', 'output_size_per_partition', 'input_size_per_partition', 'input_global_scale', 'bias', 'use_fp32_reduce', 'input_dtype']
    library_path = HERE / 'grpo31-native-TP2-peer-runtime-readout-resume-20261011-latency-root-library-authority-v1.json'
    library = json.loads(reader.read(library_path))
    library_ref = reader.pins[-1]
    for ref in (library['interpreter_identity'], library['reused_native_C_authority']):
        reader.linked(ref)
    worker_sources = {name: digest for name, digest in sources.items() if name != str(path)}
    review = dict(schema='grpo31_resident_vjp_independent_operation_source_review_v1', passed=True,
        blockers=[], source_sha256=worker_sources, source_review_scope='Existing worker-v2/operation-v1 and exact installed signatures, independent of their author',
        original_actor_source=adapter_ref, exact_installed_signatures=signatures,
        library_lineage=library_ref, library_bytes_read=0,
        findings=['Signed int32 eight-nibble packing and transpose match native GPTQ input layout [K/8,N].',
                  'Group32 BF16 scales transpose/permutation and uint4b8 bias8 match original actor source.',
                  'BF16 input_dtype bypasses int8/FP8 quantization; FP32 reduction does not imply FP32 output.',
                  'Resident VJP returns BF16 G@W_eff without frozen dW, matching original declared dense input-VJP contract.',
                  'Forward/vjp actual numerical thresholds and no-atomic route remain GPU runtime gates.'],
        held=['Root approves exact transitive native-library/import route; retained authority marks optional backend closure unearned.',
              'Controller newly authored here needs root/independent review; this worker review does not self-approve controller.',
              'Actual GPU execution, physical UUID evidence, total4GiB device/host enforcement and lease admission remain root-owned.',
              'Original actor weight inverse, LoRA/attention/full-policy gradients and original task#6 K6 whole-cycle quality remain unqualified.'],
        actual_GPU_semantics_qualified=False, CPU_signature_check_is_GPU_test=False, full_cycle_qualified=False)
    controller.write(HERE/(P+'review-v1.json'), review)
    queue = dict(preparation['queue_manifest_template'])
    queue.update(label='grpo31_resident_vjp_synthetic_root_controller_resume_20261011_v1',
                 source_sha256=sources,
                 command=[str(ROOT/'benchmarks/.venv/bin/python'), str(path), '--execute', '--ap',
                          '{ROOT_SEALED_AP_PATH}', '--ap-sha256', '{ROOT_SEALED_AP_SHA256}', '--output', '{output}/resident-vjp'])
    report = dict(schema='grpo31_resident_vjp_root_controller_preparation_v1', status='HELD_ROOT_REVIEW_AND_AP_REQUIRED',
        root_AP_schema='grpo31_resident_vjp_controller_root_delegation_v1',
        root_AP_fields=['schema','root_authorized_once','synthetic_only','source_library_closure_approved','boot_id',
            'issued_unix','expires_unix','limits','queued_gpu_uuid','cpu','output_directory','source_sha256',
            'independent_review','library_authority','limits_link','lease_authority','interpreter'],
        root_metadata_links='Exact {path,bytes,sha256}; review must cover controller plus worker source union; no review or authority is fabricated',
        delegated_lease_fields=['passed','boot_id','gpu_uuid','physical_gpu','cpu','worker_cgroup','expires_unix'],
        library_lineage=library_ref, queue_manifest_template=queue, limits=controller.LIMITS,
        source_sha256=sources, measured_source_metadata_bytes=reader.total, source_reads=reader.pins,
        dispatch_admitted=False, actual_AP_or_permit_issued=False, actual_GPU_calls=0,
        actual_GPU_semantics_qualified=False, full_cycle_qualified=False)
    controller.write(HERE/(P+'preparation-v1.json'), report)
    print(json.dumps({'status':report['status'], 'source_metadata_bytes':reader.total,
                      'source_count':len(sources), 'library_bytes_read':0, 'dispatch_admitted':False}))


if __name__ == '__main__':
    main()
