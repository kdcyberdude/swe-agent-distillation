"""Prepare the unchanged full ADK audit plus six-rank q5-source guards."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PREP = HERE.parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    parent = PREP / 'retain_and_audit_v313.py'
    source = parent.read_text()
    extra = """    query5_policies = []
    for line in native.read_text().splitlines():
        if 'native_query5_reuse_policy' in line:
            query5_policies.append(json.loads(line[line.index('{'):]))
    assert len(query5_policies) == 6 and {p['pid'] for p in query5_policies} == {p['pid'] for p in policies}
    shortlist = read(prep.parent / 'query5_range_v346/shortlist_v348.json')
    for policy in query5_policies:
        assert policy['default_enabled'] and policy['eligible_capability'] == [12, 0]
        assert policy['qualified_context_counts'] == shortlist['qualified_context_counts']
        assert policy['max_query_length'] == 5 and policy['global_head_size'] == 512
        assert policy['query_heads'] == 8 and policy['KV_heads'] == 1 and policy['block_size'] == 16
        assert policy['query_tile'] == 32 and policy['num_warps'] == 4
        assert policy['helper_sha256'] == prepared_spec['prepared_sources_sha256']['inference_adk_qat_query5_tile.py']
        assert policy['policy_source_sha256'] == prepared_spec['prepared_sources_sha256']['inference_adk_qat_query5_policy.py']
        assert policy['source_sha256'] == prepared_spec['prepared_sources_sha256']['inference_adk_qat_mtp_query5_worker.py']
        assert policy['selection_sha256'] == sha(prep.parent / 'query5_range_v346/shortlist_v348.json')
    witness = Path(prepared_spec['query5_model_witness'])
    assert sha(witness) == prepared_spec['query5_model_witness_sha256'] and read(witness)['witness_passed']
    result['query5_startup_policy_headers'] = query5_policies
    result['query5_runtime_selection_counts_recorded'] = False
    result['query5_limitations'] = 'Actual six-worker source/default guards, not final per-call selection counts. Prior full-model eager witness exercises count64 on5090 and native4090; operation graph gates are separate. No loaded-graph output equivalence or task-quality promotion.'
"""
    replacements = [
        ("version, kind = '312', 'mtp4_M32_mem95_state15'", "version, kind = '353', 'mtp4_M32_query5_mem200_state14'"),
        ('mtp4_M32_mem95_state15_v312', 'mtp4_M32_query5_mem200_state14_v353'),
        ("    spec = importlib.util.spec_from_file_location('retention_v120',", extra + "    spec = importlib.util.spec_from_file_location('retention_v120',"),
        ("        measured_context_failures=context_failures,", "        measured_context_failures=context_failures,\n        full_campaign_context_failures=[r for r in all_monitors if r['type']=='context_failure'],"),
        ('retain_and_audit_v314.py', 'retain_and_audit_v355.py'),
    ]
    derived = source
    for before, after in replacements:
        assert before in derived
        derived = derived.replace(before, after)
    inverse = derived
    for before, after in reversed(replacements):
        assert after in inverse
        inverse = inverse.replace(after, before)
    assert inverse == source
    compile(derived, '<ADK-q5-audit>', 'exec')
    target = PREP / 'retain_and_audit_v354.py'
    with target.open('x') as stream:
        stream.write(derived)
    per_gpu_parent = PREP / 'retain_and_audit_v333.py'
    per_gpu = per_gpu_parent.read_text().replace('mtp4_M32_mem200_state14_v331', 'mtp4_M32_query5_mem200_state14_v353')
    per_gpu = per_gpu.replace('per_gpu_work_v333.json', 'per_gpu_work_v355.json')
    compile(per_gpu, '<ADK-q5-per-GPU-audit>', 'exec')
    per_gpu_target = PREP / 'retain_and_audit_v355.py'
    with per_gpu_target.open('x') as stream:
        stream.write(per_gpu)
    write(HERE / 'closure_derivation_v354.json', dict(passed=True, exact_inverse=True,
        parent_sha256=sha(parent), derived_sha256=sha(target), replacements=replacements,
        per_gpu_parent_sha256=sha(per_gpu_parent), per_gpu_derived_sha256=sha(per_gpu_target),
        gates='All original120s/480s, source/step/native-MTP/power/DRAM/PCIe/context/attempt/per-GPU-conservation checks. '
            'Add six actual q5 installer headers/source guards and original model witness. No weaker gate or quality promotion.'))
    old = json.loads((PREP / 'mtp4_M32_mem95_state15_v312/closure_job_v313.json').read_text())
    # Drop only the obsolete optional profiler dependencies inherited by the GPU cohort.
    gpu = json.loads((HERE / 'job.json').read_text())
    sources = {path: digest for path, digest in old['source_sha256'].items()
        if not Path(path).name in ('inference_adk_qat_cpu_stacks.py', 'test_inference_adk_qat_cpu_stacks.py')}
    assert all(sha(path) == digest for path, digest in sources.items())
    sources.update(gpu['source_sha256'])
    added = [Path(__file__), target, per_gpu_target, HERE / 'closure_derivation_v354.json', HERE / 'job.json']
    sources.update({str(path): sha(path) for path in added})
    old.update(label='adk-e2b-qat-MTP4-M32-query5-closure-CPU-20261019-v354',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_retention_run.py'),
            '--script', str(target), '--output', '{output}'], source_sha256=sources,
        decision='Only after GPU353 has a terminal receipt, retain all attempts and independently audit '
            'source pins, useful-work ledger, actual six-worker q5/M32/MTP policy, hardware/energy and '
            'context failures plus exact per-GPU conservation. No GPU successor or task-quality promotion.')
    write(HERE / 'closure_job_v354.json', old)
    print(json.dumps(dict(prepared=True, enqueue_only_after_GPU353_terminal=True, enqueued=False, source_pins=len(sources))))
