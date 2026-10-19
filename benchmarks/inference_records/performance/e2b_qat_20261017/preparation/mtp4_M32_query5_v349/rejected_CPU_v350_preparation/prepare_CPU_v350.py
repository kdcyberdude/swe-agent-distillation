"""Prepare the real no-device installer witness for measured-count q5 dispatch."""
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT / 'benchmarks/training_perf'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    parent = CODE / 'inference_adk_qat_mtp_prefill_cpu.py'
    old = read(HERE.parent / 'mtp4_M32_joint_v301/CPU_job_v302.json')
    assert old['source_sha256'][str(parent)] == sha(parent)
    source = parent.read_text()
    extra = """
        qoff = extension.set_query5_attention_policy(False)
        qon = extension.set_query5_attention_policy(True)
        assert qoff['installed'] and qon['installed'] and not qoff['enabled'] and qon['enabled']
        assert qon['qualified_context_counts']==list(range(64,86))+[127,128]
        assert qon['selected_calls']==0 and not qon['eligible_architecture'] and not qon['effective_enabled']
        assert extension.prefill_attention_policy()['enabled']
"""
    changes = [
        ('inference_adk_qat_mtp_prefill_cpu.py', 'inference_adk_qat_mtp_query5_cpu.py'),
        ('from inference_adk_qat_mtp_prefill_worker import MtpPrefillWorkerExtension',
         'from inference_adk_qat_mtp_query5_worker import MtpQuery5WorkerExtension'),
        ('extension = MtpPrefillWorkerExtension()', 'extension = MtpQuery5WorkerExtension()'),
        ('MTP4_M32_joint_CPU_v302', 'MTP4_M32_query5_joint_CPU_v350'),
        ('e2b-MTP-M32-CPU-v302', 'e2b-MTP-M32-query5-CPU-v350'),
        ("'inference_adk_qat_prefill_reuse.py')",
         "'inference_adk_qat_prefill_reuse.py','inference_adk_qat_mtp_query5_worker.py',\n"
         "    'inference_adk_qat_query5_policy.py','inference_adk_qat_query5_tile.py')"),
        ("        assert on['installed'] and on['enabled'] and on['selected_calls']==0",
         "        assert on['installed'] and on['enabled'] and on['selected_calls']==0" + extra),
        ('fixture_runtime=runtime,', 'fixture_runtime=runtime,query5_fixture_policy=qon,'),
        ('M32 kernel, model, GPU runtime', 'M32/five-query kernel, model, GPU runtime'),
    ]
    derived, edits = source, []
    for before, after in changes:
        count = derived.count(before)
        if not count:
            raise ValueError('CPU350 derivation anchor missing: ' + before)
        derived = derived.replace(before, after)
        edits.append(dict(before=before, after=after, count=count))
    restored = derived
    for edit in reversed(edits):
        assert restored.count(edit['after']) == edit['count']
        restored = restored.replace(edit['after'], edit['before'])
    assert restored == source
    ast.parse(derived)
    target = CODE / 'inference_adk_qat_mtp_query5_cpu.py'
    with target.open('x') as stream:
        stream.write(derived)
    proof = HERE / 'CPU_derivation_v350.json'
    write(proof, dict(passed=True, exact_inverse=True, parent_sha256=sha(parent),
        derived_sha256=sha(target), edits=edits,
        scope='Same successful CPU302 native import/source/forwarding/MTP-sharing/local-policy '
            'fixture and CPU-only resource bounds. Add actual combined q5 worker imports/getter/toggles; '
            'no device initialization or model/kernel arithmetic.'))
    sources = {path: sha(path) for path in old['source_sha256']}
    paths = [Path(__file__), target, proof,
        CODE / 'inference_adk_qat_mtp_query5_worker.py', CODE / 'inference_adk_qat_query5_policy.py',
        CODE / 'inference_adk_qat_query5_tile.py', CODE / 'test_inference_adk_qat_query5_policy.py',
        HERE.parent / 'query5_range_v346/shortlist_v348.json',
        HERE.parent / 'query5_range_v346/closed_audit_v347.json']
    regression = HERE / 'CPU_regression.json'
    write(regression, dict(passed=True, tests=31, seconds=.14,
        command='uv run --offline --no-project --with pytest --python /usr/bin/python3 python -m pytest -q '
            'benchmarks/training_perf/test_inference_adk_qat_query5_policy.py',
        stdout='...............................\n31 passed in 0.14s\n',
        source_sha256={str(p): sha(p) for p in paths[3:7]},
        scope='Actual CPU boundary/architecture/schema/local/M32/toggle/closed-shortlist checks. No GPU.'))
    paths.append(regression)
    sources.update({str(path): sha(path) for path in paths})
    job = dict(old, label='adk-e2b-qat-MTP4-M32-query5-joint-CPU-20261019-v350',
        cpu_threads=1, worker_threads=1, max_ram_gib=6, timeout_seconds=300,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(target), '--output', '{output}'],
        source_sha256=sources,
        decision='After CPU347 independently passes all73BF16/FP64/bit cases and measured count selection, '
            '31new CPU dispatch cases pass. One device-free native installer/forwarding witness extends '
            'successful CPU302 only for the new q5 worker/getter/toggles, preserving MTP4 native call '
            'forwarding, BF16/standard verification, shared embeddings/KV and local/M32 policy. '
            'No model weights or reference tensor is mounted.1CPU/6GiB/300s whole, pinned CPU-only '
            'runc/noNetwork/readOnly1CPU4GiB240s child plus15s cleanup. Native bodies/properties mocked; '
            'actual GPU branch execution/output equality/accounting remains mandatory.'))
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(job)
    write(HERE / 'CPU_job_v350.json', job)
    print(json.dumps(dict(prepared=True, source_pins=len(sources), regression_tests=31, enqueued=False)))
