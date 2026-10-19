"""Derive the device-free observer import fixture from successful CPU302."""
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
SOURCE = HERE.parent / 'fast_prefill_source_v357'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    overlay = json.loads((SOURCE / 'overlay_CPU_v363.json').read_text())
    assert overlay['passed'] and overlay['native_draft_derivation_body_executed']
    assert sha(Path(overlay['private_overlay'])) == overlay['private_overlay_sha256']
    parent = CODE / 'inference_adk_qat_mtp_prefill_cpu.py'
    original = parent.read_text()
    extra = '''    config.cache_config = NS(kv_sharing_fast_prefill=False)
    runner.fast_prefill = None
    runner.model.model.fast_prefill_enabled = False
    import inference_adk_qat_fast_prefill_worker as fast
    policy = extension.fast_prefill_policy()
    assert policy['installed'] and not policy['enabled'] and not policy['model_enabled']
    assert not policy['runner_helper_installed'] and not any(policy['counts'].values())
    dummy = NS(layers=[NS(self_attn=NS(attn=NS(layer_name='fixture')))])
    positions = NS(shape=(17,))
    metadata = NS(num_logits_indices=3,logits_indices_padded=NS(shape=(4,)))
    ctx = NS(attn_metadata={'fixture':metadata})
    forwarded, sentinel_forward = [], object()
    def native_forward(*args,**kwargs):
        forwarded.append((args,kwargs))
        return sentinel_forward
    with patch.object(fast,'_NATIVE',native_forward), patch.object(fast,'get_forward_context',lambda:ctx), \\
            patch.object(fast,'KVSharingFastPrefillMetadata',NS), \\
            patch.object(fast,'_COUNTS',dict(calls=0,reduced_calls=0,input_rows=0,selected_rows=0,padded_cross_rows=0)):
        assert fast.observed(dummy,None,positions,flag=sentinel_forward) is sentinel_forward
        assert forwarded == [((dummy,None,positions),dict(flag=sentinel_forward))]
        assert fast._COUNTS == dict(calls=1,reduced_calls=1,input_rows=17,selected_rows=3,padded_cross_rows=4)
        def failing_forward(*args,**kwargs):
            raise RuntimeError('CPU-fixture')
        with patch.object(fast,'_NATIVE',failing_forward):
            try:
                fast.observed(dummy,None,positions)
            except RuntimeError as error:
                assert str(error)=='CPU-fixture'
            else:
                raise AssertionError('Native failure was suppressed')
        assert fast._COUNTS['calls']==1
'''
    destination = json.loads((SOURCE / 'image_package_path_v363.json').read_text())['package_root'] + '/config/vllm.py'
    changes = [
        ('inference_adk_qat_mtp_prefill_cpu.py', 'inference_adk_qat_fast_prefill_import_cpu.py'),
        ('from inference_adk_qat_mtp_prefill_worker import MtpPrefillWorkerExtension',
         'from inference_adk_qat_fast_prefill_worker import FastPrefillMtpWorkerExtension'),
        ('extension = MtpPrefillWorkerExtension()', 'extension = FastPrefillMtpWorkerExtension()'),
        ('MTP4_M32_joint_CPU_v302', 'fast_prefill_import_CPU_v365'),
        ('e2b-MTP-M32-CPU-v302', 'e2b-fast-prefill-import-CPU-v365'),
        ("'inference_adk_qat_prefill_reuse.py')", "'inference_adk_qat_prefill_reuse.py','inference_adk_qat_fast_prefill_worker.py')"),
        ('    extension.model_runner,extension.device = runner,object()\n',
         '    extension.model_runner,extension.device = runner,object()\n' + extra),
        ('native_forwarding_bodies_mocked=True,fixture_runtime=runtime,',
         'native_forwarding_bodies_mocked=True,fixture_runtime=runtime,fast_forward_fixture_passed=True,fast_policy=policy,'),
        ("        '--mount',f'type=bind,src={results},dst=/output',",
         "        '--mount',f'type=bind,src={results},dst=/output',\n"
         f"        '--mount','type=bind,src={overlay['private_overlay']},dst={destination},readonly',"),
    ]
    derived, edits = original, []
    for before, after in changes:
        assert before in derived, before
        edits.append(dict(before=before, after=after, count=derived.count(before)))
        derived = derived.replace(before, after)
    restored = derived
    for edit in reversed(edits):
        assert restored.count(edit['after']) == edit['count']
        restored = restored.replace(edit['after'], edit['before'])
    assert restored == original
    ast.parse(derived)
    worker = CODE / 'inference_adk_qat_fast_prefill_import_cpu.py'
    with worker.open('x') as stream:
        stream.write(derived)
    write(HERE / 'CPU_derivation_v365.json', dict(passed=True, exact_inverse=True,
        parent_sha256=sha(parent), derived_sha256=sha(worker), edits=edits,
        scope='Reuse original real native MTP/M32 import/source/forwarding fixture. Add actual fast observer '
            'import/getter and CPU forward/failure/count fixtures, private overlay mount; no model weights or GPU.'))
    old = json.loads((HERE.parent / 'mtp4_M32_joint_v301/CPU_job_v302.json').read_text())
    assert all(sha(Path(path)) == digest for path, digest in old['source_sha256'].items())
    added = [Path(__file__), worker, CODE / 'inference_adk_qat_fast_prefill_worker.py',
        CODE / 'inference_adk_qat_fast_prefill_witness.py', CODE / 'test_inference_adk_qat_fast_prefill_witness.py',
        HERE / 'CPU_derivation_v365.json', SOURCE / 'overlay_CPU_v363.json',
        SOURCE / 'prepare_overlay_v363.py', SOURCE / 'guard_v363.patch',
        SOURCE / 'row_routing_CPU_v358.json', SOURCE / 'report.json', SOURCE / 'image_package_path_v363.json']
    old['source_sha256'].update({str(path): sha(path) for path in added})
    old.update(label='adk-e2b-qat-fast-prefill-import-CPU-20261019-v365', cpu_threads=1,
        worker_threads=1, max_ram_gib=6, timeout_seconds=300,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--output', '{output}'],
        decision='Before GPU: actual private-image observer imports/source guards, native MTP/M32 '
            'forwarding and fast-forward success/failure/count fixtures. Preserve native arithmetic '
            'and installed guard. No weights/reference tensors, no CUDA,1CPU/6GiB/300s whole.')
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(old)
    write(HERE / 'CPU_job_v365.json', old)
    print(json.dumps(dict(prepared=True, source_pins=len(old['source_sha256']), enqueued=False)))
