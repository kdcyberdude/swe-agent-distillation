"""Bind and prepare the bounded M32/q5/M32 witness after actual CPU350 success."""
import hashlib
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
PARENT = HERE.parent / 'mtp4_M32_joint_v301'
sys.path.insert(0, str(CODE))
from gpu_queue import validate


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    cpu = read(HERE / 'CPU_job_v350.json')
    queue = QUEUE / cpu['label']
    receipt, report = read(queue / 'receipt.json'), read(queue / 'worker/report.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out'] and report['passed']
    assert report['actual_installer_imports_and_source_guards_passed']
    assert report['combined_local_policy_installed'] and report['policy_toggle_preserves_MTP_hooks']
    assert report['native_forwarding_bodies_mocked'] and not report['CUDA_initialized'] and report['GPU_calls'] == 0
    assert read(queue / 'launch.json')['source_sha256'] == cpu['source_sha256']
    assert all(sha(path) == digest for path, digest in cpu['source_sha256'].items())
    assert all(sha(queue / 'sources' / digest) == digest for digest in cpu['source_sha256'].values())

    # Replay the established argv/constructor fixture with only declared changes.
    original = (PARENT / 'argv_binding_CPU_v303.py').read_text()
    derived = original.replace("HERE = Path(__file__).resolve().parent", "HERE = Path(__file__).resolve().parent")
    changes = [
        ('import inference_adk_qat_mtp_compatibility as original',
         'import inference_adk_qat_mtp_prefill_witness as original'),
        ('import inference_adk_qat_mtp_prefill_witness as candidate',
         'import inference_adk_qat_mtp_query5_witness as candidate'),
        ('MTP4_M32_argv_CPU_v303', 'MTP4_M32_query5_argv_CPU_v351'),
        ("    forwarded = []\n", "    forwarded = []\n"),
        ("    with patch.object(sys,'argv',argv),patch.object(candidate,'worker',record_worker):\n        candidate.main()\n    assert forwarded==[['/capture','/reference','/work/results']]",
         "    # The candidate's __main__ parser is checked statically; constructors below execute real worker paths.\n    import ast\n    tree = ast.parse(entry.read_text())\n    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'worker'\n        and ast.unparse(node) == 'worker(args.capture, args.reference, args.output)' for node in ast.walk(tree))"),
        ("original.worker(capture,reference,target/'original_constructor',\n                scheduler_cls='inference_adk_qat_mtp_scheduler.Mtp4ObservedScheduler',draft_tokens=4)",
         "original.worker(capture,reference,target/'original_constructor')"),
        ("    assert restored==constructors[0]", "    assert constructors[1]['max_num_seqs']==128 and constructors[0]['max_num_seqs']==12\n    restored['max_num_seqs'] = constructors[0]['max_num_seqs']\n    assert restored==constructors[0]"),
        ("=='inference_adk_qat_mtp_prefill_worker.MtpPrefillWorkerExtension'",
         "=='inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension'"),
        ('argv_binding_CPU_v303.json', 'argv_binding_CPU_v351.json'),
        ('constructor_identity_except_worker_extension=True', 'constructor_identity_except_worker_extension_and_max_num_seqs=True'),
        ('all constructor kwargs match except the declared composed extension',
         'all constructor kwargs match except the declared composed extension and12->128 sequence ceiling'),
        ('constructor_identity_except_worker=True', 'constructor_identity_except_worker_and_max_num_seqs=True'),
    ]
    edits = []
    for before, after in changes:
        assert before in derived, before
        count = derived.count(before)
        derived = derived.replace(before, after)
        edits.append(dict(before=before, after=after, count=count))
    restored = derived
    for edit in reversed(edits):
        assert restored.count(edit['after']) == edit['count']
        restored = restored.replace(edit['after'], edit['before'])
    assert restored == original
    binding_source = HERE / 'argv_binding_CPU_v351.py'
    with binding_source.open('x') as stream:
        stream.write(derived)
    write(HERE / 'argv_derivation_v351.json', dict(exact_inverse=True,
        parent_sha256=sha(PARENT / 'argv_binding_CPU_v303.py'), edits=edits))
    runpy.run_path(str(binding_source), run_name='__main__')
    binding = read(HERE / 'argv_binding_CPU_v351.json')
    assert binding['passed'] and binding['constructor_identity_except_worker_extension_and_max_num_seqs']
    assert all(sha(path) == digest for path, digest in binding['source_sha256'].items())

    decision = dict(
        decision='Test operation-qualified measured-count5090 q5 attention in an unchanged native MTP4/M32 engine. '
            'Three phases M32/native-q5, M32/guarded-q5, M32/native-q5. Preserve original controls and compare native repetition separately from candidate outputs/stops. '
            'Require actual count64 selection on5090, no selections on4090, and independently reconciled207response ledgers.',
        cost='Two independent queue-owned GPU0/2 diagnostics, each4CPUs,24GiB queue/22GiB Docker,380s child+cleanup/420s total. GPU6 excluded. '
            'The shared queue defers admission behind current owners. No six-GPU ADK run is automatically admitted.',
        cheaper_evidence='CPU350 passed in13.73s; all43original source pins and snapshots verified. '
            'Reuse31dispatch checks,73native-BF16/FP64 cases and six witness regressions. Actual Docker argv and native/candidate constructors replay on CPU with execution intercepted. '
            'These checks cannot prove model execution, selected kernels, output stability or useful-work accounting.',
        contract='Original QAT/BF16 target and verified BF16 assistant, native V2/uni/async/MTP4/standard verifier,32K,.65VRAM/P8192/eager. '
            'Only extension and12->128 sequence ceiling change from the qualified parent. Original five controls plus64greedy512token diagnostic calls per phase; '
            'ignore_eos applies only to the additional batch-holding diagnostic. Preserve every failure/partial. '
            'No ADK throughput, full-graph, task-quality, sustained MFU or energy/bandwidth qualification.')
    write(HERE / 'GPU_admission_decision_v351.json', decision)
    added = [Path(__file__), binding_source, HERE / 'argv_binding_CPU_v351.json',
        HERE / 'argv_derivation_v351.json', HERE / 'GPU_admission_decision_v351.json',
        HERE / 'CPU_job_v350.json', queue / 'receipt.json', queue / 'worker/report.json',
        queue / 'worker/completion.json', CODE / 'inference_adk_qat_mtp_query5_witness.py',
        CODE / 'test_inference_adk_qat_mtp_query5_witness.py',
        HERE.parent / 'query5_range_v346/closed_audit_v347.json',
        HERE.parent / 'query5_range_v346/shortlist_v348.json']
    for arch in ('sm120', 'sm89'):
        spec, job = read(PARENT / f'{arch}_spec_v309.json'), read(PARENT / f'{arch}_job_v309.json')
        assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
        assert all(sha(path) == digest for path, digest in job['source_sha256'].items())
        work = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017') / f'MTP4_M32_query5_{arch}_v351/work'
        assert not work.parent.exists()
        spec.update(work=str(work), container=f'e2b-MTP4-M32-query5-{arch}-v351')
        spec['source_sha256'].update(cpu['source_sha256'])
        spec['source_sha256'].update({str(path): sha(path) for path in added})
        spec_path = HERE / f'{arch}_spec_v351.json'
        write(spec_path, spec)
        job.update(label=f'adk-e2b-qat-MTP4-M32-query5-{arch}-20261019-v351',
            command=[str(ROOT / 'benchmarks/.venv/bin/python'),
                str(CODE / 'inference_adk_qat_mtp_query5_witness.py'), '--spec', str(spec_path), '--output', '{output}'],
            decision=' '.join(decision.values()))
        job['source_sha256'].update({path: digest for path, digest in spec['source_sha256'].items() if Path(path).is_relative_to(ROOT)})
        job['source_sha256'][str(spec_path)] = sha(spec_path)
        validate(job)
        write(HERE / f'{arch}_job_v351.json', job)
        print(json.dumps(dict(prepared=True, label=job['label'], source_pins=len(job['source_sha256']), enqueued=False)))
