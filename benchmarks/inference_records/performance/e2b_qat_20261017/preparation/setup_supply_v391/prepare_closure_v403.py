"""Bind the original whole-window/per-GPU gates to the seeded setup screen."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PREP = HERE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    parent = PREP / 'retain_and_audit_v354.py'
    original = parent.read_text()
    old_monitor = """    monitors = [r for path in run.rglob('compaction_monitor.jsonl') for r in rows(path)
                if begin <= r['monotonic_ns']/1e9 <= end]
"""
    new_monitor = """    all_monitors = [r for path in run.rglob('compaction_monitor.jsonl') for r in rows(path)]
    monitors = [r for r in all_monitors if begin <= r['monotonic_ns']/1e9 <= end]
"""
    extra = """    actual_config = read(run / 'config.json')
    assert actual_config['cpu_threads'] == 26 and actual_config['workspace_setup_slots'] == 16
    assert actual_config['memory_gib'] == 200
    assert all(int(r['cpu_max'].split()[0]) == 26 * int(r['cpu_max'].split()[1]) for r in hosts)
    bootstrap_headers = [json.loads(line) for line in (run / 'fork_server.log').read_text().splitlines()
                         if line.startswith('{') and '"type": "native_pip_seed"' in line]
    assert len(bootstrap_headers) == 1
    assert bootstrap_headers[0]['manifest_sha256'] == prepared_spec['native_pip_seed_manifest_sha256']
    assert bootstrap_headers[0]['path'] == '/native-pip-seed'
    ready = read(run / 'fork_ready.json')
    assert ready['threads'] == 1 and not ready['cuda_initialized'] and ready['capacity'] == 768
    result['native_bootstrap_headers'] = bootstrap_headers
    result['actual_cpu_quota_cores'] = 26
    result['actual_setup_slots'] = 16
"""
    replacements = [
        ("version, kind = '353', 'mtp4_M32_query5_mem200_state14'",
         "version, kind = '402', 'mtp4_M32_seeded_setup16_CPU26'"),
        ("prep = BASE / 'preparation' / 'mtp4_M32_query5_mem200_state14_v353'",
         "prep = BASE / 'preparation' / 'setup_supply_v391'"),
        ("prep / 'job.json'", "prep / 'job_v402.json'"),
        ("'run_spec.json'", "'run_spec_v402.json'"),
        ("'closed_audit.json'", "'closed_audit_v403.json'"),
        ('runs_mtp4_M32_query5_mem200_state14_v353', 'runs_mtp4_M32_seeded_setup16_CPU26_v402'),
        ('retain_and_audit_v355.py', 'retain_and_audit_v404.py'),
        (old_monitor, new_monitor),
        ("    result['query5_startup_policy_headers'] = query5_policies",
         extra + "    result['query5_startup_policy_headers'] = query5_policies"),
    ]
    derived = original
    for before, after in replacements:
        assert before in derived
        derived = derived.replace(before, after)
    inverse = derived
    for before, after in reversed(replacements):
        inverse = inverse.replace(after, before)
    assert inverse == original
    compile(derived, '<seeded-whole-window-audit>', 'exec')
    target = PREP / 'retain_and_audit_v403.py'
    with target.open('x') as stream:
        stream.write(derived)
    per_parent = PREP / 'retain_and_audit_v355.py'
    per_gpu = per_parent.read_text()
    per_gpu = per_gpu.replace("PREP = HERE/'mtp4_M32_query5_mem200_state14_v353'", "PREP = HERE/'setup_supply_v391'")
    per_gpu = per_gpu.replace("PREP/'closed_audit.json'", "PREP/'closed_audit_v403.json'")
    per_gpu = per_gpu.replace('runs_mtp4_M32_query5_mem200_state14_v353', 'runs_mtp4_M32_seeded_setup16_CPU26_v402')
    per_gpu = per_gpu.replace('per_gpu_work_v355.json', 'per_gpu_work_v404.json')
    compile(per_gpu, '<seeded-per-GPU-audit>', 'exec')
    per_target = PREP / 'retain_and_audit_v404.py'
    with per_target.open('x') as stream:
        stream.write(per_gpu)
    proof = dict(passed=True, exact_inverse=True, parent_sha256=sha(parent), derived_sha256=sha(target),
        replacements=replacements, per_gpu_parent_sha256=sha(per_parent), per_gpu_derived_sha256=sha(per_target),
        gates='Preserve120s/480s timing, native MTP4/q5/M32 source guards, work/energy/DRAM/PCIe/retention '
              'and per-GPU conservation. Add actual26CPU quota/setup16/bootstrap identity guards. '
              'Define the inherited missing all_monitors variable without changing measured filtering. '
              'Success audit requires a complete measured GPU run; failures need independent partial retention. '
              'No quality or600s/all-ten-minute promotion.')
    write(HERE / 'closure_derivation_v403.json', proof)
    job = read(PREP / 'mtp4_M32_query5_mem200_state14_v353/closure_job_v354.json')
    gpu = read(HERE / 'job_v402.json')
    job['source_sha256'].update(gpu['source_sha256'])
    added = [Path(__file__), target, per_target, HERE / 'closure_derivation_v403.json', HERE / 'job_v402.json']
    job['source_sha256'].update({str(p): sha(p) for p in added})
    assert all(sha(Path(p)) == h for p, h in job['source_sha256'].items())
    job.update(label='adk-e2b-qat-seeded-setup16-CPU26-closure-CPU-20261019-v403',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_retention_run.py'),
            '--script', str(target), '--output', '{output}'],
        decision='Only after successful complete GPU402 measurement, retain every attempt and '
            'independently rederive original MFU/prefill/generation/power/energy/DRAM/PCIe metrics, '
            'context/task failures, source/native policy guards, actual seeded bootstrap and26CPU '
            'quota, plus exact per-GPU conservation. No GPU successor or quality promotion. '
            'Incomplete GPU attempts require separate failure retention and cannot use this success audit.')
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    from gpu_queue import validate
    validate(job)
    write(HERE / 'closure_job_v403.json', job)
    print(json.dumps(dict(prepared=True, enqueued=False, source_pins=len(job['source_sha256']), exact_inverse=True)))
