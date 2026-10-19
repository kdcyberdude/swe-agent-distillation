"""Derive the unchanged short-screen audit and permanent hardware copy."""
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
ROOT = BASE.parents[3]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


COPY = '''def preserve_hardware_copy(run, manifest, destination):
    allowed = {'performance', 'batch_tuning', 'step_work', 'kernel_profile'}
    for name, expected in manifest.items():
        source = Path(name)
        relative = source.relative_to(run)
        assert relative.parts[0] in allowed and source.resolve() == source
        assert source.is_file() and source.stat().st_size == expected['bytes']
        assert sha(source) == expected['sha256']
    destination.mkdir(parents=True, exist_ok=False)
    copies = {}
    for name, expected in manifest.items():
        target = destination / Path(name).relative_to(run)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
        assert target.stat().st_size == expected['bytes'] and sha(target) == expected['sha256']
        copies[name] = dict(destination=str(target), **expected)
    write(destination / 'manifest.json', copies)
    return copies


'''

PLACEMENT = '''    placement = read(prep / 'proposal.json')
    assert run.parent.parent.resolve() == Path(placement['future_runtime_prepared']).resolve()
    assert run.stat().st_dev == ROOT.stat().st_dev
    assert run.stat().st_dev != Path(placement['immutable_bundle']).stat().st_dev
    assert sha(ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py') == placement['native_disk_guard_source_sha256']
'''

RETENTION = '''    archive = Path(placement['permanent_retention']['raw_metrics_and_traces_after_run']) / run.name
    copies = preserve_hardware_copy(run, hardware, archive)
    assert set(copies) == set(hardware)
    result['permanent_hardware_copy'] = dict(directory=str(archive), files=len(copies),
        manifest_sha256=sha(archive / 'manifest.json'))
    result['scratch_placement'] = dict(runtime=str(run), filesystem_device=run.stat().st_dev,
        permanent_archive=str(archive), archive_device=archive.stat().st_dev,
        disk_guard_source_sha256=placement['native_disk_guard_source_sha256'],
        limitations='Physical storage placement changes I/O timing; no causal bootstrap speedup attribution.')
    write(record / 'permanent_hardware_copy.json', result['permanent_hardware_copy'])
'''


if __name__ == '__main__':
    parent = BASE / 'preparation/retain_and_audit_v403.py'
    original = parent.read_text()
    replacements = [
        ("version, kind = '402', 'mtp4_M32_seeded_setup16_CPU26'",
         "version, kind = '423', 'mtp4_M32_seeded_setup16_CPU26_root_scratch'"),
        ("prep = BASE / 'preparation' / 'setup_supply_v391'",
         "prep = BASE / 'preparation' / 'scratch_placement_v423'"),
        ("prep / 'job_v402.json'", "prep / 'job.json'"),
        ("'run_spec_v402.json'", "'run_spec.json'"),
        ('closed_audit_v403.json', 'closed_audit_v424.json'),
        ('runs_mtp4_M32_seeded_setup16_CPU26_v402', 'runs_mtp4_M32_seeded_setup16_CPU26_root_scratch_v423'),
        ('retain_and_audit_v404.py', 'retain_and_audit_v425.py'),
        ('def audit_run():\n', COPY + 'def audit_run():\n'),
        ("    run = Path(result['run'])\n", "    run = Path(result['run'])\n" + PLACEMENT),
        ("    write(prep/'closed_audit_v424.json', result)", RETENTION + "    write(prep/'closed_audit_v424.json', result)"),
    ]
    derived = original
    for before, after in replacements:
        assert before in derived, before
        derived = derived.replace(before, after)
    inverse = derived
    for before, after in reversed(replacements):
        assert after in inverse, after
        inverse = inverse.replace(after, before)
    assert inverse == original
    compile(derived, '<placement-whole-window-audit>', 'exec')
    assert sum(isinstance(node, ast.FunctionDef) and node.name == 'preserve_hardware_copy'
               for node in ast.parse(derived).body) == 1
    target = BASE / 'preparation/retain_and_audit_v424.py'
    with target.open('x') as stream:
        stream.write(derived)
    per_parent = BASE / 'preparation/retain_and_audit_v404.py'
    per_original = per_parent.read_text()
    per_replacements = [
        ("PREP = HERE/'setup_supply_v391'", "PREP = HERE/'scratch_placement_v423'"),
        ('closed_audit_v403.json', 'closed_audit_v424.json'),
        ('runs_mtp4_M32_seeded_setup16_CPU26_v402', 'runs_mtp4_M32_seeded_setup16_CPU26_root_scratch_v423'),
        ('per_gpu_work_v404.json', 'per_gpu_work_v425.json'),
    ]
    per_gpu = per_original
    for before, after in per_replacements:
        assert before in per_gpu
        per_gpu = per_gpu.replace(before, after)
    per_inverse = per_gpu
    for before, after in reversed(per_replacements):
        per_inverse = per_inverse.replace(after, before)
    assert per_inverse == per_original
    compile(per_gpu, '<placement-per-GPU-audit>', 'exec')
    per_target = BASE / 'preparation/retain_and_audit_v425.py'
    with per_target.open('x') as stream:
        stream.write(per_gpu)
    proof = dict(passed=True, exact_inverse=True, per_gpu_exact_inverse=True,
        parent_sha256=sha(parent), derived_sha256=sha(target), replacements=replacements,
        per_gpu_parent_sha256=sha(per_parent), per_gpu_derived_sha256=sha(per_target),
        per_gpu_replacements=per_replacements,
        scope='All original120s/480s useful-MFU/prefill/generation/power/energy/DRAM/PCIe, native policy, '
              'retention and per-GPU conservation gates remain. Add actual placement/source guards and '
              'byte-verified permanent hardware copy to /alex. No execution, quality or600s promotion.')
    write(HERE / 'closure_derivation_v424.json', proof)
    job = read(BASE / 'preparation/setup_supply_v391/closure_job_v403.json')
    gpu = read(HERE / 'job.json')
    job['source_sha256'].update(gpu['source_sha256'])
    added = [Path(__file__), target, per_target, HERE / 'closure_derivation_v424.json', HERE / 'job.json']
    job['source_sha256'].update({str(p): sha(p) for p in added})
    job.update(label='adk-e2b-qat-root-scratch-closure-CPU-20261019-v424',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_retention_run.py'),
            '--script', str(target), '--output', '{output}'],
        decision='Only after explicitly authorized root placement and a successful complete GPU423 '
            'measurement. Retain every attempt; independently rederive original120s MFU, prefill, '
            'generation, power/energy, DRAM/PCIe, native policies and per-GPU conservation. Verify '
            'actual filesystem placement and copy every hardware-manifest artifact byte-for-byte '
            'to /alex. No deletion, GPU successor, causal speedup, quality or600s promotion. '
            'Incomplete GPU attempts require separate failure retention.')
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    from gpu_queue import validate
    validate(job)
    write(HERE / 'closure_job_v424.json', job)
    print(json.dumps(dict(prepared=True, enqueued=False, source_pins=len(job['source_sha256']), exact_inverse=True)))
