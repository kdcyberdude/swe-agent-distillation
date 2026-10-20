"""Derive strict success and separate invalid-ledger retention before GPU admission."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PREP = HERE/'native_prefill32768_graph640_mem97_wm3_fd_v583'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    transforms = []
    for source_name, target_name in [('retain_and_audit_v502_wm3.py','retain_and_audit_v583.py'),
                                   ('retain_and_audit_v502_wm3_gpu.py','retain_and_audit_v583_gpu.py')]:
        original = (HERE/source_name).read_text(); value = original
        changes = []
        def replace(old, new):
            global value
            count = value.count(old); assert count > 0, old
            value = value.replace(old, new); changes.append((old,new,count))
        replace('native_prefill32768_wm3_fd', 'native_prefill32768_graph640_mem97_wm3_fd')
        replace('502_cache', '583')
        if source_name.endswith('_gpu.py'):
            replace('closed_audit_wm3_v583.json', 'closed_audit_v583.json')
            replace('per_gpu_work_wm3_v583.json', 'per_gpu_work_v583.json')
        else:
            replace('closed_audit_wm3_v583.json', 'closed_audit_v583.json')
            replace('retain_and_audit_v502_wm3_gpu.py', 'retain_and_audit_v583_gpu.py')
            replace('from inference_adk_qat_initial_load_audit import run as offered_load',
                'from inference_adk_qat_initial_load_audit import run as offered_load\n'
                'from inference_adk_native_graph_config import audit as graph_config_audit')
            anchor = "    result['actual_native_token_budget'] = 32768\n"
            addition = """    assert actual_config['gpu_memory_utilization'] == .97
    assert actual_server['gpu_memory_utilization'] == .97
    assert float(command[command.index('--gpu-memory-utilization')+1]) == .97
    memory_headers = [line for line in native.read_text().splitlines()
        if 'CUDA graph memory profiling is enabled' in line]
    assert len(memory_headers) == 6 and all('--gpu-memory-utilization=0.9700' in line for line in memory_headers)
    result['actual_memory_fraction'] = .97
    result['native_graph_memory_profiling_headers'] = memory_headers
    preparation = read(prep/'CPU_preparation.json')
    assert preparation['configuration_exact_inverse']
    result['actual_native_graph_config'] = graph_config_audit(
        preparation['compilation_config'], flags, command, native.read_text())
"""
            replace(anchor, addition+anchor)
        inverse = value
        for old,new,count in reversed(changes):
            assert inverse.count(new) == count, new
            inverse = inverse.replace(new, old)
        assert inverse == original
        ast.parse(value)
        with (HERE/target_name).open('x') as stream: stream.write(value)
        transforms.append(dict(source=str(HERE/source_name), source_sha256=sha(HERE/source_name),
            target=str(HERE/target_name), target_sha256=sha(HERE/target_name),
            exact_source_inverse=True, changes=changes))
    positive = (HERE/'retain_and_audit_v583.py').read_text()
    rejection = positive
    edits = [
        ("assert fresh == measurement['step_work'] and fresh['valid']",
         "assert fresh == measurement['step_work'] and not fresh['valid'] and fresh['invalid_requests'] > 0"),
        ("valid_short_screen=not context_failures and not task_errors,", "valid_short_screen=False,"),
        ("    assert not any(campaign_preemptions.values())\n", ""),
        ("    write(prep/'closed_audit_v583.json', result)\n"
         "    runpy.run_path(str(BASE/'preparation/retain_and_audit_v583_gpu.py'), run_name='__main__')",
         "    result.update(qualification_rejected=True, ledger_valid=False, qualified_MFU_pct=None,\n"
         "        original_positive_audit_sha256=sha(BASE/'preparation/retain_and_audit_v583.py'),\n"
         "        scope='Invalid native work ledger retained without credit or positive per-GPU promotion.')\n"
         "    write(prep/'closed_rejection_v583.json', result)")]
    for old,new in edits:
        assert rejection.count(old) == 1, old
        rejection = rejection.replace(old,new)
    inverse = rejection
    for old,new in reversed(edits):
        if not new:
            # Reinsert the single campaign-preemption assertion at its original anchor.
            anchor = "    result['campaign_preemptions_by_rank'] = campaign_preemptions\n"
            assert inverse.count(anchor) == 1
            inverse = inverse.replace(anchor, anchor+old)
        else:
            assert inverse.count(new) == 1
            inverse = inverse.replace(new,old)
    assert inverse == positive
    ast.parse(rejection)
    with (HERE/'retain_and_audit_v583_rejection.py').open('x') as stream: stream.write(rejection)
    write(PREP/'closure_derivation.json', dict(passed=True, positive_exact_inverse=transforms,
        rejection_exact_inverse=True, rejection_requires_original_invalid_ledger=True,
        positive_zero_campaign_preemption_context_task_guards_preserved=True,
        no_numerical_quality_or_work_tolerance_change=True))
    gpu_job = json.loads((PREP/'job.json').read_text())
    prior = HERE/'native_prefill32768_wm3_fd_v502_cache/closure_job.json'
    old_job = json.loads(prior.read_text())
    sources = [Path(__file__), prior, PREP/'job.json', PREP/'closure_derivation.json',
        HERE/'retain_and_audit_v583.py', HERE/'retain_and_audit_v583_gpu.py',
        HERE/'retain_and_audit_v583_rejection.py',
        ROOT/'benchmarks/training_perf/inference_adk_native_graph_config.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_native_graph_config.py']
    sources = {**old_job['source_sha256'], **gpu_job['source_sha256'], **{str(p):sha(p) for p in sources}}
    for suffix, script in [('closure','retain_and_audit_v583.py'), ('rejection','retain_and_audit_v583_rejection.py')]:
        job = deepcopy(old_job)
        job.update(label=f'adk-e2b-qat-CG640-mem97-wm3-{suffix}-CPU-20261020-v583',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),
                str(ROOT/'benchmarks/training_perf/inference_adk_qat_retention_run.py'),
                '--script', str(HERE/script), '--output','{output}'],
            source_sha256=sources,
            decision=('CPU2/8GiB/300s after terminal GPU583 only. Original strict success gates '
                'plus actual97memory/graph640/nativewatermark checks and per-GPU conservation; '
                'separate invalid-ledger path requires original rejection and cannot qualify '
                'MFU or execute the positive per-GPU helper. Retain all attempts/failures. '
                'No GPU, quality tolerance, arithmetic or ledger repair.'))
        write(PREP/f'{suffix}_job.json', job)
    print(json.dumps(dict(passed=True, source_pins=len(sources), GPU_or_CPU_enqueued=False)))
