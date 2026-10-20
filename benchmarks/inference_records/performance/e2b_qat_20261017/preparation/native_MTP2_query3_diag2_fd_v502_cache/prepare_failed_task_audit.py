"""Prepare a non-promoting forensic branch before observing this screen's result."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[6]
BASE = Path(__file__).resolve().parents[2]
PREP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from gpu_queue import validate


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    source = BASE/'preparation/retain_and_audit_v502_q3diag2.py'
    target = BASE/'preparation/retain_and_audit_v502_q3diag2_failed_tasks.py'
    helper = BASE/'preparation/prepare_native_MTP2_current_v502_cache.py'
    spec = importlib.util.spec_from_file_location('MTP2_derivation', helper)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    edits = [('import runpy\n', ''),
        ('        valid_short_screen=not context_failures and not task_errors,',
         '        valid_short_screen=False, performance_qualified=False,'),
        ("    assert not result['full_campaign_context_failures'] and not result['metrics']['campaign_task_errors']\n",
         "    assert not result['full_campaign_context_failures']\n    assert result['metrics']['campaign_task_errors']\n"),
        ("    runpy.run_path(str(BASE/'preparation/retain_and_audit_v502_q3diag2_gpu.py'), run_name='__main__')\n", '')]
    derivation = module.derive(source, target, edits)
    path = PREP/'failed_task_closure_derivation.json'
    with path.open('x') as stream:
        stream.write(json.dumps(dict(exact_source_inverse=derivation,
            original_native_source_hardware_context_preemption_APC_and_retention_guards_preserved=True,
            requires_actual_campaign_task_failure=True,valid_short_screen_always_false=True,
            positive_per_GPU_helper_forbidden=True,prospective_before_result=True),indent=2)+'\n')
    job = deepcopy(json.loads((PREP/'closure_job.json').read_text()))
    job.update(label='adk-e2b-qat-MTP2-q3-diagnostic2-failed-tasks-CPU-20261020-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),
            str(ROOT/'benchmarks/training_perf/inference_adk_qat_retention_run.py'),
            '--script',str(target),'--output','{output}'],
        decision='Forensic branch only after a terminal query3 diagnostic with actual campaign task failures. '
            'Require original native-work/source/hardware/context/zero-preemption/APC checks and preserve every attempt. '
            'Force valid_short_screen/performance_qualified false and never invoke the positive per-GPU helper. '
            'This does not promote quality, token equality, MFU or speed. CPU2/8GiB/300s.')
    job['source_sha256'].update({str(p):sha(p) for p in (Path(__file__), target, path)})
    validate(job)
    with (PREP/'failed_tasks_job.json').open('x') as stream:
        stream.write(json.dumps(job,indent=2)+'\n')
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),GPU_work_unchanged=True)))


if __name__=='__main__':
    main()
