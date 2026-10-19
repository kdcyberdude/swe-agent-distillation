"""Correct only the source of serving stdout in the retained failed CPU320 audit."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
ROOT=HERE.parents[5]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    retained=HERE.parents[1]/'runs_MTP4_M32_profile_CPU_v320/retention_v324.json'
    failure=read(retained)
    assert failure['retention_passed'] and failure['original_receipt']['exit_code']==1
    original=PREP/'retain_and_audit_v320.py'
    source=original.read_text()
    start=source.index("    native = record / 'vllm_native.log'\n")
    end=source.index('    policies = []\n',start)
    old=source[start:end]
    new="""    native = run/'nsys_capture/native.log'
    assert sha(native)==read(prep/'native_log_input_v326.json')['native_log_sha256']
"""
    derived=source[:start]+new+source[end:]
    assert derived.replace(new,old)==source
    ast.parse(derived)
    target=PREP/'retain_and_audit_v326.py'
    with target.open('x') as stream:
        stream.write(derived)
    job=read(HERE/'job.json')
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job['label']
    run=Path(read(queue/'worker/campaign_location.json')['directory'])
    native=run/'nsys_capture/native.log'
    headers=[json.loads(line[line.index('{'):]) for line in native.read_text().splitlines()
        if 'native_prefill_reuse_policy' in line]
    assert len(headers)==6 and len({p['pid'] for p in headers})==6
    expected=read(HERE/'run_spec.json')['prepared_sources_sha256']['inference_adk_qat_prefill_worker.py']
    assert all(row['source_sha256']==expected for row in headers)
    proof=HERE/'native_log_input_v326.json'
    write(proof,dict(original_audit=str(original),original_audit_sha256=sha(original),
        corrected_audit=str(target),corrected_audit_sha256=sha(target),
        native_log=str(native),native_log_sha256=sha(native),native_log_bytes=native.stat().st_size,
        actual_source_matching_policy_headers=headers,failed_CPU_retention=str(retained),
        failed_CPU_retention_sha256=sha(retained),
        scope='CPU320 read the Nsight launcher stdout, which has zero M32 headers. Actual serving '
            'stdout is nsys_capture/native.log and contains six distinct source-matching M32 headers. '
            'Change only this log input and bind its original SHA; all six-worker policy guards, '
            'source/hardware/native counters, trace-clock joins, arithmetic, failure retention and '
            'per-GPU conservation remain unchanged. Preserve CPU320 failure and partial outputs.'))
    recipe=read(HERE/'closure_job_v320.json')
    recipe.update(label='adk-e2b-qat-MTP4-M32-nsys5-closure-CPU-20261019-v326',
        decision='Complete the retained failed CPU320 audit using the actual source-matching Nsight '
            'serving log; same six-worker and numerical/accounting/trace guards. Original failure '
            'retained.1CPU/4GiB/900s, no new GPU run or promotion.')
    recipe['command'][recipe['command'].index('--script')+1]=str(target)
    recipe['source_sha256'].update({str(p):sha(p) for p in (Path(__file__),target,proof,retained)})
    write(HERE/'closure_job_v326.json',recipe)
    print(json.dumps(dict(label=recipe['label'],source_pins=len(recipe['source_sha256']),actual_policy_headers=len(headers))))
