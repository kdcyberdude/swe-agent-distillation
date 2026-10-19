"""Reuse the completed ledger, source, trace-clock and kernel-inventory auditors."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
ROOT=HERE.parents[5]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    original=(PREP/'retain_and_audit_v262.py').read_text()
    begin=original.index('    from inference_adk_qat_nsys_gaps import readout\n')
    end=original.index('    result.update(hardware_artifacts_verified=',begin)
    profile=original[begin:end]
    old_monitors="""    monitors = [r for path in run.rglob('compaction_monitor.jsonl') for r in rows(path)
                if begin <= r['monotonic_ns']/1e9 <= end]"""
    new_monitors="""    all_monitors = [dict(r,source_file=str(path)) for path in run.rglob('compaction_monitor.jsonl') for r in rows(path)]
    monitors = [r for r in all_monitors if begin <= r['monotonic_ns']/1e9 <= end]"""
    plans=[('retain_and_audit_v313.py','retain_and_audit_v320.py',[
        ("version, kind = '312', 'mtp4_M32_mem95_state15'","version, kind = '319', 'mtp4_M32_nsys'"),
        ("'mtp4_M32_mem95_state15_v312'","'mtp4_M32_nsys_v319'"),
        ('retain_and_audit_v314.py','retain_and_audit_v321.py'),
        ("RECORD=BASE/'runs_mtp4_M32_mem95_state15_v312'","RECORD=BASE/'runs_mtp4_M32_nsys_v319'"),
        (old_monitors,new_monitors),
        ('    result.update(hardware_artifacts_verified=',profile+'    result.update(hardware_artifacts_verified='),
        ('        measured_context_failures=context_failures,',
         "        measured_context_failures=context_failures,\n        full_campaign_context_failures=[r for r in all_monitors if r['type']=='context_failure'],"),
        ("    write(prep/'closed_audit.json', result)","    write(prep/'closed_audit.json', result)"),
        ("run_name='__main__')\n    print(json.dumps", "run_name='__main__')\n    runpy.run_path(str(BASE/'preparation/retain_and_audit_v322.py'), run_name='__main__')\n    print(json.dumps"),
        ("limitation='Short120s dynamic-trajectory screen after480s warmup. First-offered coverage does not prove continuous supply. No task accuracy or equivalent-work speedup claim; no600s/all-ten-minute qualification.'",
         "limitation='Profiled120s dynamic-trajectory diagnostic after480s warmup. Actual5s capture and aligned clocks are authoritative. Full campaign context failures remain retained. No causal speedup, task accuracy or600s/all-ten-minute qualification.'"),
    ]),('retain_and_audit_v314.py','retain_and_audit_v321.py',[
        ('V312 joint MTP4/M32 ledger','V319 profiled MTP4/M32 ledger'),
        ("'mtp4_M32_mem95_state15_v312'","'mtp4_M32_nsys_v319'"),
        ("'runs_mtp4_M32_mem95_state15_v312'","'runs_mtp4_M32_nsys_v319'"),
        ("'per_gpu_work_v314.json'","'per_gpu_work_v321.json'"),
    ]),('retain_and_audit_v266.py','retain_and_audit_v322.py',[
        ('independently closed V261','independently closed V319'),
        ("'preparation/mtp_uni_nsys_v261'","'preparation/mtp4_M32_nsys_v319'"),
        ("'runs_mtp_uni_nsys_v261'","'runs_mtp4_M32_nsys_v319'"),
        ("'nsys_kernel_inventory_v266.json'","'nsys_kernel_inventory_v322.json'"),
    ])]
    derivations=[]
    for name,target,changes in plans:
        source=PREP/name
        body=source.read_text()
        for before,after in changes:
            assert body.count(before)==1,before
            body=body.replace(before,after)
        ast.parse(body)
        assert 'runs_mtp4_M32_mem95_state15_v312' not in body and 'runs_mtp_uni_nsys_v261' not in body
        with (PREP/target).open('x') as stream:
            stream.write(body)
        derivations.append(dict(source=str(source),source_sha256=sha(source),
            derived=str(PREP/target),derived_sha256=sha(PREP/target),replacements=changes))
    proof=HERE/'audit_derivation_v320.json'
    write(proof,dict(derivations=derivations,profile_reader_source=str(PREP/'retain_and_audit_v262.py'),
        profile_reader_source_sha256=sha(PREP/'retain_and_audit_v262.py'),
        scope='Reuse successful V313 ledger/M32/source/native-counter/retention gates, V262 corrected '
            'capture interval/clock/launch joins, V314 per-GPU conservation and V266 named-kernel inventory. '
            'Only cohort paths and output names change; add full-campaign context failures to the report. '
            'No GPU, new inference, numerical tolerance change or repeated successful test suite.'))
    recipe=json.loads((PREP/'mtp4_M32_mem95_state15_v312/closure_job_v313.json').read_text())
    recipe.update(label='adk-e2b-qat-MTP4-M32-nsys5-closure-CPU-20261019-v320',
        decision='Run one combined closure only after terminal successful V319 with actual480warm/120observe '
            'and original valid ledger. Preserve all failures and attempts, check actual capture-clock joins, '
            'six M32/native-MTP guards, hardware/source hashes and per-GPU conservation, then inventory '
            'same-capture kernels and graphs.1CPU/4GiB/900s; no GPU or quality/performance promotion.')
    recipe['command'][recipe['command'].index('--script')+1]=str(PREP/'retain_and_audit_v320.py')
    added=[Path(__file__),proof,*[PREP/name for name in ('retain_and_audit_v320.py',
        'retain_and_audit_v321.py','retain_and_audit_v322.py','retain_and_audit_v262.py','retain_and_audit_v266.py')],
        *[HERE/name for name in ('job.json','run_spec.json','prepare.py','admission_decision.json',
            'pre_admission_CPU.json','compaction_state_initial.json')],
        *[ROOT/'benchmarks/training_perf'/name for name in ('inference_adk_qat_nsys_gaps.py',
            'inference_adk_qat_launch_gaps.py','inference_adk_qat_profile_readout.py')]]
    recipe['source_sha256'].update({str(p):sha(p) for p in added})
    write(HERE/'closure_job_v320.json',recipe)
    print(json.dumps(dict(label=recipe['label'],source_pins=len(recipe['source_sha256']),enqueued=False)))
