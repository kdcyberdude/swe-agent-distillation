"""Prepare the conditional closed V291 audit by literal source substitutions."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREP = HERE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    derivations = []
    for original, target, changes in (
        ('retain_and_audit_v285.py','retain_and_audit_v292.py',[
            ("version, kind = '281', 'mtp4_uni'", "version, kind = '291', 'mtp4_mem95_uni'"),
            ("'mtp4_uni_w480_m120_v281'", "'mtp4_mem95_uni_w480_m120_v291'"),
            ("retain_and_audit_v286.py", "retain_and_audit_v293.py"),
        ]),
        ('retain_and_audit_v286.py','retain_and_audit_v293.py',[
            ('V281 MTP4 ledger', 'V291 MTP4 ledger'),
            ("'mtp4_uni_w480_m120_v281'", "'mtp4_mem95_uni_w480_m120_v291'"),
            ("'runs_mtp4_uni_v281'", "'runs_mtp4_mem95_uni_v291'"),
            ("'per_gpu_work_v286.json'", "'per_gpu_work_v293.json'"),
        ]),
    ):
        source, output = PREP/original, PREP/target
        body = source.read_text()
        for before, after in changes:
            assert body.count(before) == 1, before
            body = body.replace(before,after)
        ast.parse(body)
        with output.open('x') as stream:
            stream.write(body)
        derivations.append(dict(source=str(source),source_sha256=sha(source),
            derived=str(output),derived_sha256=sha(output),replacements=changes))
    proof = HERE/'audit_derivation_v292.json'
    with proof.open('x') as stream:
        stream.write(json.dumps(dict(derivations=derivations,
            scope='Literal cohort/path substitutions only. Original source/hardware checks, valid-ledger requirement, canonical work/boundary arithmetic, full attempt retention, native counters and independent per-GPU conservation remain unchanged. Source-only; do not enqueue unless V291 is successfully terminal with a valid real480warm/120s window.'),indent=2)+'\n')
    recipe = json.loads((PREP/'mtp4_uni_w480_m120_v281/closure_job_v285.json').read_text())
    assert all(sha(Path(p)) == digest for p,digest in recipe['source_sha256'].items())
    recipe.update(label='adk-e2b-qat-MTP4-mem95-ADK-closed-audit-CPU-20261018-v292',
        decision='Conditional successor only. Enqueue after V291 is successfully terminal with a real480warm/120s measurement and a VALID original ledger. Preserve all sources/hardware/attempts and independently conserve per-GPU totals. Original arithmetic and gates unchanged.1CPU/4GiB/900s; no GPU/inference or task-quality/causal/600s/all-ten-minute/>50% promotion. On any failure or invalid ledger, retain that outcome instead of running this success audit.')
    script = PREP/'retain_and_audit_v292.py'
    recipe['command'][recipe['command'].index('--script')+1] = str(script)
    added = [Path(__file__),script,PREP/'retain_and_audit_v293.py',proof,
        *[HERE/name for name in ('job.json','run_spec.json','pre_admission_CPU.json','capacity_evidence_CPU.json')]]
    recipe['source_sha256'].update({str(p):sha(p) for p in added})
    with (HERE/'closure_job_v292.json').open('x') as stream:
        stream.write(json.dumps(recipe,indent=2)+'\n')
    print(json.dumps(dict(label=recipe['label'],source_pins=len(recipe['source_sha256']),
        source_only=True,enqueued=False)))
