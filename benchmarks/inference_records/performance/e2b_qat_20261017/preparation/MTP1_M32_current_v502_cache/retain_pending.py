"""Preserve both terminal model attempts while their independent audit is queued."""
import hashlib
import importlib.util
import json
from pathlib import Path

PREP=Path(__file__).resolve().parent
BASE=PREP.parents[1]


if __name__=='__main__':
    target=PREP/'pending_model_retention.json'
    assert not target.exists()
    source=PREP.parent/'close_MTP1_M32_v502_cache.py'
    spec=importlib.util.spec_from_file_location('retain_pending_MTP1',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    retained=[module.retain(arch) for arch in ('sm120','sm89')]
    rows=[]
    for saved in retained:
        files=[]
        for path in sorted(saved['record'].rglob('*')):
            if not path.is_file():continue
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            files.append(dict(path=str(path.relative_to(saved['record'])),bytes=path.stat().st_size,sha256=digest))
        report=dict(architecture=saved['architecture'],record=str(saved['record']),
            original_receipt=saved['receipt'],files=files,raw_preallocated_ledgers=saved['raw_ledgers'],
            verdict_assessed=False)
        (saved['record']/'pending_retention_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
        rows.append(dict(architecture=saved['architecture'],files=len(files),bytes=sum(p['bytes'] for p in files),
            receipt=saved['receipt'],record=str(saved['record'])))
    result=dict(retained=True,architectures=rows,independent_model_audit_pending=True,
        task_accuracy_qualified=False,useful_MFU_qualified=False,serving_trial_admitted=False,
        retained_with_original_closure_copy_and_source_checks=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Both completed/partial native-one-draft attempts, source snapshots, response/active-ledger bytes and logs '
              'preserved before the queued independent verdict. Raw preallocated ledgers remain on Alex. '
              'The later closure reuses exact matching files and still performs every original comparison and reconciliation.')
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(retained=True,archives=rows,independent_model_audit_pending=True)))
