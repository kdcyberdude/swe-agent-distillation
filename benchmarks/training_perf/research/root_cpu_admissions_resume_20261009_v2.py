"""Root admission of the retained journal and one-rank collective CPU screens."""
from datetime import datetime, timezone
from pathlib import Path
import json
import resource
from root_ready_admissions_resume_20261009_v1 import H, sha, read, link, write

resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
jobs = []
for stem, prep_suffix, mf_suffix, ap_suffix, out_suffix in (
    ('grpo31-ACTING-observer-profile-CPU-journal-screen-', 'ready-preparation-v1.json',
     'ready-manifest-v1.json', 'admitted-plan-v1.json', 'manifest-admitted-v1.json'),
    ('sft31-record-param-comms-resume-20261009-', 'preparation-v1.json',
     'manifest-v1.json', 'admitted-plan-v1.json', 'manifest-admitted-v1.json'),
):
    prep_path, held_mf = H / (stem + prep_suffix), H / (stem + mf_suffix)
    prep, mf = read(prep_path), read(held_mf)
    assert prep['default_off'] and mf['default_off'] and not mf['dispatch_allowed']
    for path, digest in prep['source_sha256'].items():
        assert Path(path).stat().st_size < 64 * 2**20 and sha(path) == digest, path
    review = H / (stem + 'root-review-v1.json')
    write(review, {'reviewed_UTC': datetime.now(timezone.utc).isoformat(),
                   'preparation': link(prep_path), 'held_manifest': link(held_mf),
                   'decision': mf['decision'], 'source_reviewed': True,
                   'GPU_dispatch': False, 'performance_quality_hardware_limit_promotion': False})
    plan = {**prep, 'default_off': False, 'root_source_admission': link(review)}
    flag = 'dispatch_admitted' if 'dispatch_admitted' in plan else 'dispatch_allowed'
    plan[flag] = True
    pins = {**prep['source_sha256'], str(prep_path): sha(prep_path), str(review): sha(review)}
    if 'actual' in prep:
        scalar_prep = read(H / 'sft31-complete-update-bottleneck-resume-20261009-preparation-v1.json')
        jp = Path(scalar_prep['rank_jobs'][0]) / 'job.json'
        job = read(jp)
        plan['actual'] = {'result': link(scalar_prep['rank_results'][0]), 'job': link(jp),
                         'receipt': link(jp.with_name('receipt.json')),
                         'producer_AP': link(job['command'][job['command'].index('--plan') + 1])}
        for value in plan['actual'].values():
            pins[value['path']] = value['sha256']
    plan['source_sha256'] = pins
    ap = H / (stem + ap_suffix)
    write(ap, plan)
    mf.update(default_off=False, dispatch_allowed=True,
              source_sha256={**pins, str(ap): sha(ap)})
    if 'root_authorized_once' in mf:
        mf['root_authorized_once'] = True
    if 'hold_reason' in mf:
        mf['hold_reason'] = None
    assert mf['kind'] == 'cpu' and mf['gpus'] == []
    out = H / (stem + out_suffix)
    write(out, mf)
    jobs.append({'admitted_plan': link(ap), 'manifest': link(out), 'pins': len(pins)})
write(H / 'root-CPU-admissions-resume-20261009-result-v2.json', {'jobs': jobs})
print(json.dumps(jobs))
