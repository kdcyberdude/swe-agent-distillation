"""Immutable V2 queue-parent fix preparation; no current AP freshness required."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = 'grpo31-astra-resident-vjp-root-handoff-resume-20261011-'


def main():
    controller_path = HERE / (P+'controller-v2.py')
    spec = importlib.util.spec_from_file_location('_controller_v2_prep', controller_path)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    reader = controller.Reader()
    old_path = HERE / (P+'preparation-v1.json')
    old = json.loads(reader.read(old_path))
    old_ref = reader.pins[-1]
    report = copy.deepcopy(old)
    old_controller = str(HERE / (P+'controller-v1.py'))
    old_sha = report['source_sha256'].pop(old_controller)
    if hashlib.sha256(reader.read(old_controller)).hexdigest() != old_sha:
        raise ValueError('Frozen V1 controller changed')
    controller_sha = hashlib.sha256(reader.read(controller_path)).hexdigest()
    report['source_sha256'][str(controller_path)] = controller_sha
    queue = report['queue_manifest_template']
    queue['source_sha256'] = dict(report['source_sha256'])
    queue['label'] = 'grpo31_resident_vjp_synthetic_root_controller_resume_20261011_v2'
    queue['command'][1] = str(controller_path)
    # Check all static sources, without loading providers or actual AP/leases.
    for path, expected in report['source_sha256'].items():
        if hashlib.sha256(reader.read(path)).hexdigest() != expected:
            raise ValueError('Frozen source changed: '+path)
    report.update(schema='grpo31_resident_vjp_root_controller_preparation_v2',
        previous_preparation=old_ref, root_AP_schema='grpo31_resident_vjp_controller_root_delegation_v2',
        root_AP_fields=old['root_AP_fields']+['queue_job_directory'],
        output_ancestry='Exact existing canonical AP queue_job_directory / worker / resident-vjp; create only missing worker parent, then create-only result directory',
        AP_freshness='Issue actual AP immediately before dispatch; static preparation has no issue/expiry timestamp. Runtime existing <=600s AP bound is unchanged.',
        change_scope='Only V2 schema/job ancestry validation and creation of the immediate queue worker output parent; identity/owner/permit/lifecycle/limits unchanged',
        measured_source_metadata_bytes=reader.total, source_reads=reader.pins)
    controller.write(HERE/(P+'preparation-v2.json'), report)
    print(json.dumps({'status':report['status'],'source_bytes_read':reader.total,'controller_sha256':controller_sha,
                      'actual_AP_or_permit_issued':False,'dispatch_admitted':False}))


if __name__ == '__main__':
    main()
