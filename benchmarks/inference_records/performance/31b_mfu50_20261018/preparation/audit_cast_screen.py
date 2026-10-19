"""Audit and retain closed native cast-policy probes, including partial failures."""
import json
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT, HERE, sha, save


def audit():
    records = {}; all_closed = True
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    for arch in ('sm120', 'sm89'):
        label = 'adk-31b-cast-screen-'+arch+'-20261018-v3'
        job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label
        receipt_path = job/'receipt.json'
        if not receipt_path.exists():
            all_closed = False; records[arch] = dict(closed=False); continue
        receipt = json.loads(receipt_path.read_text()); manifest = json.loads((job/'job.json').read_text())
        for digest in manifest['source_sha256'].values():
            assert sha(job/'sources'/digest) == digest
        spec_path = HERE/('cast_screen_'+arch+'_spec_v3.json')
        assert sha(spec_path) == manifest['source_sha256'][str(spec_path)]
        spec = json.loads(spec_path.read_text()); work = Path(spec['work'])
        result = dict(closed=True, receipt=receipt, numerical_screen_passed=False, modes={})
        for mode in ('default', 'emulate'):
            folder = work/mode/'results'
            cases_path = folder/'cases.jsonl'
            cases = [json.loads(line) for line in cases_path.read_text().splitlines()] if cases_path.exists() else []
            expected = [(op, fixture, batch) for op in ('gelu', 'residual', 'embedding', 'qkv_local', 'qkv_full') for fixture in ('proxy', 'stress') for batch in (1, 512, 2048)]
            assert [(r['operation'], r['fixture'], r['batch']) for r in cases] == expected[:len(cases)]
            for row in cases:
                assert len(row['outputs']) == dict(gelu=1, residual=2, embedding=1, qkv_local=3, qkv_full=3)[row['operation']]
                assert row['passed'] == all(r['passed'] and r['repeat_exact'] for r in row['outputs'])
                for out in row['outputs']:
                    assert out['passed'] == (out['finite'] and out['interval_violations'] == 0)
                    assert 0 <= out['eager_equal_elements'] <= out['elements']
                assert len(row['scalar_checks']) == 3*len(row['outputs'])
                assert all(0 <= r['absolute_error'] <= r['tolerance'] for r in row['scalar_checks'])
            item = dict(case_count=len(cases), output_checks=sum(len(r['outputs']) for r in cases), all_cases_passed=all(r['passed'] for r in cases),
                        eager_differing_elements=sum(o['elements']-o['eager_equal_elements'] for r in cases for o in r['outputs']),
                        maximum_eager_difference=max((o['eager_max_absolute_difference'] for r in cases for o in r['outputs']), default=None))
            result_path = folder/'result.json'
            if result_path.exists():
                worker = json.loads(result_path.read_text()); assert worker['passed'] and worker['completed_cases'] == len(cases) == 30
                assert worker['CPU_only'] is False and worker['GPU_UUID'] == spec['gpu_uuid']
                assert worker['emulate_precision_casts'] == (mode == 'emulate') and worker['generated_kernels'] > 0
                assert worker['max_reserved_GiB'] <= 12 and worker['fusion_flags']
                assert all(r['enabled'] == (mode == 'default') for r in worker['fusion_flags'])
                # Read only closed compiler files in an unprivileged CPU-only
                # container because native runtime caches may be root-owned.
                code = ('import ast,hashlib,json,pathlib; w=pathlib.Path("/run"); '
                        'r=json.loads((w/"'+mode+'/results/result.json").read_text()); seen=[]\n'
                        'for record in r["fusion_flags"]:\n'
                        ' p=w/"'+mode+'/inductor"/record["source"]; assert hashlib.sha256(p.read_bytes()).hexdigest()==record["sha256"]; '
                        'values=[v.value for d in ast.walk(ast.parse(p.read_text())) if isinstance(d,ast.Dict) for k,v in zip(d.keys,d.values) if isinstance(k,ast.Constant) and k.value=="enable_fp_fusion" and isinstance(v,ast.Constant)]; '
                        'assert values and all(v==record["enabled"] for v in values); seen.append(record["source"])\n'
                        'print(json.dumps(dict(source_files=len(set(seen)),policy_entries=len(seen),verified=True)))')
                command = ['docker', 'run', '--rm', '--read-only', '--network', 'none', '--cpus', '1', '--memory', '128m',
                           '--mount', 'type=bind,src='+str(work)+',dst=/run,readonly', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
                           '--entrypoint', '/usr/bin/python3', spec['image'], '-c', code]
                verified = json.loads(subprocess.check_output(command, text=True))
                item.update(worker=worker, generated_policy_source_verification=verified)
            result['modes'][mode] = item
        result['numerical_screen_passed'] = receipt['exit_code'] == 0 and all(v['case_count'] == 30 and v['all_cases_passed'] and 'worker' in v for v in result['modes'].values())
        if receipt['exit_code'] != 0:
            result['failure_log_tail'] = '\n'.join((job/'log.txt').read_text().splitlines()[-20:])
        destination = HERE.parent/('cast_screen_'+arch+'_v3')
        retain(job, destination/'queue')
        if work.exists():
            retain(work, destination/'run')
        records[arch] = result
    if not all_closed:
        print(json.dumps(dict(closed=False, status={k: v['closed'] for k, v in records.items()}))); return
    report = dict(closed=True, numerical_screen_passed=all(r['numerical_screen_passed'] for r in records.values()), diagnostics=records,
                  model_quality_qualified=False, sustained_50pct_qualified=False, source_sha256={str(Path(__file__).resolve()): sha(Path(__file__).resolve())})
    save(HERE/'cast_screen_closed_audit_v3.json', report)
    print(json.dumps(dict(closed=True, numerical_screen_passed=report['numerical_screen_passed'],
        cases=sum(v['case_count'] for r in records.values() for v in r['modes'].values()))))


if __name__ == '__main__':
    audit()
