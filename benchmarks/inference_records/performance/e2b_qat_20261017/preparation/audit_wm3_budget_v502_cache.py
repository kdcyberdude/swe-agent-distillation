"""Apply the unchanged, previously tested admitted-token identity to the closed WM3 run."""
import ast
import hashlib
import json
from pathlib import Path
import resource
import signal
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parent
PREP = BASE/'native_prefill32768_wm3_fd_v502_cache'
OUTPUT = BASE/'native_budget_wm3_v502_cache'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_scheduled_budget_readout import scheduled_tokens
from inference_adk_query_mix_readout import union


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    signal.alarm(60)
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    original = read(BASE/'scheduled_budget_v502_cache/plan.json')
    code = ROOT/'benchmarks/training_perf'
    reused = [code/name for name in ('inference_adk_scheduled_budget_readout.py',
        'test_inference_adk_scheduled_budget_readout.py','inference_adk_query_mix_readout.py',
        'test_inference_adk_qat_spec_scheduler.py','inference_adk_qat_spec_scheduler.py','inference_adk_flops.py')]
    for path in reused:
        assert sha(path)==original['input_sha256'][str(path)]
    regression = BASE.parent/'runs_snapshot_cache_budget_CPU_v502_v2'
    retained = read(regression/'retention_manifest.json')
    assert retained['receipt']['exit_code']==0 and not retained['receipt']['timed_out']
    log = next(row for row in retained['files'] if row['path']=='worker/results/CPU_tests.log')
    assert sha(regression/log['path'])==log['sha256']
    assert '12 passed' in (regression/log['path']).read_text()
    committed = PREP/'prepared_sources/inference_adk_qat_spec_scheduler.py'
    mtp = PREP/'prepared_sources/inference_adk_qat_mtp_scheduler.py'
    assert sha(committed)==sha(original['committed_source'])
    assert sha(mtp)==sha(original['mtp_source'])
    for node in ast.parse(mtp.read_text()).body:
        if isinstance(node,ast.ClassDef):
            assert not any(isinstance(item,ast.FunctionDef) and item.name in
                ('_update_after_schedule','update_from_output') for item in node.body)
    closed = read(PREP/'closed_audit_wm3_v502_cache.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    reference = read(PREP/'per_gpu_work_wm3_v502_cache.json')
    assert reference['passed']
    run = Path(closed['run'])
    window = read(run/'performance/window.json')
    lo,hi = window['start_monotonic']*1e9,window['end_monotonic']*1e9
    ranks = []
    for native in reference['per_gpu']:
        assert sha(native['source'])==native['sha256']
        groups = {name:dict(steps=0,useful_matrix_flops=0,useful_queries=0,admitted_tokens=0,
            uncredited_scheduled_tokens=0,prefill_tokens=0,sampled_tokens=0,intervals=[])
            for name in ('at_cap','below_cap')}
        lower = upper = 0
        headers = 0
        with Path(native['source']).open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['type']=='metadata':
                    assert row['committed_position_source_sha256']==sha(committed)
                    assert row['source_sha256']==sha(mtp)
                    headers += 1
                    continue
                left,right = row['start_ns'],row['end_ns']
                assert left<=right
                if left>=hi or right<=lo:
                    continue
                assert not row['invalid_requests']
                upper += row['useful_matrix_flops']
                if not lo<=left<=right<=hi:
                    continue
                lower += row['useful_matrix_flops']
                admitted = scheduled_tokens(row,32768)
                group = groups['at_cap' if admitted==32768 else 'below_cap']
                group['steps'] += 1
                group['useful_matrix_flops'] += row['useful_matrix_flops']
                group['useful_queries'] += row['queries']
                group['admitted_tokens'] += admitted
                group['uncredited_scheduled_tokens'] += row['non_useful_scheduled_queries']
                group['prefill_tokens'] += row['uncached_prefill_tokens']
                group['sampled_tokens'] += row['sampled_tokens']
                group['intervals'].append((left,right))
        assert headers==1 and (lower,upper)==(native['lower_flops'],native['upper_flops'])
        assert sum(group['steps'] for group in groups.values())==native['fully_contained_steps']
        assert sum(group['prefill_tokens'] for group in groups.values())==native['uncached_prefill_tokens']
        assert sum(group['sampled_tokens'] for group in groups.values())==native['sampled_tokens']
        for group in groups.values():
            assert group['admitted_tokens']==group['useful_queries']+group['uncredited_scheduled_tokens']
            group['CPU_interval_union_seconds'] = union(group.pop('intervals'))
            group['fraction_of_useful_flops'] = group['useful_matrix_flops']/lower
        ranks.append(dict(rank=native['rank'],groups=groups,lower_flops=lower,upper_flops=upper,
            at_cap_fraction_of_CPU_interval_unions=groups['at_cap']['CPU_interval_union_seconds']/
                sum(group['CPU_interval_union_seconds'] for group in groups.values())))
    fraction = sum(row['groups']['at_cap']['useful_matrix_flops'] for row in ranks)/sum(row['lower_flops'] for row in ranks)
    report = dict(passed=True,ceiling=32768,run=str(run),per_gpu=ranks,
        aggregate_fraction_of_useful_flops_in_cap_bound_steps=fraction,
        useful_work_and_rates_conserved=True,existing_12_regressions_reused_without_rerun=True,
        regression_log_sha256=log['sha256'],regression_archive=str(regression),
        source_sha256={str(path):sha(path) for path in [Path(__file__),*reused,committed,mtp]},
        per_gpu_audit_sha256=sha(PREP/'per_gpu_work_wm3_v502_cache.json'),
        scope='Same frozen native admitted-token identity and prior twelve byte-verified CPU regressions; '
              'new current-run data/conservation audit only. Every cap/below-cap group preserves the '
              'original useful FLOPs, prefill and sampled output. Uncredited scheduled slots earn no MFU '
              'and are not measured executed work. CPU intervals are overlapping host observations, '
              'not additive GPU phase time or removable-time bounds. No larger-budget speedup, native '
              'memory-capacity, quality or sustained-MFU promotion; no GPU admission.')
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'scheduled_budget.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,aggregate_cap_flop_fraction=fraction,
        per_gpu=[dict(rank=row['rank'],cap_steps=row['groups']['at_cap']['steps'],
            cap_flop_fraction=row['groups']['at_cap']['fraction_of_useful_flops'],
            cap_CPU_union_fraction=row['at_cap_fraction_of_CPU_interval_unions']) for row in ranks]),indent=2))
