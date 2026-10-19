"""Resolve the fraction ambiguity with the native six-engine aggregate constraint."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

PREP=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    reports=['source_capture.json','aggregation_source_capture.json','pool_construction_source_capture.json']
    sources={}
    for report in reports:
        capture=read(PREP/report)
        for name,row in capture['sources'].items():
            assert sha(PREP/name)==row['sha256'];sources[name]=(PREP/name).read_text()
    trees={name:ast.parse(source) for name,source in sources.items()}
    apply=next(n for n in ast.walk(trees['core_client.py']) if isinstance(n,ast.FunctionDef) and n.name=='_apply_ready_response')
    expected=['num_gpu_blocks = vllm_config.cache_config.num_gpu_blocks or 0',
        'num_gpu_blocks += response.num_gpu_blocks',
        'vllm_config.cache_config.num_gpu_blocks = num_gpu_blocks']
    nodes=[n for n in apply.body if ast.unparse(n) in expected]
    assert [ast.unparse(n) for n in nodes]==expected
    aggregation=compile(ast.Module(body=nodes,type_ignores=[]),'<native-DP-aggregation>','exec')
    assert any(isinstance(n,ast.Assign) and ast.unparse(n)==
        'vllm_config.cache_config.num_gpu_blocks = scheduler_kv_cache_config.num_blocks'
        for n in ast.walk(trees['core.py']))
    pool_calls=[n for n in ast.walk(trees['kv_cache_coordinator.py']) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='BlockPool']
    assert len(pool_calls)==1
    assert next(ast.unparse(k.value) for k in pool_calls[0].keywords if k.arg=='num_gpu_blocks')=='kv_cache_config.num_blocks'
    scheduler_calls=[n for n in ast.walk(trees['scheduler.py']) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='KVCacheManager']
    assert len(scheduler_calls)==1
    assert next(ast.unparse(k.value) for k in scheduler_calls[0].keywords if k.arg=='kv_cache_config')=='kv_cache_config'
    assert sys.float_info.mant_dig==53
    # For division/subtraction on values in[0,1], abs rounding error <=2^-52.
    # Distinct reduced fractions with denominators<=1e6 differ by at least1e-12.
    assert 2*2**-52 < 1/1000000**2
    initial=read(PREP/'pool_readout.json');cohorts=[]
    for cohort in initial['cohorts']:
        assert cohort['all_six_config_label_snapshots_identical']
        rows=cohort['per_gpu'];aggregate=rows[0]['cache_config_labels']['num_gpu_blocks']
        assert aggregate < 1000000 and len(rows)==6 and {r['rank'] for r in rows}==set(range(6))
        assert all(r['exact_native_fraction_reproduction'] and 0<=r['min_usage']<=r['max_usage']<=1 for r in rows)
        resolved={r['rank']:r['minimum_feasible_pool_blocks_including_null'] for r in rows}
        assert sum(resolved.values())==aggregate
        config=NS(cache_config=NS(num_gpu_blocks=None))
        for rank in range(6):exec(aggregation,dict(vllm_config=config,response=NS(num_gpu_blocks=resolved[rank])))
        assert config.cache_config.num_gpu_blocks==aggregate
        cohorts.append(dict(label=cohort['label'],aggregate_pool_blocks=aggregate,
            per_gpu_pool_blocks=resolved,all_native_fractions_reproduced=True,
            unique_under_native_aggregate=True,
            proof='Every true usable count is a positive integer multiple of its recovered '
                'minimum denominator. Adding one native null block per engine, the six minima '
                'already sum to the native DP aggregate. Any larger multiple would exceed it. '
                'Aggregate<1e6 also bounds each denominator; rational separation exceeds the '
                'native FP64 rounding bound, making the recovered reduced fractions unique.'))
    control,candidate=cohorts
    comparison=[dict(rank=rank,control_pool_blocks=control['per_gpu_pool_blocks'][rank],
        rejected_P32768_pool_blocks=candidate['per_gpu_pool_blocks'][rank],
        observed_delta_pct=100*(candidate['per_gpu_pool_blocks'][rank]/control['per_gpu_pool_blocks'][rank]-1))
        for rank in range(6)]
    result=dict(passed=True,cohorts=cohorts,comparison=comparison,
        native_aggregation_nodes=expected,
        inputs_sha256={str(PREP/p):sha(PREP/p) for p in [*reports,'pool_readout.json']},
        source_sha256=sha(Path(__file__)),
        scope='Resolved per-engine pool block counts for the retained local TP1/PP1/DP6 '
            'native runs, using exact installed scheduler/coordinator/ready-response/aggregation '
            'source and all interior usage fractions. Shared num_gpu_blocks is the sum of engines; '
            'other cached capacity fields preserve the first populated ready response and do not '
            'supply all-rank capacities. Counts are pool IDs across hybrid groups, not homogeneous '
            'logical tokens or bytes. Two startup allocations differ; no single-cause attribution, '
            'future headroom, safe memory fraction, improved MFU, output or quality claim. The '
            'original rejected work ledger remains rejected.')
    with (PREP/'capacity_proof_v557.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(aggregate_blocks=[c['aggregate_pool_blocks'] for c in cohorts],comparison=comparison)))
