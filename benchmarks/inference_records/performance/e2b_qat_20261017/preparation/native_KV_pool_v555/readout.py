"""Check native KV fraction granularity without treating shared labels as pool capacity."""
import ast
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace as NS

PREP=Path(__file__).resolve().parent
BASE=PREP.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    capture=read(PREP/'source_capture.json')
    assert all(sha(PREP/name)==r['sha256'] for name,r in capture['sources'].items())
    tree=ast.parse((PREP/'block_pool.py').read_text())
    owner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BlockPool')
    node=next(n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name=='get_usage')
    namespace={}
    exec(compile('from __future__ import annotations\n'+ast.unparse(node),'<installed-pool-usage>','exec'),namespace)
    usage=namespace['get_usage']
    assert usage(NS(num_gpu_blocks=1,get_num_free_blocks=lambda:0))==0
    assert usage(NS(num_gpu_blocks=101,get_num_free_blocks=lambda:25))==.75
    manager=ast.parse((PREP/'kv_cache_manager.py').read_text())
    owner=next(n for n in manager.body if isinstance(n,ast.ClassDef) and n.name=='KVCacheManager')
    delegate=next(n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name=='usage')
    assert ast.unparse(delegate.body[-1])=='return self.block_pool.get_usage()'
    cohorts=[]
    paths=[('native_P16384','prefill16384_v502_cache','closed_audit_P16384_v502_cache.json'),
        ('rejected_P32768','native_prefill32768_v527','closed_rejection_v532.json')]
    for label,kind,audit_name in paths:
        audit_path=BASE/'preparation'/kind/audit_name;audit=read(audit_path);run=Path(audit['run'])
        spec=read(BASE/'preparation'/kind/'run_spec.json')
        manifest=read(Path(spec['records'])/run.name/'hardware_artifact_manifest.json')
        window=read(run/'performance/window.json');begin,end=window['start_monotonic'],window['end_monotonic']
        source=run/'performance/server_metrics.jsonl'
        values={rank:[] for rank in range(6)};configs={rank:set() for rank in range(6)}
        digest=hashlib.sha256()
        with source.open('rb') as stream:
            for line in stream:
                digest.update(line);row=json.loads(line)
                if not begin <= row['after']['monotonic_ns']/1e9 <= end:continue
                for key,value in row.get('metrics',{}).items():
                    if not key.startswith(('vllm:kv_cache_usage_perc{','vllm:cache_config_info{')):continue
                    fields=dict(re.findall(r'(\w+)="([^"]*)"',key));rank=int(fields['engine'])
                    if key.startswith('vllm:kv_cache_usage_perc{'):values[rank].append(value)
                    else:
                        configs[rank].add(tuple(fields.get(k) for k in ['num_gpu_blocks',
                            'kv_cache_size_tokens','kv_cache_max_concurrency','block_size']))
        assert digest.hexdigest()==manifest[str(source)]['sha256']
        rows=[]
        for rank in range(6):
            observed=values[rank];assert observed and len(configs[rank])==1
            denominator=math.lcm(*(Fraction(v).limit_denominator(1000000).denominator for v in observed))
            assert 1 <= denominator <= 1000000
            free=[round((1-v)*denominator) for v in observed]
            reproduced=[usage(NS(num_gpu_blocks=denominator+1,
                get_num_free_blocks=lambda n=n:n)) for n in free]
            assert reproduced==observed
            info=next(iter(configs[rank]));label_total=int(info[0])
            label_reproduced=[usage(NS(num_gpu_blocks=label_total,
                get_num_free_blocks=lambda n=round((1-v)*(label_total-1)):n)) for v in observed]
            rows.append(dict(rank=rank,samples=len(observed),minimum_feasible_usable_denominator=denominator,
                minimum_feasible_pool_blocks_including_null=denominator+1,
                exact_native_fraction_reproduction=True,min_usage=min(observed),max_usage=max(observed),
                cache_config_labels=dict(num_gpu_blocks=label_total,kv_cache_size_tokens=int(info[1]),
                    kv_cache_max_concurrency=float(info[2]),block_size=int(info[3])),
                config_label_exactly_reproduces_usage=label_reproduced==observed))
        cohorts.append(dict(label=label,source=str(source),source_sha256=digest.hexdigest(),
            audit=str(audit_path),audit_sha256=sha(audit_path),per_gpu=rows,
            all_six_config_label_snapshots_identical=len({tuple(sorted(r['cache_config_labels'].items())) for r in rows})==1,
            inference_performance_qualification_preserved=audit['valid_short_screen']))
    result=dict(native_source_guard_passed=True,cohorts=cohorts,native_get_usage=ast.unparse(node),
        source_capture_sha256=sha(PREP/'source_capture.json'),readout_sha256=sha(Path(__file__)),
        no_GPU_queries=True,no_model_loaded=True,qualified_new_MFU_pct=None,
        scope='Exact installed scalar usage formula excludes one null block. Every retained interior '
            'sample is reproduced with the smallest common rational denominator under the declared '
            '1e6 individual-denominator bound. Integer multiples can also fit fractions: these are '
            'minimum feasible counts, not uniquely established actual pool capacity or bytes. The '
            'cache_config num_gpu_blocks labels do not reproduce these usage fractions under this '
            'formula and must not substitute for direct per-rank pool configuration. Identical '
            'labels alone do not establish equal per-GPU headroom. No performance, causal, memory '
            'safety, repaired-work or quality promotion. The rejected cohort remains rejected.')
    with (PREP/'pool_readout.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps([dict(label=c['label'],same_config_labels=c['all_six_config_label_snapshots_identical'],
        per_gpu=[dict(rank=r['rank'],minimum_denominator=r['minimum_feasible_usable_denominator'],
            config_label_fits=r['config_label_exactly_reproduces_usage']) for r in c['per_gpu']]) for c in cohorts]))
