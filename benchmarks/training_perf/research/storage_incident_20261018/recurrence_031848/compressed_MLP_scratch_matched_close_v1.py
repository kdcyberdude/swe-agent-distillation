"""Close matched short pilots: work, cache, within-cohort state, source, memory."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

torch.set_num_threads(2)
OUT=Path(__file__).resolve().parent
QUEUE=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue')
USEFUL=2590246697959424

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(2**20): digest.update(chunk)
    return digest.hexdigest()

def read(path): return json.loads(Path(path).read_text())

import importlib.util
path=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/small_sft_sparse_score.py')
spec=importlib.util.spec_from_file_location('sparse_score_matched_readout',path)
provider=importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
SPARSE_KERNEL_SHA=hashlib.sha256(provider.module().SOURCE.encode()).hexdigest()
rows=[]
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(7,11),required=True);seed=parser.parse_args().seed
for name,label in [(f'compressed-MLP-scratch-seed{seed}-candidate17-v1',f'small-sft70-compressed-MLP-scratch-seed{seed}-candidate17-20261018-v1')]:
    folder=OUT/name
    result=read(folder/'result.json')
    job=read(QUEUE/'jobs'/label/'job.json')
    receipt=read(QUEUE/'jobs'/label/'receipt.json')
    launch=read(QUEUE/'jobs'/label/'launch.json')
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert result['useful_model_training_flops_estimate']==USEFUL
    assert not result['diagnostic_timing']
    assert result['world_size']==6 and result['lora_rank']==32 and result['campaign_mutations']==0
    assert result['measured_loop']['updates']==17
    assert len(result['aggregate'])==17
    for digest in set(job['source_sha256'].values()):
        assert sha(QUEUE/'jobs'/label/'sources'/digest)==digest
    reference=load_file(str(folder/'rank0.training-state.safetensors'))
    assert len(reference)==400
    assert {float(v.item()) for k,v in reference.items() if k.endswith('_step')}=={17.0}
    for tensor in reference.values(): assert bool(torch.isfinite(tensor).all())
    rank_rows=[]
    for rank in range(6):
        state=load_file(str(folder/f'rank{rank}.training-state.safetensors'))
        assert state.keys()==reference.keys()
        assert all(bool(torch.isfinite(t).all()) and torch.equal(t.reshape(-1).view(torch.uint8),reference[k].reshape(-1).view(torch.uint8)) for k,t in state.items())
        actual=read(folder/f'rank{rank}.json')['rows']
        assert len(actual)==18 and actual[0]['warmup'] and all(not r['warmup'] for r in actual[1:])
        assert [r['optimizer_step'] for r in actual[1:]]==list(range(1,18))
        assert all(r['nonzero_lora_a_gradient_count']>0 for r in actual[2:])
        run=read(folder/f'rank{rank}.runner-complete.json')
        cache=run['attention_cache']; mlp=run['mlp_replay']; peer=mlp['peer']
        source_role=rank in (2,3,4)
        schedule=mlp['selective_schedule']
        assert schedule['constructor_restored'] and schedule['initialized_layers']==list(range(35))
        assert schedule['cache_matches']==(35 if source_role else 70)*18
        assert schedule['cache_reorders']==(0 if source_role else 14)*18
        assert schedule['own_first_forward_layers']==([] if source_role else [4,9,14,19,24,29,34]*18)
        assert schedule['own_first_backward_layers']==([] if source_role else [33,28,23,18,13,8,3]*18)
        assert peer['rows']==12288 and peer['input_bank_count']==(0 if source_role else 35)
        assert peer['input_bank_bytes']==(0 if source_role else 35*12288*1536*2)
        assert cache['cached_output_bytes']==0 and cache['cached_forward_calls']==cache['reused_forward_calls']==126
        assert mlp['bytes']==0 and mlp['saved']==mlp['reused']==630
        assert peer['bytes']==0 and peer['saved']==peer['reused']==(0 if peer['source'] else 630)
        assert peer['forwards']==peer['backwards']==630
        assert run['attention_calls']=={'local':1008,'global':252}
        allocation=read(folder/f'rank{rank}.allocator.json')['stats']
        assert allocation['num_alloc_retries']==allocation['num_ooms']==0
        assert all(allocation[k]<=(23 if source_role else 30)*2**30 for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))
        if name.startswith('current'):
            extra=read(folder/f'rank{rank}.norm-rope.json')
            assert not extra['diagnostic']
            ple=extra['PLE_capacity']
        else:
            extra=read(folder/f'rank{rank}.int8-recipe.json')
            assert not extra['diagnostic'] and extra['resident']
            restored=extra['allocator_after_restore']
            assert restored['num_alloc_retries']==restored['num_ooms']==0
            assert all(restored[k]<=(23 if source_role else 30)*2**30 for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))
            ple=extra['PLE_capacity']
            ctx=read(folder/f'rank{rank}.int8-forward-cache.json')
            c=ctx['cache']
            assert not ctx['diagnostic'] and not ctx['checks'] and ctx['released_before_PLE_restore']
            assert c['saved']==c['consumed']>0 and c['entries']==c['pending_invocations']==0
            assert c['selected_modules']==35 and not c['first_module_only']
            if name.startswith('compressed-MLP-scratch-seed'):
                source=rank in (2,3,4)
                assert c['budgets']=={'6144':(4 if source else 10)*2**30,'12288':0}
                assert c['saved']==c['consumed']==(2700 if source else 810)
                assert c['skipped']==c['fallback']==1080
            assert all(v==0 for v in c['bytes'].values())
            assert all(c['peak_bytes'].get(w,0)<=bound for w,bound in c['budgets'].items())
            for phase in ('allocator_before_pool_release','allocator_after_pool_release'):
                assert c[phase]['num_alloc_retries']==c[phase]['num_ooms']==0
        assert ple['restored'] and ple['cache_bytes']==0 and ple['lookups']==18 and ple['cache_hits']==17
        graph=read(folder/f'rank{rank}.unbind-inputs.json');expected_graph=read(OUT/'unbind-cli-help-v1/rank0.unbind-inputs.json')
        assert graph['restored'] and all(graph[k]==expected_graph[k] for k in ('source_sha256','changed_sha256'))
        proof=read(folder/f'rank{rank}.compressed-attention.json')
        assert proof['passed'] and proof['provider']['score_source_sha256']==SPARSE_KERNEL_SHA
        assert proof['provider']['compressible_memory'] and proof['provider']['global_registration']
        assert proof['provider']['group_heads']==(4 if source_role else 1)
        assert not proof['provider']['column_output'] and not proof['provider']['aligned_output'] and proof['provider']['pack_depth']==32
        ext=proof['external_after_close']
        assert ext['live_bytes']==ext['live_allocations']==ext['cleanup_errors']==0 and ext['verified_compressed_allocations']==8
        assert proof['MLP_calls']==1080 and proof['MLP_capacity']==(8192 if source_role else 16384)
        assert proof['MLP_rows']==360*([32140,32101,32212,32142,32078,32157][rank]+(-12288 if source_role else 12288))
        assert proof['combined_reserved_peak_upper_bytes']<=proof['allocation_cap_bytes']==(23 if source_role else 30)*2**30
        assert proof['extension_sha256']==read(OUT/'compressible-build-v1/result.json')['extension_sha256']
        rank_rows.append(dict(rank=rank,tensors=len(state),replica_bytes_equal=True,finite=True,allocator=allocation,cache_consumed=True,PLE_restored=True))
        del state
    del reference
    rows.append(dict(name=name,label=label,boot_id=launch['boot_id'],work=USEFUL,
        measured_loop=result['measured_loop'],source_archives_verified=len(job['source_sha256']),ranks=rank_rows,
        matched={k:result[k] for k in ('inputs_sha256','checkpoint_header_sha256','model_config_sha256','example_order','lora_alpha','precision','source_sha256')},
        short_pilot_useful_MFU_pct=USEFUL/result['measured_loop']['mean_update_seconds']/1124.1e12*100))
native=read(OUT/'zero-control6-v1/result.json')
actual=read(OUT/f'compressed-MLP-scratch-seed{seed}-candidate17-v1/result.json')
control_label='small-sft15-cache16-control17-20261013-v3' if seed==7 else 'small-sft15-seed11-control17-20261013-v1'
control=read(Path('/alex/gemma_swe_artifacts/small_sft15_20261013')/control_label/'result.json')
initials={r['initial_adapter_sha256'] for r in actual['per_rank']}
assert len(initials)==1 and initials=={r['initial_adapter_sha256'] for r in control['per_rank']}
assert rows[0]['matched']=={k:native[k] for k in rows[0]['matched']}
report=dict(passed=True,seed=seed,initial_adapter_sha256=next(iter(initials)),rows=rows,scope='Matched17 compressed-attention and wide-MLP scratch selected-schedule producer with combined Torch+external memory and verifiedflag/cleanup checks; source/work/400replica/state/cache/transport/prepostmemory/initialization closure only. Heldout quality and sustained MFU remain separate.',source_sha256=sha(__file__))
with (OUT/f'compressed_MLP_scratch_seed{seed}_matched17_closed_v1.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(passed=True,seed=seed,initial_adapter_sha256=next(iter(initials)),source_archives=rows[0]['source_archives_verified'],tensors_per_rank=400)))
