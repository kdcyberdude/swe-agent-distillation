"""Close matched short pilots: work, cache, within-cohort state, source, memory."""
import hashlib
import json
import statistics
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
spec=importlib.util.spec_from_file_location('sparse_score_readout',path)
provider=importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
SPARSE_KERNEL_SHA=hashlib.sha256(provider.module().SOURCE.encode()).hexdigest()
rows=[]
for name,label,folder_name in [('compressible-pilot6-v1', 'small-sft70-native-add-control6-20261018-v1', 'native-add-control6-v1'), ('compressible-pilot6-v1', 'small-sft70-native-add-candidate6-20261018-v1', 'native-add-candidate6-v1'), ('compressible-pilot6-v1', 'small-sft70-native-add-after6-20261018-v1', 'native-add-after6-v1')]:
    folder=OUT/folder_name
    result=read(folder/'result.json')
    job=read(QUEUE/'jobs'/label/'job.json')
    receipt=read(QUEUE/'jobs'/label/'receipt.json')
    launch=read(QUEUE/'jobs'/label/'launch.json')
    assert launch['job_sha256']==sha(QUEUE/'jobs'/label/'job.json') and launch['source_sha256']==job['source_sha256']
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert result['useful_model_training_flops_estimate']==USEFUL
    assert not result['diagnostic_timing']
    assert result['world_size']==6 and result['lora_rank']==32 and result['campaign_mutations']==0
    assert result['measured_loop']['updates']==6
    assert len(result['aggregate'])==6
    per_rank_rows=[read(folder/f'rank{r}.json')['rows'] for r in range(6)]
    assert [a['step_seconds'] for a in result['aggregate']]==[max(r[i]['step_seconds'] for r in per_rank_rows) for i in range(1,7)]
    for digest in set(job['source_sha256'].values()):
        assert sha(QUEUE/'jobs'/label/'sources'/digest)==digest
    reference=load_file(str(folder/'rank0.training-state.safetensors'))
    assert len(reference)==400
    for tensor in reference.values(): assert bool(torch.isfinite(tensor).all())
    rank_rows=[]
    for rank in range(6):
        state=load_file(str(folder/f'rank{rank}.training-state.safetensors'))
        assert state.keys()==reference.keys()
        assert all(bool(torch.isfinite(t).all()) and torch.equal(t.reshape(-1).view(torch.uint8),reference[k].reshape(-1).view(torch.uint8)) for k,t in state.items())
        actual=read(folder/f'rank{rank}.json')['rows']
        assert len(actual)==7 and actual[0]['warmup'] and all(not r['warmup'] for r in actual[1:])
        assert [r['optimizer_step'] for r in actual[1:]]==list(range(1,7))
        run=read(folder/f'rank{rank}.runner-complete.json')
        cache=run['attention_cache']; mlp=run['mlp_replay']; peer=mlp['peer']
        if True:
            source_role=rank in (2,3,4);schedule=mlp['selective_schedule']
            assert 'async_peer_forward' not in peer
            assert schedule['constructor_restored'] and schedule['initialized_layers']==list(range(35))
            assert schedule['cache_matches']==(245 if source_role else 490) and schedule['cache_reorders']==(0 if source_role else 98)
            assert schedule['own_first_forward_layers']==([] if source_role else [4,9,14,19,24,29,34]*7)
            assert schedule['own_first_backward_layers']==([] if source_role else [33,28,23,18,13,8,3]*7)
        assert cache['cached_output_bytes']==0 and cache['cached_forward_calls']==cache['reused_forward_calls']==49
        assert mlp['bytes']==0 and mlp['saved']==mlp['reused']==245
        assert peer['bytes']==0 and peer['saved']==peer['reused']==(0 if peer['source'] else 245)
        assert peer['forwards']==peer['backwards']==245
        expected_rows=12288
        assert peer['rows']==expected_rows and peer['input_bank_bytes']==(0 if peer['source'] else 35*expected_rows*1536*2)
        assert peer['input_bank_count']==(0 if peer['source'] else 35)
        assert peer['workspace_bytes']==peer['outbound_bytes']==expected_rows*1536*2
        assert run['attention_calls']=={'local':392,'global':98}
        allocation=read(folder/f'rank{rank}.allocator.json')['stats']
        assert allocation['num_alloc_retries']==allocation['num_ooms']==0
        assert all(allocation[k]<=(23 if rank in (2,3,4) else 30)*2**30 for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))
        if name.startswith('current'):
            extra=read(folder/f'rank{rank}.norm-rope.json')
            assert not extra['diagnostic']
            ple=extra['PLE_capacity']
        else:
            extra=read(folder/f'rank{rank}.int8-recipe.json')
            assert not extra['diagnostic'] and extra['resident']
            restored=extra['allocator_after_restore']
            assert restored['num_alloc_retries']==restored['num_ooms']==0
            assert all(restored[k]<=(23 if rank in (2,3,4) else 30)*2**30 for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))
            ple=extra['PLE_capacity']
            ctx=read(folder/f'rank{rank}.int8-forward-cache.json')
            c=ctx['cache']
            assert not ctx['diagnostic'] and not ctx['checks'] and ctx['released_before_PLE_restore']
            assert c['saved']==c['consumed']>0 and c['entries']==c['pending_invocations']==0
            assert c['selected_modules']==35 and not c['first_module_only']
            if name in ('compressible-control6-v1', 'compressible-pilot6-v1'):
                source=rank in (2,3,4)
                assert c['budgets']=={'6144':(4 if source else 10)*2**30,'12288':0}
                assert c['saved']==c['consumed']==(1050 if source else 315)
                assert c['skipped']==c['fallback']==420
            assert all(v==0 for v in c['bytes'].values())
            assert all(c['peak_bytes'].get(w,0)<=bound for w,bound in c['budgets'].items())
            for phase in ('allocator_before_pool_release','allocator_after_pool_release'):
                assert c[phase]['num_alloc_retries']==c[phase]['num_ooms']==0
        assert ple['restored'] and ple['cache_bytes']==0 and ple['lookups']==7 and ple['cache_hits']==6
        if name in ('compressible-control6-v1', 'compressible-pilot6-v1'):
            if name=='compressible-pilot6-v1':
                proof=read(folder/f'rank{rank}.compressed-attention.json')
                assert proof['passed'] and proof['provider']['score_source_sha256']==SPARSE_KERNEL_SHA
                assert proof['provider']['compressible_memory'] and proof['provider']['global_registration']
                assert proof['provider']['group_heads']==(4 if rank in (2,3,4) else 1)
                assert not proof['provider']['column_output'] and not proof['provider']['aligned_output'] and proof['provider']['pack_depth']==32
                ext=proof['external_after_close']
                assert ext['live_bytes']==ext['live_allocations']==ext['cleanup_errors']==0 and ext['verified_compressed_allocations']==8
                assert proof['MLP_calls']==420 and proof['MLP_capacity']==(8192 if source_role else 16384)
                assert proof['MLP_rows']==140*([32140,32101,32212,32142,32078,32157][rank]+(-12288 if source_role else 12288))
                assert proof['combined_reserved_peak_upper_bytes']<=proof['allocation_cap_bytes']==(23 if rank in (2,3,4) else 30)*2**30
                assert proof['extension_sha256']==read(OUT/'compressible-build-v1/result.json')['extension_sha256']
            else:
                proof=read(folder/f'rank{rank}.sparse-score.json')
                assert proof['source_rewrites']==1 and proof['kernel_source_sha256']==SPARSE_KERNEL_SHA
        if name in ('compressible-control6-v1', 'compressible-pilot6-v1'):
            graph=read(folder/f'rank{rank}.unbind-inputs.json')
            expected_graph=read(OUT/'unbind-cli-help-v1/rank0.unbind-inputs.json')
            assert graph['restored'] and graph['source_sha256']==expected_graph['source_sha256'] and graph['changed_sha256']==expected_graph['changed_sha256']
        if 'candidate6' in label:
            native=read(folder/f'rank{rank}.native-add-pool.json')
            assert native['passed'] and native['hooks_restored'] and not native.get('CLI_only')
            assert 'native_warmup' not in native and len(native['calls'])==7
            assert native['selected_elements']==[32140,32101,32212,32142,32078,32157][rank]*1536
            ready=read(OUT/'native-add-primitive-ready-CPU-v1/result.json')
            assert ready['passed'] and native['library_sha256']==ready['library_sha256']
            assert native['compressed_library_sha256']==sha(OUT/'compressed-pool-CPU-v1/build/compressed_pool.so')
            assert native['physical_pool_cap_bytes']==4*2**30
            for call in native['calls']:
                counts=call['counters']
                assert call['completed'] and call['passed'] and call['disable_status']==0
                assert call['multithreading_before'] and call['multithreading_after']
                assert len(counts)==8 and counts[3]==counts[4]>0 and counts[5]==counts[7]==0 and counts[6]==1
                for phase in ('before','after'):
                    memory=call[phase];pool=memory['pool']
                    assert memory['num_alloc_retries']==memory['num_ooms']==0
                    assert pool['peak_bytes']<=4*2**30 and pool['live_bytes']<=memory['native_reserved']
                    assert memory['native_reserved_peak']+ext['peak_bytes']<=proof['allocation_cap_bytes']
                    assert all(pool[k]==0 for k in ('cleanup_errors','rejected_allocations','last_CUDA_status'))
            final=native['final']
            assert final['verified_allocations']>0 and final['peak_bytes']<=4*2**30
            assert all(final[k]==0 for k in ('live_bytes','live_allocations','cleanup_errors','rejected_allocations','last_CUDA_status'))
        rank_rows.append(dict(rank=rank,tensors=len(state),replica_bytes_equal=True,finite=True,allocator=allocation,cache_consumed=True,PLE_restored=True))
        del state
    del reference
    rows.append(dict(name=folder_name,label=label,median_update_seconds=statistics.median(a['step_seconds'] for a in result['aggregate']),boot_id=launch['boot_id'],work=USEFUL,
        measured_loop=result['measured_loop'],source_archives_verified=len(job['source_sha256']),ranks=rank_rows,
        matched={k:result[k] for k in ('inputs_sha256','checkpoint_header_sha256','model_config_sha256','example_order','lora_alpha','precision','source_sha256')},
        short_pilot_useful_MFU_pct=USEFUL/result['measured_loop']['mean_update_seconds']/1124.1e12*100))
actual=read(OUT/'native_add_actual_closed_v4.json')
assert actual['passed'] and all(r['matched']==actual['rows'][0]['matched'] and r['boot_id']==actual['rows'][0]['boot_id'] for r in rows)
report=dict(passed=True,rows=rows,scope='Fresh six genuine continuous update cost evidence, original R12288/selective/narrow INT8 cache. Bothcontrol andcandidate retainall8compressedstores; candidateonlyroutesoutofplaceBF16addallocation throughprimitive-filtered nativepool, activeinstandardwarmupandall6measuredbackwards. All400finitebyteequalreplicas percohort/all6,originalcaches/kernels/objective/combined30-23GiB/zeroleaks/noallocatorretry retained. No cross-cohort bit equality, quality or sustained MFU claim.',source_sha256=sha(__file__))

metrics={}
for name in ('mean','median'):
 values=[r['measured_loop']['mean_update_seconds'] if name=='mean' else r['median_update_seconds'] for r in rows]
 before,candidate,after=values;drift=abs(before-after);saving=min(before,after)-candidate
 metrics[name]=dict(before=before,candidate=candidate,after=after,drift_seconds=drift,conservative_saving_seconds=saving,passed=saving>drift and candidate<.99*before and candidate<.99*after)
report.update(costs=metrics,eligible_for_quality=all(m['passed'] for m in metrics.values()),decision='Full-update gain must beat both controls by >1percent and their bracket drift in both mean and median. Only then run matched two-seed quality; no sustained MFU promotion.')

with (OUT/'native_add_bracket_closed_v1.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
