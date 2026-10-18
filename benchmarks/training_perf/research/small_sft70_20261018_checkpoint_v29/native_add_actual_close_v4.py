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

rows=[]
for name,label in [('native-add-verify1-v4','small-sft70-native-add-verify1-20261018-v4')]:
    folder=OUT/name
    result=read(folder/'result.json')
    job=read(QUEUE/'jobs'/label/'job.json')
    receipt=read(QUEUE/'jobs'/label/'receipt.json')
    launch=read(QUEUE/'jobs'/label/'launch.json')
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert result['useful_model_training_flops_estimate']==USEFUL
    assert result['diagnostic_timing'] and result['actual_forward_cache']==dict(verification=True,resident=True)
    assert result['world_size']==6 and result['lora_rank']==32 and result['campaign_mutations']==0
    assert result['measured_loop']['updates']==1
    assert len(result['aggregate'])==1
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
        assert len(actual)==2 and actual[0]['warmup'] and all(not r['warmup'] for r in actual[1:])
        assert [r['optimizer_step'] for r in actual[1:]]==[1]
        run=read(folder/f'rank{rank}.runner-complete.json')
        cache=run['attention_cache']; mlp=run['mlp_replay']; peer=mlp['peer']
        source_role=rank in (2,3,4)
        assert 'async_peer_forward' not in peer
        schedule=mlp['selective_schedule']
        assert schedule['constructor_restored'] and schedule['initialized_layers']==list(range(35))
        assert schedule['cache_matches']==(70 if source_role else 140) and schedule['cache_reorders']==(0 if source_role else 28)
        assert schedule['own_first_forward_layers']==([] if source_role else [4,9,14,19,24,29,34]*2)
        assert schedule['own_first_backward_layers']==([] if source_role else [33,28,23,18,13,8,3]*2)
        assert cache['cached_output_bytes']==0 and cache['cached_forward_calls']==cache['reused_forward_calls']==14
        assert mlp['bytes']==0 and mlp['saved']==mlp['reused']==70
        assert peer['bytes']==0 and peer['saved']==peer['reused']==(0 if peer['source'] else 70)
        assert peer['forwards']==peer['backwards']==70
        assert peer['input_bank_count']==(0 if peer['source'] else 35)
        assert peer['rows']==12288 and peer['input_bank_bytes']==(0 if peer['source'] else 35*12288*1536*2)
        assert peer['workspace_bytes']==peer['outbound_bytes']==12288*1536*2
        assert run['attention_calls']=={'local':112,'global':28}
        allocation=read(folder/f'rank{rank}.allocator.json')['stats']
        assert allocation['num_alloc_retries']==allocation['num_ooms']==0
        assert all(allocation[k]<=(23 if rank in (2,3,4) else 30)*2**30 for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))
        recipe=read(folder/f'rank{rank}.int8-recipe.json')
        assert recipe['diagnostic']
        ple=recipe['PLE_capacity']
        assert ple['restored'] and ple['cache_bytes']==0 and ple['lookups']==2 and ple['cache_hits']==1
        graph=read(folder/f'rank{rank}.unbind-inputs.json');expected_graph=read(OUT/'unbind-cli-help-v1/rank0.unbind-inputs.json')
        assert graph['restored'] and graph['source_sha256']==expected_graph['source_sha256'] and graph['changed_sha256']==expected_graph['changed_sha256']
        compressed=read(folder/f'rank{rank}.compressed-attention.json')
        expected_kernel=read(OUT/'sparse-score-pilot6-v1/rank0.sparse-score.json')
        assert compressed['passed'] and compressed['rank']==rank
        assert compressed['provider']['score_source_sha256']==expected_kernel['kernel_source_sha256']
        assert compressed['provider']['compressible_memory'] and compressed['provider']['global_registration']
        assert compressed['provider']['group_heads']==(4 if source_role else 1)
        assert not compressed['provider']['column_output'] and not compressed['provider']['aligned_output'] and compressed['provider']['pack_depth']==32
        external=compressed['external_after_close']
        assert external['live_bytes']==external['live_allocations']==external['cleanup_errors']==0
        assert external['verified_compressed_allocations']==8
        assert compressed['MLP_calls']==120 and compressed['MLP_capacity']==(8192 if source_role else 16384)
        assert compressed['MLP_rows']==40*([32140,32101,32212,32142,32078,32157][rank]+(-12288 if source_role else 12288))
        assert compressed['combined_reserved_peak_upper_bytes']<=compressed['allocation_cap_bytes']==(23 if source_role else 30)*2**30
        assert compressed['extension_sha256']==read(OUT/'compressible-build-v1/result.json')['extension_sha256']
        rank_rows.append(dict(rank=rank,tensors=len(state),replica_bytes_equal=True,finite=True,allocator=allocation,cache_consumed=True,PLE_restored=True))
        del state
    del reference
    rows.append(dict(name=name,label=label,boot_id=launch['boot_id'],work=USEFUL,
        measured_loop=result['measured_loop'],source_archives_verified=len(job['source_sha256']),ranks=rank_rows,
        matched={k:result[k] for k in ('inputs_sha256','checkpoint_header_sha256','model_config_sha256','example_order','lora_alpha','precision','source_sha256')},
        diagnostic_mean_update_seconds=result['measured_loop']['mean_update_seconds']))
pilot=read(OUT/'pilot6_closed_v1.json')
assert rows[0]['matched']==pilot['rows'][1]['matched']
details=[]
for rank in range(6):
    data=read(OUT/'native-add-verify1-v4'/f'rank{rank}.int8-forward-cache.json')
    cache=data['cache'];checks=data['checks']
    assert data['released_before_PLE_restore'] and cache['selected_widths']==[6144,12288]
    assert cache['saved']==cache['consumed']==(300 if rank in (2,3,4) else 90) and cache['entries']==cache['pending_invocations']==0
    assert all(value==0 for value in cache['bytes'].values())
    assert sum(cache['budgets'].values())==(4 if rank in (2,3,4) else 10)*2**30 and all(cache['peak_bytes'].get(w,0)<=bound for w,bound in cache['budgets'].items())
    assert cache['selected_modules']==35 and not cache['first_module_only']
    restored=read(OUT/'native-add-verify1-v4'/f'rank{rank}.int8-recipe.json')['allocator_after_restore']
    assert restored['num_alloc_retries']==restored['num_ooms']==0
    assert all(restored[k]<=(23 if rank in (2,3,4) else 30)*2**30 for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))
    assert cache['pool_release_seconds']>=0
    for phase in ('allocator_before_pool_release','allocator_after_pool_release'):
        assert cache[phase]['num_alloc_retries']==cache[phase]['num_ooms']==0
    assert cache['allocator_after_pool_release']['reserved_bytes.all.current']<=cache['allocator_before_pool_release']['reserved_bytes.all.current']
    assert data['diagnostic'] and checks
    assert cache['budgets']['12288']==0 and cache['peak_bytes'].get('12288',0)==0
    assert cache['fallback']==cache['skipped']==120
    source_role=rank in (2,3,4)
    assert len(checks)==(210 if source_role else 105)
    tokens=[32140,32101,32212,32142,32078,32157][rank]
    for width,layers,source_checks in ((6144,15,150),(12288,20,60)):
        selected=[c for c in checks if c['width']==width]
        assert len(selected)==(source_checks if source_role else layers*3)
        expected=(layers*tokens+(-1 if source_role else 1)*layers*12288)*1536
        assert sum(__import__('math').prod(c['shape']) for c in selected)==expected
    for check in checks:
        assert check['passed'] and check['shape'][0]==1 and check['shape'][-1]==1536
        assert set(check['comparisons'])=={'native','candidate'}
        for metric in check['comparisons'].values():
            assert metric['finite'] and metric['passed']
            if metric['relative_L2'] is not None:
                assert metric['relative_L2']<=.02 and metric['max_error_over_reference_peak']<=.20
            else:
                assert metric['maximum_absolute_error']==0 and metric['reference_RMS']==0
    details.append(dict(rank=rank,cache=cache,checks=len(checks),
        coordinates=sum(__import__('math').prod(c['shape']) for c in checks),
        max_L2=max((m['relative_L2'] or 0) for c in checks for m in c['comparisons'].values()),
        max_peak=max((m['max_error_over_reference_peak'] or 0) for c in checks for m in c['comparisons'].values())))
assert sum(r['checks'] for r in details)==945
assert sum(r['coordinates'] for r in details)==10366540800
native_details=[]
for rank in range(6):
    data=read(OUT/'native-add-verify1-v4'/f'rank{rank}.native-add-pool.json')
    assert data['passed'] and data['hooks_restored'] and not data.get('CLI_only')
    assert data['rank']==rank and data['selected_elements']==[32140,32101,32212,32142,32078,32157][rank]*1536
    assert data['physical_pool_cap_bytes']==4*2**30
    assert data['library_sha256']==sha(Path(read(OUT/'native-add-primitive-ready-CPU-v1/result.json')['proof_root'])/'selective/selective.so')
    assert data['compressed_library_sha256']==sha(OUT/'compressed-pool-CPU-v1/build/compressed_pool.so')
    assert 'native_warmup' not in data
    assert len(data['calls'])==2
    external_peak=read(OUT/'native-add-verify1-v4'/f'rank{rank}.compressed-attention.json')['external_after_close']['peak_bytes']
    for call in data['calls']:
        counts=call['counters']
        assert call['completed'] and call['passed'] and call['disable_status']==0
        assert not any(k in call for k in ('primary_error','inventory_error','configuration_error'))
        assert call['multithreading_before'] and call['multithreading_after']
        assert len(counts)==8 and counts[3]==counts[4]>0 and counts[5]==counts[7]==0 and counts[6]==1
        for phase in ('before','after'):
            memory=call[phase];pool=memory['pool']
            assert memory['num_alloc_retries']==memory['num_ooms']==0
            assert pool['peak_bytes']<=4*2**30 and pool['live_bytes']<=memory['native_reserved']
            assert memory['native_reserved_peak']+external_peak<=(23 if rank in (2,3,4) else 30)*2**30
            assert all(pool[k]==0 for k in ('cleanup_errors','rejected_allocations','last_CUDA_status'))
    final=data['final']
    assert final['verified_allocations']>0 and final['peak_bytes']<=4*2**30
    assert all(final[k]==0 for k in ('live_bytes','live_allocations','cleanup_errors','rejected_allocations','last_CUDA_status'))
    native_details.append(dict(rank=rank,candidate_active_warmup=True,counters=[c['counters'] for c in data['calls']],
        private_peak_bytes=final['peak_bytes'],native_peak=max(c['after']['native_reserved_peak'] for c in data['calls']),final=final))

report=dict(passed=True,native_add_pool_details=native_details,scope='OriginalR12288/selective/nativeP2P/chunks/narrowINT8cache withfiveownedcompressedwideMLPstores. All945same-representedFP32dXchecks/10,366,540,800coords originalcaps; primalforwardunchanged. Nativeverifierreferenceusesoriginalfullproducts; no newFP32primalclaim. All6original400replicastate/cache/native/PLE/compressioncombined30-23GiB/source/constructor/attention/allocatorgates retained. Originalinstrumentedwarmup candidate-active withall945FP32checks, followedbyone measuredcallbackscope; bothzeroerrorgates, originalnativeengine/graph/fullproducts. AllnativepoolsegmentsalreadyinsideTorchreserved; originalcombinedquotasunchanged. Diagnosticwarmup+oneAdamupdate, notcost/quality/sustainedMFU.',rows=rows,cache_details=details,source_sha256=sha(__file__))
with (OUT/'native_add_actual_closed_v4.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(passed=True,ranks=6,tensors_per_rank=400,FP32_checks=945,coordinates=10366540800)))
