from pathlib import Path
prefix=Path('/tmp/large_sft50_ring_residency_budget_v1.py').read_text().rsplit('records=[];best=[];failures=[]',1)[0]
exec(compile(prefix,__file__+':unchanged_native_packets_and_fixed_DAG','exec'))
operation_path=A/'local_range_online_operation_readout_v1.json';operation=read(operation_path)
complete=operation['complete_physical_GPUs'];assert complete,'No completed architecture; retain early rejection without budget extrapolation'
cases={(r['physical_gpu'],r['total_tokens']):r for r in operation['cases']}
assert all((card,n) in cases for card in complete for n in lengths)
cache_path=A/'backward_residency_operation_readout_v2.json';cache=read(cache_path)
assert cache['complete'] and cache['all26_case_weight_and_output_word_checks_passed']
measured={}
for r in cache['cases']:
    measured[r['physical_gpu'],r['layer']%6==5,r['stem'].rsplit('.',1)[-1]]=max(0.,r['savings_seconds'])
table_source='def table('+Path('/tmp/large_sft50_backward_residency_budget_v1.py').read_text().split('def table(')[1].split('def select(')[0]
before="value=pipeline[arch,n,k] if method=='pipeline_kernel' else paired[arch,layer%6==5,kind]"
assert table_source.count(before)==1 and table_source.count('assert value>0')==1
table_source=table_source.replace(before,"value=measured[arch,layer%6==5,kind]",1).replace('assert value>0','assert value>=0',1)
exec(compile(table_source,__file__+':exact_measured_cache_cost_lookup','exec'));DP={}
records=[];best=[];failures=[];began=time.monotonic()
for cache_enabled in (False,True):
    selected=[]
    for gpu in gpus:
        # No activation offload, no host compression or added context, no sparse
        # embedding and no unused-input elision. Use only observed spare bytes.
        payload=max(0,old_data[gpu]['original_headroom_bytes']-128*2**20) if cache_enabled else 0
        gain,items=select('measured_rotating_full1024',gpu,False,payload)
        selected.append(dict(gpu=gpu,payload_bytes=sum(x['BF16_bytes'] for x in items),items=items,saving_per_full_packet=gain))
    trialsets={}
    for rep in (1,2):
        trial=copy.deepcopy(costsets[rep])
        for s,(gpu,first,last) in enumerate(stages):
            arch=3 if gpu in (2,3,4) else 0;local=sum(i%6!=5 for i in range(first,last))
            for d,total in enumerate(lengths):
                for i,n in enumerate(parts[d]):
                    if arch in complete:
                        row=cases[arch,total];delta=row['median_packet_seconds']['native'][i]-row['median_packet_seconds']['candidate'][i]
                        trial['forward'][d][s][i]-=local*delta
                    if n==1024:trial['backward'][d][s][i]-=selected[s]['saving_per_full_packet']
        assert all(x>0 for phase in trial.values() for doc in phase for stage in doc for x in stage),'Microcost subtraction exceeds actual packet service; projection invalid'
        trialsets[rep]=trial
    for order_name in ('native_fixed','prior_phase_fixed','regenerated_alternate','regenerated_phase'):
        caps=list(original_caps)
        if order_name=='native_fixed':fixed=orders['native']
        elif order_name=='prior_phase_fixed':fixed=orders['prior_phase_policy']
        else:
            policy=policies[0 if order_name=='regenerated_alternate' else 1]
            t=trialsets[1];rr=simulate(t['forward'],t['backward'],parts,gpus,capacity=caps,bandwidth=12,policy=policy)
            fixed={s:[tuple(r['task']) for r in rr['trace'] if r['task'][2]==s] for s in range(6)}
        savings=[];first_result=None
        for rep in (1,2):
            t=trialsets[rep];rr=simulate(t['forward'],t['backward'],parts,gpus,capacity=caps,bandwidth=12,fixed_orders=fixed)
            if rep==1:first_result=rr
            savings.append(baseline[rep]-rr['estimated_seconds'])
        try:
            colors=[color(first_result['trace'],s) for s in range(6)]
            cc=wire.compile_trace(first_result['trace'],lengths,gpus,bandwidth=12);assert wire.drain(cc)['complete']
            extra=[max(0,cc['input_slots'][s]+cc['output_slots'][s]-compiled['input_slots'][s]-compiled['output_slots'][s])*compiled['packet_capacity_bytes'] for s in range(6)]
            resources_fit=all(c['peak_live_host_blocks']<=old_data[gpus[s]]['slots'] and c['max_document_contexts']<=oldcolors[s]['max_document_contexts'] for s,c in enumerate(colors))
            buffer_fit=all(selected[s]['payload_bytes']+extra[s]+128*2**20<=old_data[gpu]['original_headroom_bytes'] for s,gpu in enumerate(gpus) if extra[s] or selected[s]['payload_bytes'])
            record=dict(cache_in_observed_spare_only=cache_enabled,order=order_name,complete_tested_architectures=complete,
                savings_seconds=savings,minimum_saving_seconds=min(savings),mean_saving_seconds=sum(savings)/2,
                extra_wire_bytes=extra,no_additional_host_KV_context_capacity=resources_fit,buffer_and_BF16_payload_bookkeeping_fit=buffer_fit,
                BF16_payload_bytes_by_stage=[s['payload_bytes'] for s in selected],exceeds_both=all(x>2.244654435665 for x in savings))
            records.append(record);best.append((record,selected,cc,colors))
        except AssertionError as error:failures.append(dict(cache_enabled=cache_enabled,order=order_name,error=str(error)))
best.sort(key=lambda x:(x[0]['no_additional_host_KV_context_capacity'] and x[0]['buffer_and_BF16_payload_bookkeeping_fit'],x[0]['minimum_saving_seconds']),reverse=True)
out=A/'local_range_online_schedule_budget_CPU_v1.json'
d=dict(schema='large_sft_local_range_online_schedule_budget_CPU_v1',source=ref(source),operation=ref(operation_path),cache_operation=ref(cache_path),
    required_saving_seconds=2.244654435665,CPU_seconds=time.monotonic()-began,records=records,failures=failures,
    best=[dict(summary=r,selected=a,compiled=c,colors=co) for r,a,c,co in best],
    scope='Conditional fixed-service full-DAG CPU screen, NOT actualgain/MFU/fit. NewFWDproviderappliedonlytofullycompletedtestedarchitecture; anypartial/untestedcard remainsentirelynative/zeroFWDgain. Eachofall192actualnativepacketspans subtracts signed perpacketCURRENTcompleteKVring native-minus-range medians timesactualstage LOCALlayercount. No padding/extraFLOPs. Same actual6 lengths mapto6prefixes ofoneactualcapture; crosslayer/docvalue/cachecontention caninvalidateprojection. OptionalexactBF16backwardcache ONLYobservedspare-minus128MiBextrareserve, noactivationoffload/hostcompression/newcontexts, noGPU2embedding orfirst-input-elisioncredit. Measuredcache gainsONLY186full1024packets. No doublecount FWD/BWD phases; combinedcontention maychangeboth. Samechosenallocation/orderonbothnative timingreps,12GBsidealwire/head-reset-AVG-Adam-reportingunchanged assumption. Exacthost/KV/context/color/wireCPUrendezvouschecks, extrabufferbytescharged againstexistingheadroom. Noncoincidentreservedpeak arithmetic not actualfit; original28/22GiBGPU164GiBhost strict actualproofstillrequired.',
    decision='Prefer simplest native-fixed/no-BF16-cache candidate thatclearsgapbeforeaddingoptionalcache/orderchanges. Actualcurrentcapped decoder exactexecution-vs-full-centered reference plusfixedFP64/gradient/owner/cache lifecycleproof beforemodel; numerical qualifiedmicrogainneverpromotesMFU.',model_admitted=False,MFU_qualified=False,training_quality_qualified=False)
with out.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(output=ref(out),CPU_seconds=d['CPU_seconds'],records=records,failures=failures)))
