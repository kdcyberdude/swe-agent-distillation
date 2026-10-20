"""Independently audit actual paged q3 decode operands with unchanged FP64 budgets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
SAMPLES=tuple(range(120))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def reference_actual(query,key,value,positions,metadata):
    import torch
    assert query.dtype==key.dtype==value.dtype==torch.bfloat16
    assert query.ndim==key.ndim==value.ndim==3
    assert tuple(query.shape[1:])==(8,512) and tuple(key.shape[1:])==(1,512)
    assert key.shape==value.shape and len(query)==len(positions)>0
    assert metadata['causal'] is True and tuple(metadata['window_size'])==(-1,-1)
    assert bool(((positions>=0)&(positions<len(key))).all())
    assert all(bool(torch.isfinite(x).all()) for x in (query,key,value))
    q=query.double().permute(1,0,2)
    k=key[:,0].double()
    v=value[:,0].double()
    scores=(q@k.T)*metadata['softmax_scale']
    cap=metadata['softcap']
    if cap:scores=torch.tanh(scores/cap)*cap
    mask=torch.arange(len(key))[None,:]<=positions[:,None]
    result=scores.masked_fill(~mask,float('-inf')).softmax(-1)@v
    return result.permute(1,0,2).reshape(len(query),4096)


def validate_metadata(metadata,tensors):
    import torch
    assert metadata['max_seqlen_q']==3 and metadata['causal'] is True
    assert tuple(metadata['window_size'])==(-1,-1)
    assert metadata['softmax_scale']>0 and (metadata['softcap'] is None or metadata['softcap']>=0)
    for name in ('q_descale','alibi_slopes','sinks','output_scale'):
        assert metadata.get(name) is None and name not in tensors,name
    mode=metadata['kv_quant_mode']
    assert mode['name']=='NONE' and mode['value']==0 and mode['enum_type'].endswith('.KVQuantMode')
    for name in ('k_descale','v_descale'):
        if name in tensors:
            scale=tensors[name]
            assert scale.dtype==torch.float32 and bool(torch.isfinite(scale).all()) and bool((scale==1).all())
        else:assert metadata.get(name) is None
    assert metadata.get('use_alibi_sqrt',False) is False
    assert metadata.get('rswa_prefix_lens') is None and 'rswa_prefix_lens' not in tensors
    assert metadata.get('rswa_window') in (None,0,-1)
    assert metadata.get('chunk_lookback') in (None,0,-1)
    if 'mm_prefix_range' in tensors:
        assert not tensors['mm_prefix_range'].numel() or bool((tensors['mm_prefix_range']<=0).all())
    else:assert metadata.get('mm_prefix_range') is None


def numeric_worker(output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root=Path('/capture')
    manifest=read(root/'manifest.json')
    assert manifest['captured_contexts']==120 and manifest['sampled_context_indices']==[0,39,79,119]
    assert manifest['all_full_outputs_finite'] and manifest['actual_live_candidate_output_words_equal']
    assert manifest['own_graph_eager_words']==dict(native=True,query3=True)
    files=manifest['files'];tensors={}
    for name,meta in files.items():
        path=root/name
        assert path.parent==root and path.stat().st_size==meta['bytes'] and sha(path)==meta['sha256']
        with safe_open(path,framework='pt',device='cpu') as stream:
            assert list(stream.keys())==['value']
            tensors[name.removesuffix('.safetensors')]=stream.get_tensor('value')
        value=tensors[name.removesuffix('.safetensors')]
        assert list(value.shape)==meta['shape'] and str(value.dtype)==meta['dtype']
    metadata=manifest['scalars']
    # The reference intentionally admits only ordinary causal global BF16 KV.
    validate_metadata(metadata,tensors)
    q,k,v=tensors['q'],tensors['k'],tensors['v']
    assert q.dtype==k.dtype==v.dtype==torch.bfloat16
    assert k.shape==v.shape and tuple(k.shape[-3:])==(16,1,512)
    cu,lengths,table=tensors['cu_seqlens_q'],tensors['seqused_k'],tensors['block_table']
    assert all(x.dtype in (torch.int32,torch.int64) for x in (cu,lengths,table))
    assert len(cu)==121 and len(lengths)==len(table)==120
    assert int(cu[0])==0 and int(cu[-1])==len(q)
    assert (cu[1:]-cu[:-1]).tolist()==manifest['query_counts']
    assert bool(((cu[1:]-cu[:-1]>=0)&(cu[1:]-cu[:-1]<=3)).all())
    native,candidate=tensors['native_eager'],tensors['query3_eager']
    for name in ('native','query3'):
        eager,graph=tensors[name+'_eager'],tensors[name+'_graph']
        assert eager.dtype==graph.dtype==torch.bfloat16 and eager.shape==graph.shape==tensors['out'].shape
        assert len(eager)==len(q) and eager.numel()==q.numel()
        assert bool(torch.isfinite(eager).all()) and bool(torch.isfinite(graph).all())
        assert torch.equal(eager.view(torch.int16),graph.view(torch.int16))
    native=native.reshape_as(q);candidate=candidate.reshape_as(q)
    assert torch.equal(tensors['out'].reshape_as(q).view(torch.int16),candidate.view(torch.int16))
    cases=[];references={}
    for index in SAMPLES:
        start,end=int(cu[index]),int(cu[index+1]);count=end-start;length=int(lengths[index])
        assert 0<count<=3 and count<=length<=32768
        pages=(length+15)//16
        blocks=table[index,:pages].long()
        assert len(blocks)==pages and bool(((blocks>=0)&(blocks<len(k))).all())
        key=k[blocks].reshape(-1,1,512)[:length]
        value=v[blocks].reshape(-1,1,512)[:length]
        positions=torch.arange(length-count,length)
        exact=reference_actual(q[start:end],key,value,positions,metadata)
        errors={name:metrics(exact,actual[start:end].reshape(count,4096))
                for name,actual in (('native',native),('query3',candidate))}
        errors['candidate_to_native']=error_metrics(native[start:end].double(),candidate[start:end])
        passed=all(errors[name]['passed'] for name in ('native','query3'))
        passed &= errors['candidate_to_native']['normalized_RMS_error']<=.015625
        outliers={}
        for name,actual in (('native',native),('query3',candidate)):
            difference=(actual[start:end].reshape(count,4096).double()-exact).abs()
            values,indices=difference.flatten().topk(16)
            outliers[name]=[dict(query=int(i)//4096,column=int(i)%4096,error=float(x),
                reference=float(exact.flatten()[i]),actual=float(actual[start:end].reshape(-1)[i]))
                for x,i in zip(values,indices,strict=True)]
        references['context'+str(index)+'.FP64']=exact
        references['context'+str(index)+'.positions']=positions
        cases.append(dict(context_index=index,queries=count,valid_KV=length,
            physical_pages=pages,errors=errors,largest_errors=outliers,passed=bool(passed)))
    output.mkdir(exist_ok=False)
    save_file(references,output/'sampled_FP64.safetensors')
    result=dict(passed=len(cases)==120 and all(case['passed'] for case in cases),cases=cases,
        original_capture_manifest_sha256=sha(root/'manifest.json'),raw_files_verified=files,
        own_graph_eager_words_verified=True,all_full_outputs_finite=True,
        original_live_candidate_words_verified=True,FP64_sha256=sha(output/'sampled_FP64.safetensors'),
        GPU_UUID=manifest['GPU_UUID'],torch_version=torch.__version__,CUDA_initialized=torch.cuda.is_initialized(),
        source_sha256=sha(Path(__file__)),model_token_witness_passed=False,task_quality_qualified=False,
        scope='Fresh CPU FP64 on actual represented decode Q and all valid paged KV for all120 actual '
              'contexts, every head/output coordinate, original causal/scale/softcap and unchanged budgets. '
              'Unused physical cache bytes are excluded. No token-equality, serving or quality promotion.')
    assert not result['CUDA_initialized']
    (output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def close(output):
    from gpu_queue import UUIDS
    root=Path(__file__).resolve().parents[2]
    base=root/'benchmarks/inference_records/performance/e2b_qat_20261017'
    prep=base/'preparation/query3_actual_inputs_v502_cache'
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    output.mkdir(exist_ok=False)
    retained=[]
    for arch in ('sm120','sm89'):
        recipe,spec=read(prep/f'{arch}_job.json'),read(prep/f'{arch}_spec.json')
        job=root/'benchmarks/results/training_perf/gpu_queue/jobs'/recipe['label']
        receipt=read(job/'receipt.json')
        assert read(job/'job.json')==recipe and read(job/'launch.json')['source_sha256']==recipe['source_sha256']
        assert read(job/'launch.json')['uuids']==[UUIDS[spec['gpu']]]
        for path,digest in recipe['source_sha256'].items():
            assert sha(path)==digest and sha(job/'sources'/digest)==digest
        record=base/f'runs_query3_actual_all_v3_{arch}_v502_cache'
        record.mkdir(exist_ok=False)
        for name in ('job.json','launch.json','receipt.json','log.txt'):
            shutil.copyfile(job/name,record/name)
        for name in ('sources','worker'):
            shutil.copytree(job/name,record/name)
        raw=Path(spec['work'])/'results'
        payloads=[]
        if raw.exists():
            for path in raw.rglob('*'):
                if not path.is_file():continue
                if path.is_relative_to(raw/'attention_capture') and path.suffix!='.json':continue
                target=record/'original_results'/path.relative_to(raw)
                target.parent.mkdir(parents=True,exist_ok=True)
                expected=sha(path);stored=[]
                if path.stat().st_size<=64*2**20:
                    shutil.copyfile(path,target)
                    assert sha(target)==expected
                    stored=[str(target.relative_to(record))]
                else:
                    combined=hashlib.sha256();total=0;index=0
                    with path.open('rb') as stream:
                        while block:=stream.read(64*2**20):
                            part=target.with_name(target.name+'.part'+str(index).zfill(4))
                            with part.open('xb') as output_stream:output_stream.write(block)
                            assert sha(part)==hashlib.sha256(block).hexdigest()
                            combined.update(block);total+=len(block)
                            stored.append(str(part.relative_to(record)));index+=1
                    assert combined.hexdigest()==expected and total==path.stat().st_size
                payloads.append(dict(source=str(path),bytes=path.stat().st_size,sha256=expected,stored_paths=stored))
        (record/'original_result_payload_manifest.json').write_text(json.dumps(payloads,indent=2)+'\n')
        retained.append((arch,recipe,spec,receipt,record,raw))
    reports=[]
    for arch,recipe,spec,receipt,record,raw in retained:
        numeric=None;result=read(raw/'results.json') if (raw/'results.json').exists() else None
        if result:
            from inference_adk_flops import coefficients
            from inference_adk_qat_mtp_compatibility import validate_runtime
            from inference_adk_qat_spec_witness import reconcile
            assert result['GPU_UUID']==UUIDS[spec['gpu']]
            assert result['draft_tokens']==2 and result['native_runner']=='V2' and result['async_scheduling'] and result['enforce_eager']
            assert result['reconciliation']['completed_requests']==len(result['responses'])==121
            validate_runtime(result['runtime'],draft_tokens=2)
            fresh=reconcile(raw/'active_step_work',result['responses'],coefficients(read(Path(spec['model'])/'config.json')))
            assert fresh==result['reconciliation']
            policy=result['policy']
            assert policy['installed'] and policy['enabled'] and policy['prefill_enabled']
            assert policy['helper_sha256']==sha(Path(__file__).with_name('inference_adk_qat_query3_tile.py'))
            assert policy['worker_source_sha256']==sha(Path(__file__).with_name('inference_adk_qat_query3_actual_worker.py'))
            ledgers=[dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)) for path in (raw/'step_work').glob('*.jsonl')]
            assert len(ledgers)==1 and ledgers[0]['sha256']==result['retained_ledger']['raw_sha256']
            active=list((raw/'active_step_work').glob('*.jsonl'))
            assert len(active)==1 and sha(active[0])==result['retained_ledger']['active_sha256']
            assert result['capture_manifest_sha256']==sha(raw/'attention_capture/manifest.json')
            work=output/arch;work.mkdir();work.chmod(0o770)
            container='e2b-q3-actual-audit-'+arch+'-'+str(os.getpid())
            command=['docker','run','--rm','--name',container,'--pull=never','--runtime=runc','--network=none','--read-only',
                '--cap-drop=ALL','--group-add='+str(work.stat().st_gid),'--cpus=1','--cpuset-cpus='+str(min(os.sched_getaffinity(0))),
                '--memory=6g','--memory-swap=6g','--pids-limit=128','--tmpfs','/tmp:rw,size=128m',
                '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONPATH=/code',
                '-e','PYTHONDONTWRITEBYTECODE=1','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1',
                '-e','OPENBLAS_NUM_THREADS=1','--mount',f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
                '--mount',f'type=bind,src={raw/"attention_capture"},dst=/capture,readonly',
                '--mount',f'type=bind,src={work},dst=/audit',
                '--entrypoint=/usr/bin/python3',IMAGE,'-B','/code/'+Path(__file__).name,'--worker','--output','/audit/reference']
            try:
                process=subprocess.run(command,capture_output=True,text=True,timeout=120)
            finally:
                subprocess.run(['docker','rm','-f',container],capture_output=True,timeout=15)
            (record/'numeric_stdout.txt').write_text(process.stdout)
            (record/'numeric_stderr.txt').write_text(process.stderr)
            (record/'numeric_launch.json').write_text(json.dumps(dict(command=command,exit_code=process.returncode),indent=2)+'\n')
            process.check_returncode()
            numeric=read(work/'reference/audit.json')
            target=record/'reference';target.mkdir()
            for path in (work/'reference').iterdir():
                destination=target/path.name
                if path.suffix=='.safetensors':
                    readback=['docker','run','--rm','--pull=never','--runtime=runc','--network=none',
                        '--read-only','--cap-drop=ALL','--group-add='+str(work.stat().st_gid),'--cpus=1','--cpuset-cpus='+str(min(os.sched_getaffinity(0))),
                        '--memory=128m','--pids-limit=64','-e','CUDA_VISIBLE_DEVICES=',
                        '-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,src={path},dst=/tensor,readonly',
                        '--entrypoint=/bin/cat',IMAGE,'/tensor']
                    descriptor=os.open(destination,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                    with os.fdopen(descriptor,'wb') as stream:
                        subprocess.run(readback,stdout=stream,stderr=subprocess.PIPE,timeout=30,check=True)
                    assert destination.stat().st_size==path.stat().st_size
                    assert sha(destination)==numeric['FP64_sha256']
                else:
                    shutil.copyfile(path,destination)
                    assert sha(destination)==sha(path)

        passed=bool(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
            and not receipt.get('resource_violation') and numeric and numeric['passed'])
        report=dict(architecture=arch,numerical_gate_passed=passed,original_GPU_receipt=receipt,
            source_pins_verified=len(recipe['source_sha256']),numerical_CPU=numeric,
            fresh_reconciliation=fresh if result else None,raw_ledgers=ledgers if result else [],
            original_model_token_gate_passed=False,serving_trial_admitted=False,task_quality_qualified=False)
        (record/'closed_audit_v502_cache.json').write_text(json.dumps(report,indent=2)+'\n')
        reports.append(report)
    combined=dict(per_architecture=reports,source_sha256=sha(Path(__file__)),
        scope='Actual-input numerical diagnostic only. Preserve both failed token witnesses unchanged.')
    (prep/'closed_actual_inputs_all_v3_v502_cache.json').write_text(json.dumps(combined,indent=2)+'\n')
    (output/'completion.json').write_text(json.dumps(dict(completed=True,report=str(prep/'closed_actual_inputs_all_v3_v502_cache.json')),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker:print(json.dumps(numeric_worker(args.output)))
    else:close(args.output)
